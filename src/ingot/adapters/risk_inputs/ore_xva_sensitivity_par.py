"""Source-helper par Jacobian diagnostic for classic XVA sensitivity.

This module keeps the native helper matrix independent of the XVA P&L
converter.  It rebuilds helpers on every bumped market state and includes the
configured CDS helpers with their explicit discount curve dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_market_risk_credit_par import (
    CreditParHelper, _fair_spread,
)
from ingot.adapters.risk_inputs.ore_credit_risk_source import credit_curve_from_averages
from ingot.adapters.risk_inputs.ore_par_instruments import (
    par_quotes_and_pillars, resolve_par_instruments,
)
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    build_ore_sensitivity_market, ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import ore_index_zero_rate
from ingot.adapters.risk_inputs.ore_xva_sensitivity_market import (
    OreXvaSensitivityMarketState, build_xva_offset_scenario_state, _base_built_market,
    _source_curve,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity_scenarios import build_xva_credit_scenario_survival
from ingot.adapters.risk_inputs.ore_xva_sensitivity_source import resolve_xva_sensitivity_market_file
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey


@dataclass(frozen=True, slots=True)
class XvaParJacobianDiagnostic:
    """Rows are raw factor bumps; columns are source par-helper quotes."""

    keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]
    base_quotes: tuple[float, ...]
    par_pillars: Mapping[RiskFactorKey, str]
    condition: float


def _credit_helpers(assembly, sensitivity, sensitivity_path):
    source = ET.parse(sensitivity_path).getroot()
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    credit_shifts = [s for s in sensitivity.shifts if s.key.kind == "SURVIVAL_PROBABILITY"]
    if not credit_shifts:
        return (), ()
    groups = {}
    for shift in credit_shifts:
        groups.setdefault(shift.key.qualifier, []).append(shift)
    helpers, shifts = [], []
    for name, group in groups.items():
        entries = [n for n in source.findall("./CreditCurves/CreditCurve") if n.get("name") == name]
        if len(entries) != 1:
            raise UnsupportedInputError("XVA par credit configuration is ambiguous")
        entry = entries[0]
        par = entry.find("ParConversion")
        if par is None or (par.findtext("Instruments") or "").strip() != ", ".join(["CDS"] * len(group)):
            # XML commonly writes comma-separated values without spaces.
            instruments = tuple(x.strip() for x in (par.findtext("Instruments") or "").split(",")) if par is not None else ()
            if instruments != ("CDS",) * len(group):
                raise UnsupportedInputError("XVA credit par conversion requires one CDS helper per pillar")
        if (par.findtext("SingleCurve") or "").strip().casefold() not in {"false", "n", "no", "0"}:
            raise UnsupportedInputError("classic XVA CDS par helpers require configured SingleCurve=false")
        conventions_nodes = [n for n in par.findall("./Conventions/Convention")
                             if n.get("id") == "CDS" and n.text]
        if len(conventions_nodes) != 1:
            raise UnsupportedInputError("XVA CDS par convention is missing or ambiguous")
        convention_id = conventions_nodes[0].text.strip()
        nodes = [n for n in conventions.findall("CDS") if n.findtext("Id") == convention_id]
        if len(nodes) != 1:
            raise UnsupportedInputError("XVA CDS par convention source is missing or ambiguous")
        conv = nodes[0]
        if conv.findtext("Rule") != "CDS2015" or day_counter(conv.findtext("DayCounter")) != ql.Actual360():
            raise UnsupportedInputError("unsupported XVA CDS par rule or accrual convention")
        periods = {"Quarterly": "3M", "Semiannual": "6M", "Annual": "1Y", "Monthly": "1M"}
        frequency = periods.get(conv.findtext("Frequency"))
        if frequency is None:
            raise UnsupportedInputError("unsupported XVA CDS par frequency")
        currency = (entry.findtext("Currency") or "").strip()
        if not currency:
            raise UnsupportedInputError("XVA CDS par helper has no currency")
        asof = ql.Date.from_date(assembly.asof)
        for shift in group:
            maturity = ql.cdsMaturity(asof, ql.Period(shift.key.coordinate_value("pillar")),
                                      ql.DateGeneration.CDS2015)
            helpers.append(CreditParHelper(name, shift.key.coordinate_value("pillar"), currency,
                ql.Period(frequency), (conv.findtext("SettlesAccrual") or "true").casefold() in {"true", "y", "1"},
                (conv.findtext("PaysAtDefaultTime") or "true").casefold() in {"true", "y", "1"},
                day_counter(conv.findtext("DayCounter")), maturity))
            shifts.append(shift)
    return tuple(helpers), tuple(shifts)


def _explicit_helper_discount_curves(assembly, market, sensitivity_path):
    """Bind named ORE index discounts to their matching selected CAM curve.

    Reuse the state-local discount curve only when the selected ORE object
    identity is shared. Otherwise keep the named helper curve from its own
    selected index-forwarding role; this is essential for collateralized USD.
    """
    role = assembly.roles["pricing"]
    index_map = role.selector.objects["IndexForwardingCurves"].values
    discount_map = role.selector.objects["DiscountingCurves"].values
    names = set()
    # Discover explicit bindings from the raw selected sensitivity config.
    root = ET.parse(sensitivity_path).getroot()
    names.update((n.text or "").strip() for n in root.findall(".//ParConversion/DiscountCurve")
                 if (n.text or "").strip())
    result = {}
    for name in names:
        currency = name.split("-", 1)[0]
        index_ref, discount_ref = index_map.get(name), discount_map.get(currency)
        if not index_ref:
            raise UnsupportedInputError(f"explicit par discount index {name} is not selected")
        if index_ref == discount_ref and currency in market.discount_curves:
            result[name] = market.discount_curves[currency]
        else:
            result[name] = _source_curve(assembly, index_ref)
    return result


def _aligned_helper_market(assembly, market):
    """Complete the helper market with source-selected projection curves.

    XBS par helpers can require a projection index that is not itself an XVA
    raw sensitivity factor. Preserve bumped selected curves when present and
    fill only helper-only indices from their selected ORE references.
    """
    role = assembly.roles["pricing"]
    index_map = role.selector.objects["IndexForwardingCurves"].values
    forwards = dict(market.forwarding_curves)
    for name, reference in index_map.items():
        if name not in forwards:
            forwards[name] = _source_curve(assembly, reference)
    return replace(market, forwarding_curves=forwards)


def _align_par_market(assembly, sensitivity, base_state, rate_specs, sensitivity_path):
    """Rebuild the XVA coarse market on source helper latest-relevant dates."""
    source_market = _base_built_market(assembly, sensitivity)
    base_market = _aligned_helper_market(assembly, source_market)
    named_discount = _explicit_helper_discount_curves(assembly, base_market, sensitivity_path)
    _quotes, helper_pillars = par_quotes_and_pillars(
        rate_specs, base_market,
        at_par=_coupon_policy(assembly.entrypoint, "useAtParCouponsTrades"),
        discount_index_curves=named_discount)
    discount_dates, index_dates = {}, {}
    for spec in rate_specs:
        if spec.key.kind == "DISCOUNT_CURVE":
            discount_dates.setdefault(spec.currency, {})[spec.tenor] = helper_pillars[spec.key]
        else:
            index_dates.setdefault(spec.index_name, {})[spec.tenor] = helper_pillars[spec.key]
    required_indices = tuple(sorted({s.key.qualifier for s in sensitivity.shifts
                                     if s.key.kind == "INDEX_CURVE"}))
    aligned = build_ore_sensitivity_market(
        resolve_xva_sensitivity_market_file(assembly), source_market,
        curve_coupon_mode=_coupon_policy(assembly.entrypoint, "useAtParCouponsCurves"),
        required_index_names=required_indices,
        aligned_discount_dates=discount_dates, aligned_index_dates=index_dates)
    values = dict(base_state.base_values)
    for shift in sensitivity.shifts:
        key = shift.key
        if key.kind == "DISCOUNT_CURVE":
            values[key] = ore_discount_zero_rate(
                aligned, key.qualifier, key.coordinate_value("pillar"))
        elif key.kind == "INDEX_CURVE":
            values[key] = ore_index_zero_rate(
                aligned, key.qualifier, key.coordinate_value("tenor"))
    return replace(base_state, market=aligned, base_values=values)


def build_xva_par_jacobian_diagnostic(assembly, sensitivity, base_state: OreXvaSensitivityMarketState,
                                      *, fine_dates, base_currency: str) -> XvaParJacobianDiagnostic:
    """Build the complete source-helper matrix for the selected classic fixture.

    The source state shifts are one-sided and are used as the finite-difference
    divisor, matching ORE's helper construction.  This is an offline diagnostic
    API; callers decide whether the matrix reconciles before any conversion.
    """
    source_file = assembly.report_request.active_by_name["xvaSensitivity"].parameter("sensitivityConfigFile")
    sensitivity_path = assembly.entrypoint.parent / source_file
    source_conventions = assembly.source_files["conventionsFile"]
    rate_shifts = tuple(s for s in sensitivity.shifts
                        if s.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE"})
    rate_specs = resolve_par_instruments(sensitivity_path, source_conventions, rate_shifts, {},
                                         base_currency=base_currency)
    base_state = _align_par_market(assembly, sensitivity, base_state, rate_specs, sensitivity_path)
    credit_helpers, credit_shifts = _credit_helpers(assembly, sensitivity, sensitivity_path)
    shifts = tuple(rate_shifts) + tuple(credit_shifts)
    keys = tuple(s.key for s in shifts)
    if not keys or len(set(keys)) != len(keys):
        raise UnsupportedInputError("XVA par diagnostic axes are empty or duplicated")
    at_par = _coupon_policy(assembly.entrypoint, "useAtParCouponsTrades")

    def vector(values):
        state = build_xva_offset_scenario_state(assembly, sensitivity, base_state, values,
                                                fine_dates=tuple(fine_dates))
        market = _aligned_helper_market(assembly, state.coarse_market.market)
        explicit = _explicit_helper_discount_curves(assembly, market, sensitivity_path)
        rates, pillars = par_quotes_and_pillars(rate_specs, market, at_par=at_par,
                                                discount_index_curves=explicit)
        rate_values = [rates[s.key] for s in rate_shifts]
        credit_values = []
        curves = {}
        for name in {s.key.qualifier for s in credit_shifts}:
            source_dates = tuple(sorted(base_state.credit_survival[name]))
            bumped_survival = build_xva_credit_scenario_survival(
                assembly, sensitivity, base_state, values,
                tuple(day for day in source_dates))
            reference = base_state.credit_reference[name]
            probabilities = bumped_survival[reference]
            config = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
            curve_id = reference.split("/")[-1]
            node = next(n for n in config.findall("./DefaultCurves/DefaultCurve")
                        if (n.findtext("CurveId") or "").strip() == curve_id)
            clock = day_counter((node.findtext("DayCounter") or "").strip())
            asof = ql.Date.from_date(assembly.asof)
            qdates = tuple(ql.Date(day.day, day.month, day.year) for day in source_dates)
            averages = tuple(-np.log(max(float(probability), 1e-12)) /
                             clock.yearFraction(asof, qdate)
                             for probability, qdate in zip(probabilities[1:], qdates[1:], strict=True))
            curves[name] = credit_curve_from_averages(assembly.asof, qdates, clock, averages)
        for helper, shift in zip(credit_helpers, credit_shifts, strict=True):
            curve = curves[shift.key.qualifier]
            discount = market.discount_curves.get(helper.discount_currency)
            if discount is None:
                raise UnsupportedInputError("XVA CDS helper discount curve is unresolved")
            credit_values.append(_fair_spread(helper, assembly.asof, discount, curve,
                                               base_state.credit_recovery[shift.key.qualifier]))
        return np.asarray(rate_values + credit_values, dtype=float), pillars

    base, pillars = vector(dict(base_state.base_values))
    rows = []
    for shift in shifts:
        values = dict(base_state.base_values)
        values[shift.key] += shift.size
        bumped, _ = vector(values)
        rows.append((bumped - base) / shift.size)
    matrix = np.vstack(rows)
    if matrix.shape != (len(keys), len(keys)) or not np.isfinite(matrix).all():
        raise UnsupportedInputError("XVA par diagnostic matrix is malformed")
    condition = float(np.linalg.cond(matrix))
    if not isfinite(condition) or condition > 1e10:
        raise UnsupportedInputError("XVA par diagnostic matrix is ill-conditioned")
    labels = {s.key: (pillars.get(s.key).ISO() if pillars.get(s.key) else s.key.coordinate_value("pillar"))
              for s in rate_shifts}
    labels.update({s.key: s.key.coordinate_value("pillar") for s in credit_shifts})
    return XvaParJacobianDiagnostic(keys, tuple(tuple(float(x) for x in row) for row in matrix),
                                    tuple(float(x) for x in base), labels, condition)
