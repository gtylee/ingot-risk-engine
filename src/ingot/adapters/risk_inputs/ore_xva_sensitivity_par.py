"""Source-helper par Jacobian diagnostic for classic XVA sensitivity.

This module keeps the native helper matrix independent of the XVA P&L
converter.  It rebuilds helpers on every bumped market state and includes the
configured CDS helpers with their explicit discount curve dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_market_risk_credit_par import (
    CreditParHelper, _fair_spread,
)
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
from ingot.adapters.risk_inputs.ore_xva_sensitivity_source import resolve_xva_sensitivity_market_file
from ingot.adapters.risk_inputs.ore_xva_sensitivity_par_credit import (
    aligned_credit_inputs, aligned_survival_curve, credit_helpers,
)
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


def _explicit_helper_discount_curves(assembly, market, sensitivity_path):
    """Bind named helper discounts to the source-selected index-forwarding role."""
    role = assembly.roles["pricing"]
    index_map = role.selector.objects["IndexForwardingCurves"].values
    names = set()
    # Discover explicit bindings from the raw selected sensitivity config.
    root = ET.parse(sensitivity_path).getroot()
    names.update((n.text or "").strip() for n in root.findall(".//ParConversion/DiscountCurve")
                 if (n.text or "").strip())
    result = {}
    for name in names:
        index_ref = index_map.get(name)
        if not index_ref:
            raise UnsupportedInputError(f"explicit par discount index {name} is not selected")
        # A named ORE index is an independent helper role even when it points
        # at the same source object as a currency discount curve.  In
        # particular, a DiscountCurve/EUR scenario must not alias the
        # EUR-EONIA helper discount to its bumped discount object.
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
    # `aligned` supplies the node clocks and dates used to calculate ORE
    # spread ratios. Helper valuation later starts from the untouched source
    # curves and applies those ratios at the helper dates.
    return replace(base_state, market=aligned, base_values=values)


def has_helper_only_cds_discount(sensitivity, base_state: OreXvaSensitivityMarketState) -> bool:
    """Identify the helper-only route without parsing inactive par controls."""
    return any(shift.key.kind == "SURVIVAL_PROBABILITY"
               and shift.currency not in base_state.market.curve_grids
               for shift in sensitivity.shifts)


def _helper_only_cds_discounts(assembly, sensitivity, base_state, helpers):
    """Resolve frozen CDS-only discounts from the initial pricing market.

    Native classic XVA builds its par ScenarioSimMarket from the pricing
    configuration. An unshifted spreaded discount wrapper is the untouched
    source curve, not a new risk axis or a curve from the exposure simulation.
    """
    if not helpers:
        return {}
    path = resolve_xva_sensitivity_market_file(assembly)
    scenario_market = ET.parse(path).getroot()
    currencies = {helper.discount_currency for helper in helpers}
    configured = tuple((node.text or "").strip()
                       for node in scenario_market.findall("./Market/Currencies/Currency"))
    for currency in sorted(currencies):
        if configured.count(currency) != 1:
            raise UnsupportedInputError(
                f"XVA CDS helper discount currency {currency} is missing or duplicated "
                "in the sensitivity market")
    untracked = currencies - base_state.market.curve_grids.keys()
    if not untracked:
        return {}
    unsupported = next((shift for shift in sensitivity.shifts
                        if (shift.kind, shift.scheme) != ("absolute", "forward")), None)
    if unsupported is not None:
        raise UnsupportedInputError(
            "classic XVA CDS helper-only par conversion requires absolute forward shifts; "
            f"got {unsupported.kind} {unsupported.scheme} for {unsupported.key.qualifier}")
    if not sensitivity.use_spreaded_term_structures:
        raise UnsupportedInputError(
            "XVA CDS helper-only discount requires configured spreaded term structures")
    pricing = assembly.roles["pricing"].selector.objects["DiscountingCurves"].values
    discounts = {}
    for currency in sorted(untracked):
        reference = pricing.get(currency)
        if not reference:
            raise UnsupportedInputError(
                f"XVA CDS helper discount currency {currency} has no selected pricing curve")
        discounts[currency] = _source_curve(assembly, reference)
    # Validate the actual native helper market grids without introducing any
    # extra shifts. A spreaded zero-offset wrapper leaves the source intact.
    source = replace(base_state.market.market, discount_curves=discounts, forwarding_curves={})
    build_ore_sensitivity_market(
        path, source, curve_coupon_mode=_coupon_policy(assembly.entrypoint, "useAtParCouponsCurves"),
        required_index_names=())
    return discounts


def _grid_dates(grid):
    return tuple(date(d.year(), d.month(), d.dayOfMonth())
                 for d in grid.dates)


def _materialize_source_helper_market(assembly, sensitivity, state):
    """Apply role-bound ORE spread ratios to original curves at aligned nodes."""
    market = _aligned_helper_market(assembly, _base_built_market(assembly, sensitivity))
    if state.offsets is None:
        return market
    all_grids = (*state.coarse_market.curve_grids.values(),
                 *state.coarse_market.index_curve_grids.values())
    last = max(day for grid in all_grids for day in _grid_dates(grid))
    source_dates = tuple(assembly.asof + timedelta(days=i)
                         for i in range((last - assembly.asof).days + 1))
    discounts, forwards = dict(market.discount_curves), dict(market.forwarding_curves)
    role = assembly.roles["pricing"].selector
    materialized = set()
    for shift in sensitivity.shifts:
        key = shift.key
        if key.kind == "DISCOUNT_CURVE":
            section, market_key = "DiscountingCurves", key.qualifier
            reference = role.objects[section].values.get(market_key)
            grid = state.coarse_market.curve_grids[market_key]
            target = discounts
        elif key.kind == "INDEX_CURVE":
            section, market_key = "IndexForwardingCurves", key.qualifier
            reference = role.objects[section].values.get(market_key)
            grid = state.coarse_market.index_curve_grids[market_key]
            target = forwards
        else:
            continue
        if not reference:
            raise UnsupportedInputError(f"selected par role omits {section}/{market_key}")
        binding = (section, market_key, reference)
        if binding in materialized:
            continue
        materialized.add(binding)
        offset = state.offsets.curves.get((section, market_key, reference))
        if offset is None:
            continue
        source = target.get(market_key)
        if source is None:
            raise UnsupportedInputError(f"selected par source curve omits {section}/{market_key}")
        target[market_key] = offset.materialize_discount_curve(
            source, (*source_dates, *_grid_dates(grid)),
            calendar=getattr(grid, "fixing_calendar", None),
        )
    return replace(market, discount_curves=discounts, forwarding_curves=forwards)


def build_xva_par_jacobian_diagnostic(assembly, sensitivity, base_state: OreXvaSensitivityMarketState,
                                      *, fine_dates, base_currency: str) -> XvaParJacobianDiagnostic:
    """Build the complete source-helper matrix for the selected classic fixture.

    The source state shifts are one-sided and are used as the finite-difference
    divisor, matching ORE's helper construction.  This is an offline diagnostic
    API; callers decide whether the matrix reconciles before any conversion.
    """
    sensitivity_path = assembly.source_files.get("xvaSensitivityConfigFile")
    if sensitivity_path is None:
        raise UnsupportedInputError("resolved xvaSensitivity definition source is unavailable")
    source_conventions = assembly.source_files["conventionsFile"]
    rate_shifts = tuple(s for s in sensitivity.shifts
                        if s.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE"})
    rate_specs = resolve_par_instruments(sensitivity_path, source_conventions, rate_shifts, {},
                                         base_currency=base_currency)
    cds_helpers, credit_shifts, credit_pillars = credit_helpers(
        assembly, sensitivity, sensitivity_path)
    base_state = _align_par_market(assembly, sensitivity, base_state, rate_specs, sensitivity_path)
    helper_only_discounts = _helper_only_cds_discounts(assembly, sensitivity, base_state, cds_helpers)
    base_state, credit_inputs = aligned_credit_inputs(
        assembly, base_state, credit_shifts, credit_pillars)
    shifts = tuple(rate_shifts) + tuple(credit_shifts)
    keys = tuple(s.key for s in shifts)
    if not keys or len(set(keys)) != len(keys):
        raise UnsupportedInputError("XVA par diagnostic axes are empty or duplicated")
    at_par = _coupon_policy(assembly.entrypoint, "useAtParCouponsTrades")

    def vector(values):
        state = build_xva_offset_scenario_state(assembly, sensitivity, base_state, values,
                                                fine_dates=tuple(fine_dates))
        market = _materialize_source_helper_market(assembly, sensitivity, state)
        explicit = _explicit_helper_discount_curves(assembly, market, sensitivity_path)
        rates, pillars = par_quotes_and_pillars(rate_specs, market, at_par=at_par,
                                                discount_index_curves=explicit)
        rate_values = [rates[s.key] for s in rate_shifts]
        credit_values = []
        curves = {name: aligned_survival_curve(assembly, name, values, base_state, source_inputs)
                  for name, source_inputs in credit_inputs.items()}
        for helper, shift in zip(cds_helpers, credit_shifts, strict=True):
            curve = curves[shift.key.qualifier]
            discount = market.discount_curves.get(helper.discount_currency)
            if discount is None:
                discount = helper_only_discounts.get(helper.discount_currency)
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
    labels.update({s.key: credit_pillars[s.key].ISO() for s in credit_shifts})
    return XvaParJacobianDiagnostic(keys, tuple(tuple(float(x) for x in row) for row in matrix),
                                    tuple(float(x) for x in base), labels, condition)
