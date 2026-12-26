"""Resolve selected ORE par-instrument configurations without oracle outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.reports.ore_request import OreReportRequestError, parse_ore_boolean
from ingot.adapters.ore_curve_inputs import (
    _deposit_convention, _fra_convention, _source_convention, _source_required, _swap_convention,
)
from ingot.conventions.indices import IndexOverrideSpec, make_index
from ingot.market.ql_conventions import _bday, _source_calendar, _day_counter
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument, par_rate_and_pillar
from ingot.adapters.risk_inputs.cross_currency_par_valuation import CrossCurrencyParInstrument, cross_currency_par_rate_and_pillar
from ingot.adapters.risk_inputs.ore_par_cross_currency import resolve_cross_currency_par_instrument
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.market_types import BuiltMarket
from ingot.sensitivity.coupon_mode import coupon_mode


def _boolean(value: str, label: str) -> bool:
    if value.casefold() in {"y", "yes", "true", "1"}:
        return True
    if value.casefold() in {"n", "no", "false", "0"}:
        return False
    raise UnsupportedSensitivityError(f"invalid {label} boolean")


def par_controls(parameters: Mapping[str, str]) -> tuple[bool, bool]:
    """OREApp defaults alignPillars to parSensitivity unless explicitly set."""
    try:
        par = parse_ore_boolean(parameters.get("parSensitivity") or "N", "parSensitivity")
    except OreReportRequestError as exc:
        raise UnsupportedSensitivityError(str(exc)) from exc
    align = _boolean(parameters.get("alignPillars", "Y" if par else "N"), "alignPillars")
    return par, align


def resolve_par_instruments(sensitivity_file: Path, conventions_file: Path,
                            shifts: Sequence[ResolvedShift],
                            overrides: Mapping[str, IndexOverrideSpec],
                            *, base_currency: str | None = None,
                            native_ore_index_binding: bool = False
                            ) -> tuple[RateParInstrument | CrossCurrencyParInstrument, ...]:
    """Select configured DEP, OIS, vanilla IRS, FXF and resettable XBS helpers."""
    root = ET.parse(sensitivity_file).getroot()
    conventions = ET.parse(conventions_file).getroot()
    result = []
    for shift in shifts:
        key = shift.key
        discount = key.kind == "DISCOUNT_CURVE"
        if not discount and key.kind != "INDEX_CURVE":
            raise UnsupportedSensitivityError("par rate scope only supports discount and index curves")
        section, tag, attribute, coordinate = (
            ("DiscountCurves", "DiscountCurve", "ccy", "pillar") if discount else
            ("IndexCurves", "IndexCurve", "index", "tenor"))
        entries = [item for item in root.findall(f"./{section}/{tag}")
                   if item.get(attribute) == key.qualifier]
        if len(entries) != 1:
            raise UnsupportedSensitivityError("selected par curve configuration is ambiguous")
        entry = entries[0]
        par = entry.find("./ParConversion")
        if par is None or set(item.tag for item in par) - {"Instruments", "SingleCurve", "Conventions", "OtherCurrency", "DiscountCurve"}:
            raise UnsupportedSensitivityError("selected par helper has unsupported conversion controls")
        tenors = tuple(t.strip() for t in (entry.findtext("ShiftTenors") or "").split(","))
        instruments = tuple(t.strip() for t in (par.findtext("Instruments") or "").split(","))
        tenor = key.coordinate_value(coordinate)
        if (tenor not in tenors or len(tenors) != len(instruments)
                or len(set(tenors)) != len(tenors)):
            raise UnsupportedSensitivityError("invalid selected par instruments/tenors")
        kind = instruments[tenors.index(tenor)]
        convention_ids = [n.text.strip() for n in par.findall("./Conventions/Convention")
                          if n.get("id") == kind and n.text]
        if len(convention_ids) != 1:
            raise UnsupportedSensitivityError("selected par instrument has no unique convention")
        convention_id = convention_ids[0]
        single_curve = _boolean(par.findtext("SingleCurve") or "", "par SingleCurve")
        discount_curve_names = [node.text.strip() for node in par.findall("DiscountCurve")
                                if node.text and node.text.strip()]
        if len(discount_curve_names) > 1 or (
                par.findall("DiscountCurve") and len(discount_curve_names) != 1):
            raise UnsupportedSensitivityError("selected par helper has invalid discount curve binding")
        discount_curve_name = discount_curve_names[0] if discount_curve_names else None
        if discount_curve_name is not None and (discount or single_curve):
            raise UnsupportedSensitivityError(
                "named par discount curves are only supported for two-curve index helpers")
        currency = shift.currency
        if not currency:
            raise UnsupportedSensitivityError("selected par factor has no currency")
        index_name = "" if discount else key.qualifier
        kwargs = {}
        if kind == "DEP":
            conv = _deposit_convention(conventions, convention_id)
            if not index_name:
                if conv.index_based:
                    try:
                        # Overnight deposit convention names identify a fixed overnight index.
                        make_index(conv.index_name)
                        index_name = conv.index_name
                    except ValueError:
                        index_name = f"{conv.index_name}-{tenor}"
                else:
                    kwargs = dict(deposit_calendar=_source_calendar(conv.calendar),
                                  deposit_day_count=_day_counter(conv.day_counter),
                                  deposit_convention=_bday(conv.business_day_convention),
                                  deposit_settlement_days=conv.settlement_days,
                                  deposit_eom=conv.end_of_month)
        elif kind in {"FXF", "XBS"}:
            other = (par.findtext("OtherCurrency") or base_currency or "").strip()
            result.append(resolve_cross_currency_par_instrument(
                conventions, key, tenor, kind, convention_id, currency, other))
            continue
        elif kind == "OIS":
            node = _source_convention(conventions, "OIS", convention_id)
            index_name = _source_required(node, "Index", convention_id)
            if discount and not single_curve:
                raise UnsupportedSensitivityError("discount-curve par OIS needs its single-curve binding")
            if not discount and index_name != key.qualifier:
                raise UnsupportedSensitivityError("par OIS convention index differs from selected index")
        elif kind == "IRS":
            node = _source_convention(conventions, "Swap", convention_id)
            if node.find("FloatFrequency") is not None or node.find("SubPeriodsCouponType") is not None:
                raise UnsupportedSensitivityError("subperiod par IRS is outside this scope")
            conv = _swap_convention(conventions, convention_id)
            index_name = index_name or conv.index_name
            # ORE selects the curve index from the risk-factor key passed to
            # makeSwap(); the convention supplies fixed-leg terms. Some
            # configured factors intentionally combine those.
            if index_name != conv.index_name and not native_ore_index_binding:
                raise UnsupportedSensitivityError("par IRS convention index differs from selected index")
            frequency = {"annual": "1Y", "semiannual": "6M", "quarterly": "3M",
                         "monthly": "1M"}.get(conv.fixed_frequency.casefold())
            if not frequency:
                raise UnsupportedSensitivityError("unsupported par IRS frequency")
            kwargs = dict(fixed_calendar=_source_calendar(conv.fixed_calendar),
                          fixed_tenor=ql.Period(frequency),
                          fixed_convention=_bday(conv.fixed_convention),
                          fixed_day_count=_day_counter(conv.fixed_day_counter))
            if discount and not single_curve:
                raise UnsupportedSensitivityError("discount par IRS requires single-curve scope")
        elif kind == "FRA":
            conv = _fra_convention(conventions, convention_id)
            index_name = index_name or conv.index_name
            if index_name != conv.index_name:
                raise UnsupportedSensitivityError("par FRA convention index differs from selected index")
        else:
            raise UnsupportedSensitivityError(f"unsupported selected par instrument {kind!r}")
        if not discount and not index_name:
            raise UnsupportedSensitivityError("par index curve lacks its projection index")
        result.append(RateParInstrument(key, tenor, kind, convention_id, currency,
                                        index_name, single_curve,
                                        index_override=overrides.get(index_name.upper()),
                                        discount_curve_name=discount_curve_name, **kwargs))
    return tuple(result)


def par_quotes_and_pillars(instruments: Sequence[RateParInstrument | CrossCurrencyParInstrument], market: BuiltMarket,
                           *, at_par: bool, value: bool = True,
                           native_ore_index_binding: bool = False,
                           discount_index_curves: Mapping[str, ql.YieldTermStructure] | None = None
                           ) -> tuple[dict[RiskFactorKey, float], dict[RiskFactorKey, ql.Date]]:
    """Create helpers on the selected simulated market, or resolve dates only."""
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    rates, dates = {}, {}
    try:
        settings.evaluationDate = asof
        with coupon_mode(at_par):
            for spec in instruments:
                if isinstance(spec, CrossCurrencyParInstrument):
                    rates[spec.key], dates[spec.key] = cross_currency_par_rate_and_pillar(
                        spec, asof, market.discount_curves, market.forwarding_curves,
                        market.fx_spots_asof, market.index_overrides,
                        at_par=at_par, value=value)
                    continue
                discount = market.discount_curves.get(spec.currency)
                if spec.key.kind == "DISCOUNT_CURVE":
                    forward = discount
                else:
                    forward = market.forwarding_curves.get(spec.key.qualifier)
                    if spec.discount_curve_name is not None:
                        named = (discount_index_curves or {}).get(spec.discount_curve_name)
                        if named is None:
                            raise UnsupportedSensitivityError(
                                f"selected par helper discount index {spec.discount_curve_name} is unresolved")
                        discount = named
                if discount is None or forward is None:
                    raise UnsupportedSensitivityError("selected par helper has an unresolved curve")
                if spec.single_curve:
                    discount = forward
                rate, pillar = par_rate_and_pillar(
                    spec, asof, discount, forward, at_par=at_par, value=value,
                    native_ore_index_binding=native_ore_index_binding)
                rates[spec.key] = rate
                dates[spec.key] = pillar
    finally:
        settings.evaluationDate = previous
    return rates, dates
