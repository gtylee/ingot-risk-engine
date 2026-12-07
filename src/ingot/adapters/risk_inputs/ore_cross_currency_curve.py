"""QuantLib recipe for source-configured FX-forward/resettable-basis curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import make_index, resolve_index
from ingot.market.ql_conventions import _bday, _date, _day_counter, _period, _source_calendar
from ingot.market_builders.helper_curve import HelperPillar, bootstrap_helper_curve
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisPillar, ResettableBasisQuote,
    bootstrap_resettable_cross_currency_basis_curve,
)
from ingot.market_types import SelectedCurveSpec
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredCrossCurrencySegment:
    kind: str
    convention_id: str
    quote_ids: tuple[str, ...]
    discount_curve_id: str
    spot_rate_id: str
    projection_domestic_id: str = ""
    projection_foreign_id: str = ""


def _source_flag(value: str, label: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0", ""}:
        return False
    raise UnsupportedSensitivityError(f"selected {label} flag {value!r} is invalid")


def _currency_pair(quote_id: str) -> tuple[str, str]:
    parts = quote_id.split("/")
    if (len(parts) != 4 or parts[:2] != ["FX", "RATE"] or len(parts[2]) != 3
            or len(parts[3]) != 3 or parts[2].upper() == parts[3].upper()):
        raise UnsupportedSensitivityError(f"selected FX source {quote_id!r} has invalid orientation")
    return parts[2].upper(), parts[3].upper()


def _fx_curve(asof: ql.Date, curve_id: str, curve_currency: str,
              segment: ConfiguredCrossCurrencySegment, fx_fields: Mapping[str, str],
              quote_values: Mapping[str, float], curve_currencies: Mapping[str, str],
              dependencies: Mapping[str, ql.YieldTermStructure],
              day_counter: ql.DayCounter, extrapolate: bool):
    source, target = _currency_pair(segment.spot_rate_id)
    known_currency = curve_currencies.get(segment.discount_curve_id)
    if ((fx_fields.get("SourceCurrency", "").upper(),
         fx_fields.get("TargetCurrency", "").upper()) != (source, target)):
        raise UnsupportedSensitivityError("FX-forward convention orientation differs from its spot quote")
    if (curve_currency not in {source, target} or known_currency not in {source, target}
            or known_currency == curve_currency or segment.discount_curve_id not in dependencies):
        raise UnsupportedSensitivityError("selected FX-forward curve and discount roles are inconsistent")
    try:
        factor = float(fx_fields["PointsFactor"])
        start_days = int(fx_fields["SpotDays"])
    except (KeyError, ValueError) as exc:
        raise UnsupportedSensitivityError("FX-forward convention needs PointsFactor and SpotDays") from exc
    if not isfinite(factor) or factor <= 0 or start_days < 0:
        raise UnsupportedSensitivityError("FX-forward convention points or settlement days are invalid")
    if fx_fields.get("SpotRelative", "false").casefold() != "true":
        start_days = 0
    calendar = _source_calendar(fx_fields.get("AdvanceCalendar"))
    if calendar is None:
        raise UnsupportedSensitivityError("FX-forward convention needs an explicit settlement calendar")
    convention = _bday(fx_fields.get("Convention", "F") or "F")
    spot_value = quote_values.get(segment.spot_rate_id)
    if spot_value is None or not isfinite(spot_value) or spot_value <= 0:
        raise UnsupportedSensitivityError(f"selected FX spot {segment.spot_rate_id!r} is missing or invalid")
    spot_handle = ql.QuoteHandle(ql.SimpleQuote(float(spot_value)))
    external = ql.YieldTermStructureHandle(dependencies[segment.discount_curve_id])
    helper_rows = []
    for quote_id in segment.quote_ids:
        quote_value = quote_values.get(quote_id)
        if quote_value is None or not isfinite(quote_value):
            raise UnsupportedSensitivityError(f"selected FX-forward quote {quote_id!r} is missing or invalid")
        helper = ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(float(quote_value) / factor)), spot_handle,
            _period(quote_id.rsplit("/", 1)[-1]), start_days, calendar, convention,
            False, known_currency == source, external,
        )
        helper_rows.append((quote_id, float(quote_value), helper, factor))
    return bootstrap_helper_curve(
        curve_id, helper_rows, asof=asof, day_counter=day_counter,
        extrapolate=extrapolate,
    )


def _basis_curve(asof: ql.Date, curve_currency: str,
                 segment: ConfiguredCrossCurrencySegment,
                 basis_fields: Mapping[str, str], fx_fields: Mapping[str, str],
                 quote_values: Mapping[str, float], curve_currencies: Mapping[str, str],
                 dependencies: Mapping[str, ql.YieldTermStructure], specs,
                 fx_curve: ql.YieldTermStructure, day_counter: ql.DayCounter):
    source, target = _currency_pair(segment.spot_rate_id)
    if segment.spot_rate_id not in quote_values:
        raise UnsupportedSensitivityError("basis segment has no selected raw FX spot source")
    try:
        settlement_days = int(basis_fields["SettlementDays"])
        flat_id, spread_id = basis_fields["FlatIndex"], basis_fields["SpreadIndex"]
    except (KeyError, ValueError) as exc:
        raise UnsupportedSensitivityError("resettable basis convention roles are incomplete") from exc
    if (not _source_flag(basis_fields.get("IsResettable", ""), "IsResettable")
            or not _source_flag(basis_fields.get("FlatIndexIsResettable", ""),
                                "FlatIndexIsResettable")
            or settlement_days < 0):
        raise UnsupportedSensitivityError("selected basis convention is not the supported resettable flat-index form")
    if segment.spot_rate_id != fx_fields.get("SpotRate", "").strip():
        raise UnsupportedSensitivityError("FX-forward and basis segments use different spot quote sources")
    try:
        flat_convention = resolve_index(flat_id)
        spread_convention = resolve_index(spread_id)
    except ValueError as exc:
        raise UnsupportedSensitivityError("resettable basis index is not in the convention registry") from exc
    if (flat_convention.currency != target or spread_convention.currency != source
            or curve_currency not in {source, target}):
        raise UnsupportedSensitivityError("resettable basis index orientation differs from the FX quote")
    flat_curve_id = (segment.projection_domestic_id if flat_convention.currency == curve_currency
                     else segment.projection_foreign_id)
    spread_curve_id = (segment.projection_domestic_id if spread_convention.currency == curve_currency
                       else segment.projection_foreign_id)
    for index_id, projection_id, convention in (
        (flat_id, flat_curve_id, flat_convention), (spread_id, spread_curve_id, spread_convention)):
        if (not projection_id or curve_currencies.get(projection_id) != convention.currency
                or projection_id not in dependencies):
            raise UnsupportedSensitivityError(f"basis projection curve for {index_id!r} is inconsistent")
    flat_spec, spread_spec = specs[flat_curve_id], specs[spread_curve_id]
    fixed_by_currency: dict[str, tuple[str, ql.YieldTermStructure]] = {}
    for convention, spec in ((flat_convention, flat_spec), (spread_convention, spread_spec)):
        discount_id = spec.discount_curve_id
        if (not discount_id or discount_id not in dependencies
                or curve_currencies.get(discount_id) != convention.currency):
            raise UnsupportedSensitivityError(
                f"basis index {convention.name!r} has no explicit same-currency discount dependency")
        previous = fixed_by_currency.setdefault(
            convention.currency, (discount_id, dependencies[discount_id]))
        if previous[0] != discount_id:
            raise UnsupportedSensitivityError("basis index roles select conflicting discount dependencies")
    if set(fixed_by_currency) != {source, target}:
        raise UnsupportedSensitivityError("resettable basis needs explicit discounts for both FX currencies")

    flat_index = make_index(
        flat_id, forwarding_curve=ql.YieldTermStructureHandle(dependencies[flat_curve_id]),
        override=flat_spec.index_overrides.get(flat_convention.name))
    spread_index = make_index(
        spread_id, forwarding_curve=ql.YieldTermStructureHandle(dependencies[spread_curve_id]),
        override=spread_spec.index_overrides.get(spread_convention.name))
    basis_calendar = _source_calendar(basis_fields.get("SettlementCalendar"))
    fx_calendar = _source_calendar(fx_fields.get("AdvanceCalendar"))
    if basis_calendar is None or fx_calendar is None:
        raise UnsupportedSensitivityError("resettable basis needs configured settlement calendars")
    roll = _bday(basis_fields.get("RollConvention", ""))
    reset_reference = basis_calendar.advance(asof, settlement_days, ql.Days)
    spot = float(quote_values[segment.spot_rate_id])
    rows = tuple(ResettableBasisQuote(key, key.rsplit("/", 1)[-1], float(quote_values[key]))
                 for key in segment.quote_ids if key in quote_values)
    if len(rows) != len(segment.quote_ids):
        raise UnsupportedSensitivityError("resettable basis curve is missing a selected source quote")
    return bootstrap_resettable_cross_currency_basis_curve(
        asof=asof, base_dates=tuple(fx_curve.dates()),
        base_discounts=tuple(float(fx_curve.discount(day)) for day in fx_curve.dates()),
        quotes=rows, source_currency=source, target_currency=target,
        fx_source_currency=source, fx_target_currency=target, spot_conversion=spot,
        reset_reference_date=reset_reference, settlement_days=settlement_days,
        calendar=basis_calendar, fx_calendar=fx_calendar, roll=roll,
        coupon_tenor=spread_index.tenor(), reference_index=spread_index,
        reset_index=flat_index, fixed_source_discount=fixed_by_currency[source][1],
        fixed_target_discount=fixed_by_currency[target][1], calibrate_currency=curve_currency,
        day_counter=day_counter,
    )


def build_cross_currency_curve(
    *, asof: date, curve_id: str, curve_currency: str,
    fx_segment: ConfiguredCrossCurrencySegment,
    basis_segment: ConfiguredCrossCurrencySegment,
    fx_fields: Mapping[str, str], basis_fields: Mapping[str, str],
    quote_values: Mapping[str, float], curve_currencies: Mapping[str, str],
    dependencies: Mapping[str, ql.YieldTermStructure], specs,
    day_counter_name: str, extrapolate: bool,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...], tuple[ResettableBasisPillar, ...]]:
    """Apply source-resolved helper conventions and the shared curve kernels."""
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    settings.evaluationDate = _date(asof)
    try:
        fx_curve, fx_pillars = _fx_curve(
            _date(asof), curve_id, curve_currency, fx_segment, fx_fields,
            quote_values, curve_currencies, dependencies,
            _day_counter(day_counter_name), extrapolate)
        basis_curve, basis_pillars = _basis_curve(
            _date(asof), curve_currency, basis_segment, basis_fields,
            {**fx_fields, "SpotRate": fx_segment.spot_rate_id}, quote_values,
            curve_currencies, dependencies, specs, fx_curve,
            _day_counter(day_counter_name))
        if extrapolate:
            basis_curve.enableExtrapolation()
        return basis_curve, fx_pillars, basis_pillars
    finally:
        settings.evaluationDate = old_date


__all__ = ["ConfiguredCrossCurrencySegment", "build_cross_currency_curve"]
