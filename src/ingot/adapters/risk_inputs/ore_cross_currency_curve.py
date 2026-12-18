"""QuantLib recipe for source-configured FX-forward/resettable-basis curves."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_cross_currency_declarations import (
    ConfiguredCrossCurrencySegment, _currency_pair, _source_flag,
)
from ingot.conventions.indices import IndexOverrideSpec, make_index, resolve_index
from ingot.market.ql_conventions import _bday, _date, _day_counter, _period, _source_calendar
from ingot.market_builders.helper_curve import HelperPillar, bootstrap_helper_curve
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisPillar, ResettableBasisQuote,
    bootstrap_resettable_cross_currency_basis_curve,
)
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.market_inputs.ore_helper_fixings import selected_index_history
from ingot.domain.fixings import FixingSelection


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
    maturities = []
    quote_points = {}
    for quote_id in segment.quote_ids:
        parts = quote_id.split("/")
        if len(parts) == 5 and parts[-1].upper() in {"ON", "TN", "SN"}:
            value = quote_values.get(quote_id)
            if value is not None and isfinite(value):
                quote_points[parts[-1].upper()] = float(value) / factor
    for quote_id in segment.quote_ids:
        parts = quote_id.split("/")
        if (len(parts) != 5 or parts[:2] != ["FXFWD", "RATE"]
                or (parts[2].upper(), parts[3].upper()) != (source, target)):
            raise UnsupportedSensitivityError(
                f"selected FX-forward quote {quote_id!r} has unsupported pair orientation"
            )
        tenor = parts[4].upper()
        short_tenor = tenor in {"ON", "TN", "SN"}
        try:
            maturity = asof + (ql.Period({"ON": 1, "TN": 2, "SN": 3}[tenor], ql.Days)
                               if short_tenor else _period(tenor))
        except Exception as exc:
            raise UnsupportedSensitivityError(
                f"selected FX-forward quote {quote_id!r} has invalid tenor"
            ) from exc
        if maturity <= asof or (maturities and maturity <= maturities[-1]):
            raise UnsupportedSensitivityError("selected FX-forward tenors must be unique and ascending")
        maturities.append(maturity)
        quote_value = quote_values.get(quote_id)
        if quote_value is None or not isfinite(quote_value):
            raise UnsupportedSensitivityError(f"selected FX-forward quote {quote_id!r} is missing or invalid")
        if short_tenor:
            if start_days > 2:
                continue
            if tenor == "ON":
                helper_start_days = 0
                if start_days == 0:
                    adjusted_spot = float(spot_value)
                elif start_days == 1:
                    adjusted_spot = float(spot_value) - quote_points["ON"]
                else:
                    if "TN" not in quote_points:
                        continue
                    adjusted_spot = float(spot_value) - quote_points["ON"] - quote_points["TN"]
            elif tenor == "TN":
                helper_start_days = 1
                adjusted_spot = float(spot_value) - quote_points["TN"]
            else:
                helper_start_days = start_days
                adjusted_spot = float(spot_value)
            helper = ql.FxSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(float(quote_value) / factor)),
                ql.QuoteHandle(ql.SimpleQuote(adjusted_spot)),
                ql.Period(1, ql.Days), helper_start_days, calendar, convention,
                False, known_currency == source, external,
            )
        else:
            helper = ql.FxSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(float(quote_value) / factor)), spot_handle,
                _period(tenor), start_days, calendar, convention,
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
                 dependencies: Mapping[str, ql.YieldTermStructure],
                 index_overrides: Mapping[str, Mapping[str, IndexOverrideSpec]],
                 fx_curve: ql.YieldTermStructure, day_counter: ql.DayCounter,
                 fixing_selection: FixingSelection | None = None):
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
    # ORE selects the opposite-currency discount from the basis segment,
    # not from either projection curve's own bootstrap recipe. It can be
    # an IborFallback or another already-built source curve. The calibrated
    # currency uses the trial curve, so the fixed handles are placeholders
    # for that side and used only for the opposite side.
    other_currency = target if curve_currency == source else source
    basis_discount_id = segment.discount_curve_id
    if (basis_discount_id not in dependencies
            or curve_currencies.get(basis_discount_id) != other_currency):
        raise UnsupportedSensitivityError(
            "resettable basis requires the selected basis discount curve for the other currency")
    external_discount = dependencies[basis_discount_id]

    flat_index = make_index(
        flat_id, forwarding_curve=ql.YieldTermStructureHandle(dependencies[flat_curve_id]),
        override=index_overrides[flat_curve_id].get(flat_convention.name))
    spread_index = make_index(
        spread_id, forwarding_curve=ql.YieldTermStructureHandle(dependencies[spread_curve_id]),
        override=index_overrides[spread_curve_id].get(spread_convention.name))
    basis_calendar = _source_calendar(basis_fields.get("SettlementCalendar"))
    fx_calendar = _source_calendar(fx_fields.get("AdvanceCalendar"))
    if basis_calendar is None or fx_calendar is None:
        raise UnsupportedSensitivityError("resettable basis needs configured settlement calendars")
    roll = _bday(basis_fields.get("RollConvention", ""))
    reset_reference = basis_calendar.advance(asof, settlement_days, ql.Days)
    fx_spot_date = fx_calendar.advance(
        fx_calendar.adjust(asof), int(fx_fields["SpotDays"]), ql.Days,
        _bday(fx_fields.get("Convention", "F") or "F"))
    spot = float(quote_values[segment.spot_rate_id])
    flat_coupon_tenor = _period(basis_fields.get(
        "FlatTenor", flat_convention.tenor or "3M").strip())
    spread_coupon_tenor = _period(basis_fields.get(
        "SpreadTenor", spread_convention.tenor or "3M").strip())
    rows_list = []
    maturities = []
    for key in segment.quote_ids:
        parts = key.split("/")
        if (len(parts) != 7 or parts[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                or parts[2].upper() != flat_convention.currency
                or parts[4].upper() != spread_convention.currency):
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {key!r} has unsupported currency orientation"
            )
        try:
            flat_tenor, spread_tenor, maturity_tenor = map(_period, (parts[3], parts[5], parts[6]))
        except Exception as exc:
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {key!r} has unsupported tenor declaration"
            ) from exc
        expected_flat = _period(flat_convention.tenor or "1D")
        expected_spread = _period(spread_convention.tenor or "1D")
        if flat_tenor != expected_flat or spread_tenor != expected_spread:
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {key!r} tenor differs from its index convention"
            )
        maturity = asof + maturity_tenor
        if maturity <= asof or (maturities and maturity <= maturities[-1]):
            raise UnsupportedSensitivityError("selected cross-currency basis tenors must be unique and ascending")
        maturities.append(maturity)
        if key not in quote_values:
            raise UnsupportedSensitivityError("resettable basis curve is missing a selected source quote")
        rows_list.append(ResettableBasisQuote(key, parts[-1], float(quote_values[key])))
    rows = tuple(rows_list)
    with selected_index_history(spread_index, fixing_selection, spread_id), \
            selected_index_history(flat_index, fixing_selection, flat_id):
        return bootstrap_resettable_cross_currency_basis_curve(
            asof=asof, base_dates=tuple(fx_curve.dates()),
            base_discounts=tuple(float(fx_curve.discount(day)) for day in fx_curve.dates()),
            quotes=rows, source_currency=source, target_currency=target,
            fx_source_currency=source, fx_target_currency=target, spot_conversion=spot,
            reset_reference_date=reset_reference, fx_spot_settlement_date=fx_spot_date,
            settlement_days=settlement_days,
            calendar=basis_calendar, fx_calendar=basis_calendar, roll=roll,
            reference_coupon_tenor=spread_coupon_tenor,
            reset_coupon_tenor=flat_coupon_tenor, reference_index=spread_index,
            reset_index=flat_index, fixed_source_discount=external_discount,
            fixed_target_discount=external_discount, calibrate_currency=curve_currency,
            day_counter=day_counter,
        )


def build_cross_currency_curve(
    *, asof: date, curve_id: str, curve_currency: str,
    fx_segment: ConfiguredCrossCurrencySegment,
    basis_segment: ConfiguredCrossCurrencySegment,
    fx_fields: Mapping[str, str], basis_fields: Mapping[str, str],
    quote_values: Mapping[str, float], curve_currencies: Mapping[str, str],
    dependencies: Mapping[str, ql.YieldTermStructure],
    index_overrides: Mapping[str, Mapping[str, IndexOverrideSpec]],
    day_counter_name: str, extrapolate: bool,
    fixing_selection: FixingSelection | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...], tuple[ResettableBasisPillar, ...]]:
    """Apply source-resolved helper conventions and the shared curve kernels."""
    allowed_fx = {"Id", "SpotDays", "SourceCurrency", "TargetCurrency", "PointsFactor",
                  "AdvanceCalendar", "SpotRelative", "Convention"}
    allowed_basis = {"Id", "SettlementDays", "SettlementCalendar", "RollConvention",
                     "FlatIndex", "SpreadIndex", "IsResettable", "FlatIndexIsResettable"}
    allowed_basis.update({"FlatTenor", "SpreadTenor"})
    unsupported_fx = set(fx_fields) - allowed_fx
    unsupported_basis = set(basis_fields) - allowed_basis
    if unsupported_fx or unsupported_basis:
        fields = sorted(unsupported_fx | unsupported_basis)
        raise UnsupportedSensitivityError(
            "selected cross-currency conventions declare unsupported fields: " + ", ".join(fields)
        )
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
            curve_currencies, dependencies, index_overrides, fx_curve,
            _day_counter(day_counter_name), fixing_selection)
        if extrapolate:
            basis_curve.enableExtrapolation()
        return basis_curve, fx_pillars, basis_pillars
    finally:
        settings.evaluationDate = old_date


__all__ = ["build_cross_currency_curve"]
