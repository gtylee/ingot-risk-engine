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


def validate_resettable_cross_currency_declarations(
    *, asof: ql.Date, fx_segment: ConfiguredCrossCurrencySegment,
    basis_segment: ConfiguredCrossCurrencySegment, fx_fields: Mapping[str, str],
    basis_fields: Mapping[str, str],
) -> None:
    """Validate selected resettable convention and quote axes before quote loading."""
    allowed_fx = {"Id", "SpotDays", "SourceCurrency", "TargetCurrency", "PointsFactor",
                  "AdvanceCalendar", "SpotRelative", "Convention"}
    allowed_basis = {"Id", "SettlementDays", "SettlementCalendar", "RollConvention",
                     "FlatIndex", "SpreadIndex", "IsResettable", "FlatIndexIsResettable",
                     "FlatTenor", "SpreadTenor"}
    unsupported = (set(fx_fields) - allowed_fx) | (set(basis_fields) - allowed_basis)
    if unsupported:
        raise UnsupportedSensitivityError(
            "selected cross-currency conventions declare unsupported fields: "
            + ", ".join(sorted(unsupported)))
    source, target = _currency_pair(fx_segment.spot_rate_id)
    if ((fx_fields.get("SourceCurrency", "").upper(),
         fx_fields.get("TargetCurrency", "").upper()) != (source, target)
            or basis_segment.spot_rate_id != fx_segment.spot_rate_id):
        raise UnsupportedSensitivityError("FX-forward convention orientation differs from its spot quote")

    def ascending(ids: tuple[str, ...], prefix: tuple[str, ...], tenor_at: int, label: str):
        maturities = []
        for quote_id in ids:
            parts = quote_id.split("/")
            if len(parts) != len(prefix) + 1 or tuple(parts[:len(prefix)]) != prefix:
                raise UnsupportedSensitivityError(
                    f"selected {label} quote {quote_id!r} has unsupported pair orientation"
                )
            try:
                tenor = parts[tenor_at].upper()
                if label == "FX-forward" and tenor in {"ON", "TN", "SN"}:
                    maturity = asof + ql.Period(
                        {"ON": 1, "TN": 2, "SN": 3}[tenor], ql.Days)
                else:
                    maturity = asof + _period(tenor)
            except Exception as exc:
                raise UnsupportedSensitivityError(
                    f"selected {label} quote {quote_id!r} has invalid tenor"
                ) from exc
            if maturity <= asof or (maturities and maturity <= maturities[-1]):
                raise UnsupportedSensitivityError(f"selected {label} tenors must be unique and ascending")
            maturities.append(maturity)

    ascending(fx_segment.quote_ids, ("FXFWD", "RATE", source, target), 4, "FX-forward")
    try:
        flat_index = resolve_index(basis_fields["FlatIndex"])
        spread_index = resolve_index(basis_fields["SpreadIndex"])
    except (KeyError, ValueError) as exc:
        raise UnsupportedSensitivityError("resettable basis index convention is unsupported") from exc
    if not _source_flag(basis_fields.get("FlatIndexIsResettable", ""),
                        "FlatIndexIsResettable"):
        raise UnsupportedSensitivityError(
            "resettable cross-currency basis requires a resettable flat index")
    if (flat_index.currency != target or spread_index.currency != source
            or not _source_flag(basis_fields.get("IsResettable", ""), "IsResettable")):
        raise UnsupportedSensitivityError("resettable basis orientation differs from the FX quote")
    maturities = []
    for quote_id in basis_segment.quote_ids:
        parts = quote_id.split("/")
        if (len(parts) != 7 or parts[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                or parts[2].upper() != flat_index.currency
                or parts[4].upper() != spread_index.currency):
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} has unsupported currency orientation"
            )
        try:
            flat_tenor, spread_tenor, maturity_tenor = map(_period, (parts[3], parts[5], parts[6]))
        except Exception as exc:
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} has invalid tenor"
            ) from exc
        flat_index_tenor = flat_index.tenor or "1D"
        spread_index_tenor = spread_index.tenor or "1D"
        if flat_tenor != _period(flat_index_tenor) or spread_tenor != _period(spread_index_tenor):
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} tenor differs from its index convention"
            )
        maturity = asof + maturity_tenor
        if maturity <= asof or (maturities and maturity <= maturities[-1]):
            raise UnsupportedSensitivityError("selected cross-currency basis tenors must be unique and ascending")
        maturities.append(maturity)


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
        if (flat_tenor != flat_index.tenor() or spread_tenor != spread_index.tenor()):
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
    allowed_fx = {"Id", "SpotDays", "SourceCurrency", "TargetCurrency", "PointsFactor",
                  "AdvanceCalendar", "SpotRelative", "Convention"}
    allowed_basis = {"Id", "SettlementDays", "SettlementCalendar", "RollConvention",
                     "FlatIndex", "SpreadIndex", "IsResettable", "FlatIndexIsResettable"}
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
            curve_currencies, dependencies, specs, fx_curve,
            _day_counter(day_counter_name))
        if extrapolate:
            basis_curve.enableExtrapolation()
        return basis_curve, fx_pillars, basis_pillars
    finally:
        settings.evaluationDate = old_date


__all__ = ["ConfiguredCrossCurrencySegment", "build_cross_currency_curve"]
