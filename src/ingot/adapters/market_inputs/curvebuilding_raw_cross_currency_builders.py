"""Source-selected QuantLib helpers and cashflow capture for cross-currency curves."""
from __future__ import annotations

from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    _period,
)
from ingot.adapters.market_inputs.curvebuilding_raw_cross_currency_roles import (
    CrossCurrencySegment,
    fx_convention_for_pair,
    index_currency,
)
from ingot.market_builders.cross_currency_helper_cashflows import (
    cross_currency_basis_helper_cashflows,
    fx_forward_helper_cashflows,
)
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


def calendar(parts: tuple[str, ...]) -> ql.Calendar:
    calendars = {
        "TARGET": ql.TARGET,
        "UK": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "JP": ql.Japan,
        "ZUB": ql.Switzerland,
    }
    try:
        parsed = [calendars[name.strip()]() for name in parts]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw calendar {exc.args[0]}") from exc
    if len(parsed) == 1:
        return parsed[0]
    result = parsed[0]
    for value in parsed[1:]:
        result = ql.JointCalendar(result, value, ql.JoinHolidays)
    return result


def roll(value: str) -> ql.BusinessDayConvention:
    conventions = {"F": ql.Following, "MF": ql.ModifiedFollowing,
                   "P": ql.Preceding, "MP": ql.ModifiedPreceding,
                   "U": ql.Unadjusted}
    try:
        return conventions[value]
    except KeyError as exc:
        raise CurveBuildingRawError(f"unsupported raw roll convention {value!r}") from exc


def ibor_index(index_id: str, projection_curve: ql.YieldTermStructure) -> ql.IborIndex:
    parts = index_id.upper().split("-")
    key = tuple(parts[:2]) if len(parts) == 3 else ()
    constructors = {
        ("EUR", "EURIBOR"): ql.Euribor,
        ("GBP", "LIBOR"): ql.GBPLibor,
        ("USD", "LIBOR"): ql.USDLibor,
    }
    constructor = constructors.get(key)
    if constructor is None:
        raise CurveBuildingRawError(f"unsupported raw cross-currency index {index_id!r}")
    period = _period(parts[2])
    return constructor(period).clone(ql.YieldTermStructureHandle(projection_curve))


def fx_pair(spot_key: str) -> tuple[str, str]:
    parts = spot_key.split("/")
    if len(parts) != 4 or parts[:2] != ["FX", "RATE"]:
        raise CurveBuildingRawError(f"raw cross-currency spot key {spot_key!r} is invalid")
    return parts[2].upper(), parts[3].upper()


def _fx_settlement_date(asof: ql.Date, fields: Mapping[str, str]) -> ql.Date:
    days = int(fields.get("SpotDays", "-1"))
    if days < 0:
        raise CurveBuildingRawError("raw FX settlement spot days are invalid")
    cal = calendar(tuple(fields.get("AdvanceCalendar", "").split(",")))
    bdc = roll(fields.get("Convention", "F") or "F")
    return cal.advance(cal.adjust(asof), days, ql.Days, bdc)


def fx_forward_helpers(
    segment: CrossCurrencySegment,
    fields: Mapping[str, str],
    quote_values: Mapping[str, float],
    curve_ccys: Mapping[str, str],
    curves: Mapping[str, ql.YieldTermStructure],
    asof: ql.Date,
):
    source = fields.get("SourceCurrency", "").upper()
    target = fields.get("TargetCurrency", "").upper()
    known_currency = curve_ccys.get(segment.discount_curve_id)
    if (fx_pair(segment.spot_rate_id) != (source, target)
            or segment.curve_currency not in {source, target}
            or known_currency not in {source, target}
            or known_currency == segment.curve_currency
            or segment.discount_curve_id not in curves):
        raise CurveBuildingRawError("raw FX forward currency and discount roles are inconsistent")
    spot = quote_values[segment.spot_rate_id]
    factor = float(fields.get("PointsFactor", "0"))
    start_days = int(fields.get("SpotDays", "-1"))
    if factor <= 0 or start_days < 0:
        raise CurveBuildingRawError("raw FX forward points or spot convention is invalid")
    if fields.get("SpotRelative", "false").lower() != "true":
        start_days = 0
    cal = calendar(tuple(fields.get("AdvanceCalendar", "").split(",")))
    bdc = roll(fields.get("Convention", "F") or "F")
    external = curves[segment.discount_curve_id]
    spot_handle = ql.QuoteHandle(ql.SimpleQuote(spot))
    helpers = []
    for key in segment.quote_keys:
        quote = quote_values[key]
        helper = ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote / factor)), spot_handle,
            _period(key.rsplit("/", 1)[-1]), start_days, cal, bdc, False,
            known_currency == source, ql.YieldTermStructureHandle(external),
        )
        helpers.append((key, quote, helper))

    def capture(key: str, quote: float, helper: ql.RateHelper,
                bootstrap_curve: ql.YieldTermStructure) -> RateHelperCashflowGroup | None:
        if key not in segment.quote_keys:
            return None
        by_currency = {segment.curve_currency: bootstrap_curve, known_currency: external}
        return fx_forward_helper_cashflows(
            segment.curve_id, key, helper, asof=asof,
            source_currency=source, target_currency=target, spot=spot,
            source_discount_curve=by_currency[source],
            target_discount_curve=by_currency[target],
        )

    return tuple(helpers), capture


def basis_cashflow_factory(
    segment: CrossCurrencySegment,
    convention: Mapping[str, str],
    conventions_raw: bytes,
    quote_values: Mapping[str, float],
    curve_ccys: Mapping[str, str],
    curves: Mapping[str, ql.YieldTermStructure],
    asof: ql.Date,
):
    source, target = fx_pair(segment.spot_rate_id)
    fx_fields = fx_convention_for_pair(conventions_raw, source, target)
    flat_id, spread_id = convention.get("FlatIndex", ""), convention.get("SpreadIndex", "")
    flat_currency, spread_currency = index_currency(flat_id), index_currency(spread_id)
    known_currency = curve_ccys.get(segment.discount_curve_id)
    if ({source, target} != {flat_currency, spread_currency}
            or segment.curve_currency not in {source, target}
            or known_currency not in {source, target}
            or known_currency == segment.curve_currency
            or segment.discount_curve_id not in curves):
        raise CurveBuildingRawError("raw basis index, FX, and discount roles are inconsistent")
    for index_id, projection_id in (
        (flat_id, segment.projection_domestic_id if flat_currency == segment.curve_currency
         else segment.projection_foreign_id),
        (spread_id, segment.projection_domestic_id if spread_currency == segment.curve_currency
         else segment.projection_foreign_id),
    ):
        if index_currency(index_id) != curve_ccys.get(projection_id):
            raise CurveBuildingRawError(f"raw basis projection role for {index_id} is inconsistent")
    if (fx_fields.get("SourceCurrency", "").upper(),
            fx_fields.get("TargetCurrency", "").upper()) not in ((source, target), (target, source)):
        raise CurveBuildingRawError("raw basis FX settlement convention has a different currency pair")
    settlement = _fx_settlement_date(asof, fx_fields)
    spot = quote_values[segment.spot_rate_id]
    flat_is_domestic = flat_currency != source
    external = curves[segment.discount_curve_id]

    def capture(key: str, quote: float, helper: ql.RateHelper,
                bootstrap_curve: ql.YieldTermStructure) -> RateHelperCashflowGroup | None:
        if key not in segment.quote_keys:
            return None
        by_currency = {segment.curve_currency: bootstrap_curve, known_currency: external}
        return cross_currency_basis_helper_cashflows(
            segment.curve_id, key, quote, helper, asof=asof,
            source_currency=source, target_currency=target,
            base_currency=target, spot=spot, settlement_date=settlement,
            fx_discount_curves=by_currency,
            flat_index_currency=flat_currency,
            spread_index_currency=spread_currency,
            flat_is_domestic=flat_is_domestic,
        )

    return capture
