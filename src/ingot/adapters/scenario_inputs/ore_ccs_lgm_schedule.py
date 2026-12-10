"""Resolve CCS fixing periods and ORE pseudo-fixing updates from index conventions."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Iterable, Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.products.ccs import CCSContractBook, CCSCoupon
from ingot.scenario_pricing.ccs_lgm_types import (
    CouponKey, FixingKey, LgmCCSFXBackfill, LgmCCSFXResetPeriod,
    LgmCCSIndexBackfill, LgmCCSIndexPeriod, LgmCCSPathBindings, source_fx_fixing_pairs,
)
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _next_valid_fixing_date(index, end: date) -> date:
    """Apply FixingManager's adjusted end and next-valid-index-date rule."""
    calendar = index.fixingCalendar()
    candidate = calendar.adjust(_qdate(end), ql.Following)
    for _ in range(15):
        if index.isValidFixingDate(candidate):
            return _pydate(candidate)
        candidate += 1
    raise ValueError("index has no valid fixing date shortly after a scenario update")


@dataclass(frozen=True, slots=True)
class LgmFXFixingConvention:
    """Resolved FX-index value-date convention supplied by the ORE adapter."""

    source_reference: str
    base_currency: str
    quote_currency: str
    fixing_calendar: ql.Calendar
    settlement_days: int

    def __post_init__(self) -> None:
        base, quote = self.base_currency.upper(), self.quote_currency.upper()
        if (not self.source_reference or len(base) != 3 or len(quote) != 3
                or base == quote or isinstance(self.settlement_days, bool)
                or not isinstance(self.settlement_days, int) or self.settlement_days < 0
                or not isinstance(self.fixing_calendar, ql.Calendar)):
            raise ValueError("FX fixing convention requires an explicit pair, calendar and settlement lag")
        object.__setattr__(self, "base_currency", base)
        object.__setattr__(self, "quote_currency", quote)

    def value_date(self, fixing_date: date) -> date:
        if not self.is_valid_fixing_date(fixing_date):
            raise ValueError(f"invalid FX fixing date {fixing_date} for {self.source_reference}")
        value = self.fixing_calendar.advance(
            _qdate(fixing_date), self.settlement_days, ql.Days)
        return _pydate(value)

    def spot_value_date(self, valuation_date: date) -> date:
        adjusted = self.fixing_calendar.adjust(_qdate(valuation_date), ql.Following)
        value = self.fixing_calendar.advance(adjusted, self.settlement_days, ql.Days)
        return _pydate(value)

    def is_valid_fixing_date(self, value: date) -> bool:
        return self.fixing_calendar.isBusinessDay(_qdate(value))


def _fx_update_fixing_date(convention: LgmFXFixingConvention, end: date) -> date:
    candidate = convention.fixing_calendar.adjust(_qdate(end), ql.Following)
    for _ in range(15):
        if convention.is_valid_fixing_date(_pydate(candidate)):
            return _pydate(candidate)
        candidate += 1
    raise ValueError("FX index has no valid fixing date shortly after a scenario update")


def resolve_ore_fx_fixing_conventions(
    conventions_xml: bytes,
    source_references: Iterable[str],
) -> Mapping[str, LgmFXFixingConvention]:
    """Resolve FX reset calendars and spot lags from selected ORE conventions."""
    root = ET.fromstring(conventions_xml)
    requested = set(source_references)
    if not requested or any(not name for name in requested):
        raise ValueError("selected FX convention references must be explicit")
    nodes = {}
    for node in root.findall(".//FX"):
        identifiers = node.findall("./Id")
        if len(identifiers) != 1 or not (identifiers[0].text or "").strip():
            continue
        name = identifiers[0].text.strip()
        if name in requested:
            if name in nodes:
                raise ValueError(f"duplicate ORE FX fixing convention {name}")
            nodes[name] = node
    if set(nodes) != requested:
        missing = sorted(requested - set(nodes))
        raise ValueError(f"missing selected ORE FX fixing conventions: {missing}")
    calendar_builders = {
        "TARGET": ql.TARGET,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "UK": ql.UnitedKingdom,
    }
    result = {}
    for name, node in nodes.items():
        fields = {}
        for child in node:
            if child.tag in fields:
                raise ValueError(f"duplicate ORE FX fixing convention field {child.tag}: {name}")
            fields[child.tag] = (child.text or "").strip()
        required = {
            "Id", "SpotDays", "SourceCurrency", "TargetCurrency",
            "AdvanceCalendar", "SpotRelative",
        }
        if (not required.issubset(fields) or set(fields) - (required | {"PointsFactor"})
                or fields["Id"] != name or fields["SpotRelative"].lower() != "true"):
            raise ValueError(f"unsupported ORE FX fixing convention fields: {name}")
        try:
            settlement_days = int(fields["SpotDays"])
            calendar_names = tuple(value.strip() for value in fields["AdvanceCalendar"].split(",")
                                   if value.strip())
            calendars = [calendar_builders[value]() for value in calendar_names]
        except (ValueError, KeyError) as exc:
            raise ValueError(f"unsupported ORE FX calendar or settlement lag: {name}") from exc
        if not calendars or settlement_days < 0:
            raise ValueError(f"invalid ORE FX calendar or settlement lag: {name}")
        calendar = calendars[0] if len(calendars) == 1 else ql.JointCalendar(*calendars)
        result[name] = LgmFXFixingConvention(
            name, fields["SourceCurrency"], fields["TargetCurrency"],
            calendar, settlement_days,
        )
    return result


def _index_period(index: ql.IborIndex, fixing_date: date) -> LgmCCSIndexPeriod:
    fixing = _qdate(fixing_date)
    if not index.isValidFixingDate(fixing):
        raise ValueError(f"contractual fixing date is invalid for {index.name()}: {fixing_date}")
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    accrual = float(index.dayCounter().yearFraction(value, maturity))
    return LgmCCSIndexPeriod(_pydate(value), _pydate(maturity), accrual)


def _coupon_index_period(index: ql.IborIndex, coupon: CCSCoupon) -> LgmCCSIndexPeriod:
    """Resolve the IborCoupon reference-period dates, including short stubs."""
    if coupon.fixing_date is None:
        raise ValueError("floating CCS coupon lacks its source fixing date")
    fixing = _qdate(coupon.fixing_date)
    if not index.isValidFixingDate(fixing):
        raise ValueError(f"contractual fixing date is invalid for {index.name()}: {fixing}")
    value, maturity, accrual = ql_ibor_coupon_projection_period(
        index, fixing, _qdate(coupon.accrual_end),
        fixing_days=index.fixingDays(), at_par=True,
    )
    return LgmCCSIndexPeriod(_pydate(value), _pydate(maturity), accrual)


def _index_backfill(index: ql.IborIndex, update_date: date) -> LgmCCSIndexBackfill:
    forecast_fixing = _next_valid_fixing_date(index, update_date)
    period = _index_period(index, forecast_fixing)
    return LgmCCSIndexBackfill(
        update_date, forecast_fixing, period.value_date,
        period.maturity_date, period.accrual,
    )


def build_lgm_ccs_path_bindings(
    book: CCSContractBook,
    market: LgmScenarioMarket,
    *,
    ibor_indices: Mapping[str, ql.IborIndex],
    fx_conventions: Mapping[str, LgmFXFixingConvention],
    observed_fixings: Mapping[FixingKey, float],
    observed_fx_fixings: Mapping[FixingKey, float],
    source_sha256: tuple[tuple[str, str], ...] = (),
    asof_fixing_treatment: AsOfFixingTreatment = AsOfFixingTreatment.RESOLVED_AT_T0,
) -> LgmCCSPathBindings:
    """Bind contractual periods and FixingManager backfills without new path dates.

    A pseudo fixing is forecast once from the scenario market at the first
    configured grid update after its contractual fixing date, then reused for
    that coupon when later monthly marks are valued.
    """
    # ORE updates fixings on valuation/default dates only. StickyDate
    # closeout rows are scenario states, not additional fixing updates.
    dates = tuple(market.fixing_update_dates)
    asof, horizon = dates[0], dates[-1]
    if not isinstance(asof_fixing_treatment, AsOfFixingTreatment):
        raise ValueError("explicit CCS as-of fixing treatment is required")
    update_asof = asof_fixing_treatment is AsOfFixingTreatment.ORE_UPDATE_INTERVAL
    def unresolved(day):
        return day > asof or (update_asof and day == asof)
    active = tuple(
        coupon for contract in book.contracts for coupon in contract.coupons
        if coupon.payment_date > asof and coupon.index is not None
        and coupon.fixing_date is not None and unresolved(coupon.fixing_date)
    )
    required_indices = {coupon.index for coupon in active}
    indices = dict(ibor_indices)
    if (set(indices) != required_indices
            or any(not isinstance(index, ql.IborIndex) for index in indices.values())):
        raise ValueError("resolved Ibor indices must exactly cover active CCS fixing names")
    reset_pairs = {key: pair for key, pair in source_fx_fixing_pairs(book, asof).items()
                   if unresolved(key[1])}
    required_fx_indices = {name for name, _day in reset_pairs}
    conventions = dict(fx_conventions)
    if (set(conventions) != required_fx_indices
            or any(name != item.source_reference for name, item in conventions.items())):
        raise ValueError("resolved FX fixing conventions must exactly cover active reset indices")
    periods: dict[CouponKey, LgmCCSIndexPeriod] = {}
    backfills: dict[CouponKey, LgmCCSIndexBackfill] = {}
    for coupon in active:
        key = coupon.trade_id, coupon.leg_no, coupon.number
        index = indices[coupon.index]
        periods[key] = _coupon_index_period(index, coupon)
        if coupon.fixing_date < horizon:
            update_row = bisect_right(dates, coupon.fixing_date)
            if update_row >= len(dates):
                raise ValueError("active index fixing has no later scenario update")
            backfills[key] = _index_backfill(index, dates[update_row])
    reset_periods = {}
    fx_backfills = {}
    for key, pair in reset_pairs.items():
        convention = conventions[key[0]]
        if pair != (convention.base_currency, convention.quote_currency):
            raise ValueError("CCS FX reset orientation differs from its resolved FX index")
        fixing_date = key[1]
        reset_periods[key] = LgmCCSFXResetPeriod(
            fixing_date, convention.value_date(fixing_date),
            tuple((valuation_date, convention.spot_value_date(valuation_date))
                  for valuation_date in dates if valuation_date <= fixing_date))
        if fixing_date < horizon:
            update_row = bisect_right(dates, fixing_date)
            if update_row >= len(dates):
                raise ValueError("active FX fixing has no later scenario update")
            update_date = dates[update_row]
            forecast_date = _fx_update_fixing_date(convention, update_date)
            fx_backfills[key] = LgmCCSFXBackfill(
                update_date, forecast_date, convention.value_date(forecast_date),
                convention.spot_value_date(update_date))
    for name, value in (*observed_fixings.items(), *observed_fx_fixings.items()):
        if not isfinite(float(value)):
            raise ValueError(f"nonfinite historical fixing for {name}")
    return LgmCCSPathBindings(
        book, market, periods, observed_fixings, observed_fx_fixings,
        reset_periods, backfills, fx_backfills, source_sha256, asof_fixing_treatment,
    )


__all__ = [
    "LgmFXFixingConvention", "build_lgm_ccs_path_bindings",
    "resolve_ore_fx_fixing_conventions",
]
