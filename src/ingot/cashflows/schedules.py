"""Bounded fixed and IBOR coupon schedule/payment convention adapter."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

import QuantLib as ql

from ingot.conventions.daycounts import year_fraction
from ingot.conventions.indices import IndexDates, resolve_index_dates


def _ql_date(value: date) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError("expected a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _calendar(name: str) -> ql.Calendar:
    table = {
        "TARGET": ql.TARGET, "TGT": ql.TARGET, "EUTA": ql.TARGET, "EUR": ql.TARGET,
        "UK": ql.UnitedKingdom, "GBLO": ql.UnitedKingdom, "GBP": ql.UnitedKingdom,
        "UNITEDKINGDOM": ql.UnitedKingdom,
        "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "USNY": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "UNITEDSTATES": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
        "US-FED": lambda: ql.UnitedStates(ql.UnitedStates.FederalReserve),
        "US-GOV": lambda: ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        "US-SOFR": lambda: ql.UnitedStates(ql.UnitedStates.SOFR),
        "CHF": ql.Switzerland, "ZUB": ql.Switzerland,
        "JPY": ql.Japan, "JP": ql.Japan,
        "RUB": ql.Russia, "SS": ql.Sweden,
        "ZAR": ql.SouthAfrica,  # ORE calendarparser.cpp's named currency-code alias
    }
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"unsupported calendar {name!r}")
    key = name.strip().upper()
    if key in table:
        return table[key]()

    # Pinned ORE splits comma/joint-calendar syntax, discards the join token,
    # then constructs QuantLib::JointCalendar with its JoinHolidays default.
    parts = [part.strip() for part in key.replace("(", ",").replace(")", ",").split(",")]
    calendars = [part for part in parts if part and part not in {"JOINHOLIDAYS", "JOINBUSINESSDAYS"}]
    if len(calendars) < 2:
        raise ValueError(f"unsupported calendar {name!r}")
    return ql.JointCalendar([_calendar(part) for part in calendars])


def _convention(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    if not isinstance(name, str) or name.strip().upper() not in table:
        raise ValueError(f"unsupported business-day convention {name!r}")
    return table[name.strip().upper()]


@dataclass(frozen=True, slots=True)
class ScheduleTerms:
    start: date
    end: date
    tenor: str
    calendar: str
    convention: str
    term_convention: str
    rule: str
    end_of_month: bool
    payment_lag: int
    payment_calendar: str
    payment_convention: str
    coupon_day_count: str
    notional: float
    payer: bool
    fixed_rate: float | None = None
    index_name: str | None = None
    spread: float = 0.0
    first_date: date | None = None
    next_to_last_date: date | None = None
    fixing_days: int | None = None
    notional_initial_exchange: bool = False
    notional_final_exchange: bool = False
    notional_payment_lag: int = 0

    def __post_init__(self) -> None:
        _ql_date(self.start)
        _ql_date(self.end)
        if self.end <= self.start:
            raise ValueError("schedule end must follow start")
        if (self.fixed_rate is None) == (self.index_name is None):
            raise ValueError("exactly one fixed_rate or index_name is required")
        if isinstance(self.payment_lag, bool) or not isinstance(self.payment_lag, int) or self.payment_lag < 0:
            raise ValueError("payment_lag must be non-negative business days")
        if self.fixing_days is not None and (
                isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int)
                or self.fixing_days < 0):
            raise ValueError("fixing_days must be a non-negative integer or None")
        if (not isinstance(self.notional_initial_exchange, bool)
                or not isinstance(self.notional_final_exchange, bool)
                or isinstance(self.notional_payment_lag, bool)
                or not isinstance(self.notional_payment_lag, int)
                or self.notional_payment_lag < 0):
            raise ValueError("invalid notional exchange flags or payment lag")
        if not isinstance(self.payer, bool) or not isfinite(self.notional) or self.notional <= 0:
            raise ValueError("invalid payer or notional")
        if not isfinite(self.spread) or (self.fixed_rate is not None and not isfinite(self.fixed_rate)):
            raise ValueError("rate and spread must be finite")
        if not isinstance(self.rule, str) or self.rule.strip().upper() not in {"FORWARD", "BACKWARD"}:
            raise ValueError("only forward and backward schedules are supported")
        object.__setattr__(self, "rule", self.rule.strip().upper().title())
        for value in (self.first_date, self.next_to_last_date):
            if value is not None and not self.start < value < self.end:
                raise ValueError("stub date must be strictly inside schedule")
        if self.first_date and self.next_to_last_date and self.first_date >= self.next_to_last_date:
            raise ValueError("first stub date must precede next-to-last date")
        _calendar(self.calendar)
        _calendar(self.payment_calendar)
        _convention(self.convention)
        _convention(self.term_convention)
        _convention(self.payment_convention)
        year_fraction(self.coupon_day_count, self.start, self.end)


@dataclass(frozen=True, slots=True)
class ScheduleCoupon:
    number: int
    unadjusted_start: date
    unadjusted_end: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_accrual: float
    notional: float
    payer: bool
    fixed_rate: float | None
    spread: float
    index_dates: IndexDates | None

    def signed_amount(self, raw_index_fixing: float | None = None) -> float:
        rate = self.fixed_rate if self.fixed_rate is not None else raw_index_fixing
        if rate is None or not isfinite(rate):
            raise ValueError("floating coupon requires a finite raw index fixing")
        amount = self.notional * self.coupon_accrual * (rate + self.spread)
        return -amount if self.payer else amount


def compile_schedule(terms: ScheduleTerms, *, dated_notionals: object = None,
                     dated_rates: object = None, payment_dates: object = None) -> tuple[ScheduleCoupon, ...]:
    """Compile explicit ORE-style dates; dated step rules remain unsupported."""
    if not isinstance(terms, ScheduleTerms):
        raise TypeError("terms must be ScheduleTerms")
    if any(value is not None for value in (dated_notionals, dated_rates, payment_dates)):
        raise ValueError("dated notionals, rates and explicit payment dates are unsupported")
    calendar = _calendar(terms.calendar)
    payment_calendar = _calendar(terms.payment_calendar)
    convention = _convention(terms.convention)
    term_convention = _convention(terms.term_convention)
    pay_convention = _convention(terms.payment_convention)
    try:
        tenor = ql.Period(terms.tenor)
    except Exception as exc:
        raise ValueError(f"unsupported tenor {terms.tenor!r}") from exc
    if tenor.length() <= 0:
        raise ValueError("tenor must be positive")
    rule = ql.DateGeneration.Forward if terms.rule == "Forward" else ql.DateGeneration.Backward
    first = _ql_date(terms.first_date) if terms.first_date else ql.Date()
    penultimate = _ql_date(terms.next_to_last_date) if terms.next_to_last_date else ql.Date()
    args = (_ql_date(terms.start), _ql_date(terms.end), tenor, calendar,
            convention, term_convention, rule, terms.end_of_month, first, penultimate)
    adjusted = list(ql.Schedule(*args))
    raw = list(ql.Schedule(_ql_date(terms.start), _ql_date(terms.end), tenor,
                           ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                           rule, terms.end_of_month, first, penultimate))
    if len(adjusted) != len(raw) or len(adjusted) < 2:
        raise ValueError("adjusted and unadjusted schedules do not align")
    result = []
    for number, (start, end, raw_start, raw_end) in enumerate(
            zip(adjusted, adjusted[1:], raw, raw[1:]), start=1):
        payment = payment_calendar.advance(end, terms.payment_lag, ql.Days, pay_convention)
        index_dates = None
        if terms.index_name is not None:
            from ingot.conventions.indices import make_index, resolve_index
            convention = resolve_index(terms.index_name)
            if not convention.overnight:
                index = make_index(terms.index_name)
                fixing_days = index.fixingDays() if terms.fixing_days is None else terms.fixing_days
                fixing_qld = (index.fixingDate(start) if fixing_days == index.fixingDays()
                              else index.fixingCalendar().advance(start, -fixing_days, ql.Days))
                fixing = _pydate(fixing_qld)
                index_dates = resolve_index_dates(terms.index_name, fixing)
        result.append(ScheduleCoupon(number, _pydate(raw_start), _pydate(raw_end),
            _pydate(start), _pydate(end), _pydate(payment),
            year_fraction(terms.coupon_day_count, _pydate(start), _pydate(end)),
            terms.notional, terms.payer, terms.fixed_rate, terms.spread, index_dates))
    return tuple(result)


def notional_exchange_payment_dates(
    terms: ScheduleTerms, coupons: tuple[ScheduleCoupon, ...],
) -> tuple[date | None, date | None]:
    """Resolve ORE's initial/final notional payment dates from the coupon leg."""
    if not coupons:
        raise ValueError("notional exchanges require a compiled coupon schedule")
    calendar = _calendar(terms.payment_calendar)
    convention = _convention(terms.payment_convention)

    def advance(day: date) -> date:
        return _pydate(calendar.advance(
            _ql_date(day), terms.notional_payment_lag, ql.Days, convention,
        ))

    initial = advance(coupons[0].accrual_start) if terms.notional_initial_exchange else None
    final = advance(coupons[-1].accrual_end) if terms.notional_final_exchange else None
    return initial, final


__all__ = ["ScheduleTerms", "ScheduleCoupon", "compile_schedule",
           "notional_exchange_payment_dates"]
