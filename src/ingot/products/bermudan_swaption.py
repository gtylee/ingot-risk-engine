"""Physical Bermudan swaption with ORE-style scheduled exercise fees."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite

import QuantLib as ql

from ingot.products.swap_leg_builder import build_nonstandard_swap, option_underlying_payer


def _date(value: date) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("calendar dates are required")
    return ql.Date(value.day, value.month, value.year)


@dataclass(frozen=True, slots=True)
class BermudanUnderlying:
    """Fixed/Ibor swap with an explicit index and optional resolved schedules."""

    start: date
    end: date
    payer: bool
    fixed_rate: float
    fixed_notionals: tuple[float, ...]
    floating_notionals: tuple[float, ...]
    index: ql.IborIndex
    schedule_calendar: ql.Calendar
    fixed_schedule: ql.Schedule | None = None
    floating_schedule: ql.Schedule | None = None
    fixed_day_counter: ql.DayCounter | None = None
    floating_day_counter: ql.DayCounter | None = None
    fixed_rates: tuple[float, ...] | None = None
    floating_gearings: tuple[float, ...] | None = None
    floating_spreads: tuple[float, ...] | None = None
    payment_convention: int | None = None
    projection_index_id: str | None = None
    reverse_option_legs_for_long: bool = False
    fixed_payment_lag: int = 0
    floating_payment_lag: int = 0
    fixed_payment_calendar: ql.Calendar | None = None
    floating_payment_calendar: ql.Calendar | None = None
    fixed_payment_convention: int | None = None
    floating_payment_convention: int | None = None

    def __post_init__(self):
        _date(self.start)
        _date(self.end)
        if self.start >= self.end or not isinstance(self.payer, bool):
            raise ValueError("underlying start/end and payer are invalid")
        if not isinstance(self.index, ql.IborIndex):
            raise ValueError("underlying requires an explicit QuantLib IborIndex")
        if (self.projection_index_id is not None
                and (not isinstance(self.projection_index_id, str)
                     or not self.projection_index_id.strip())):
            raise ValueError("projection index identity must be a nonempty source name")
        if not isinstance(self.reverse_option_legs_for_long, bool):
            raise ValueError("option leg-reversal policy must be explicitly boolean")
        if not isinstance(self.schedule_calendar, ql.Calendar):
            raise ValueError("underlying requires an explicit schedule calendar")
        if not isfinite(self.fixed_rate):
            raise ValueError("fixed rate must be finite")
        for name in ("fixed_notionals", "floating_notionals"):
            values = tuple(float(x) for x in getattr(self, name))
            if not values or any(not isfinite(x) or x <= 0 for x in values):
                raise ValueError(f"{name} must contain positive finite coupon notionals")
            object.__setattr__(self, name, values)
        if (self.fixed_schedule is None) != (self.floating_schedule is None):
            raise ValueError("resolved fixed and floating schedules must be supplied together")
        if self.fixed_schedule is not None and (
                not isinstance(self.fixed_schedule, ql.Schedule)
                or not isinstance(self.floating_schedule, ql.Schedule)):
            raise ValueError("resolved schedules must be QuantLib schedules")
        for name in ("fixed_rates", "floating_gearings", "floating_spreads"):
            values = getattr(self, name)
            if values is not None:
                values = tuple(float(x) for x in values)
                if any(not isfinite(x) for x in values):
                    raise ValueError(f"{name} must contain finite values")
                object.__setattr__(self, name, values)
        for name in ("fixed_day_counter", "floating_day_counter"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, ql.DayCounter):
                raise ValueError(f"{name} must be an explicit QuantLib day counter")
        if self.payment_convention is not None and self.payment_convention not in {
                ql.Following, ql.ModifiedFollowing, ql.Preceding, ql.ModifiedPreceding,
                ql.Unadjusted, ql.HalfMonthModifiedFollowing, ql.Nearest}:
            raise ValueError("payment_convention must be a resolved QuantLib convention")
        for name in ("fixed_payment_lag", "floating_payment_lag"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative business days")
        for name in ("fixed_payment_calendar", "floating_payment_calendar"):
            calendar = getattr(self, name)
            if calendar is not None and not isinstance(calendar, ql.Calendar):
                raise ValueError(f"{name} must be a resolved QuantLib calendar")
        for name in ("fixed_payment_convention", "floating_payment_convention"):
            value = getattr(self, name)
            if value is not None and value not in {
                    ql.Following, ql.ModifiedFollowing, ql.Preceding, ql.ModifiedPreceding,
                    ql.Unadjusted, ql.HalfMonthModifiedFollowing, ql.Nearest}:
                raise ValueError(f"{name} must be a resolved QuantLib convention")

    @property
    def currency(self) -> str:
        """Currency is taken from the explicitly supplied named index."""
        return self.index.currency().code()


@dataclass(frozen=True, slots=True)
class ExerciseFee:
    """ORE fee node; positive amounts are charges and negative values rebates."""

    amount: float
    kind: str = "Absolute"
    currency: str = field(kw_only=True)
    start_date: date | None = None

    def __post_init__(self):
        if not isfinite(self.amount) or self.kind not in {"Absolute", "Percentage", "Relative"}:
            raise ValueError("exercise fee needs a finite amount and supported ORE fee type")
        currency = self.currency.strip().upper()
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("exercise fee requires an explicit three-letter currency")
        object.__setattr__(self, "currency", currency)
        if self.start_date is not None:
            _date(self.start_date)


@dataclass(frozen=True, slots=True)
class BermudanSwaptionSpec:
    underlying: BermudanUnderlying
    exercise_dates: tuple[date, ...]
    exercise_fees: tuple[ExerciseFee, ...] = ()
    long: bool = True
    exercise_fraction: float = 1.0
    notice_days: int = 0
    notice_calendar: ql.Calendar | None = None
    notice_convention: int = ql.Unadjusted
    settlement: str = "Physical"
    settlement_method: str = "PhysicalOTC"
    fee_settlement_days: int = 0
    fee_settlement_calendar: ql.Calendar | None = None
    fee_settlement_convention: int = ql.Unadjusted

    def __post_init__(self):
        dates = tuple(self.exercise_dates)
        if not dates or any(_date(d) is None for d in dates) or any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError("exercise dates must be nonempty and strictly increasing")
        if dates[-1] >= self.underlying.end:
            raise ValueError("exercise must precede underlying maturity")
        if any(fee.currency != self.underlying.currency for fee in self.exercise_fees):
            raise ValueError("exercise fee currency must match the explicit underlying index currency")
        if not isinstance(self.long, bool) or self.exercise_fraction != 1.0:
            raise ValueError("only full exercise is defined by ORE; partial exercise_fraction is unsupported")
        if (not isinstance(self.notice_days, int) or self.notice_days < 0
                or not isinstance(self.fee_settlement_days, int) or self.fee_settlement_days < 0):
            raise ValueError("notice and fee settlement day counts must be nonnegative integers")
        if ((self.notice_calendar is not None and not isinstance(self.notice_calendar, ql.Calendar))
                or (self.fee_settlement_calendar is not None
                    and not isinstance(self.fee_settlement_calendar, ql.Calendar))):
            raise ValueError("notice and fee settlement calendars must be resolved QuantLib calendars")
        if self.notice_days and self.notice_calendar is None:
            raise ValueError("nonzero notice period requires an explicitly resolved notice calendar")
        if self.fee_settlement_days and self.fee_settlement_calendar is None:
            raise ValueError("nonzero fee settlement period requires an explicitly resolved calendar")
        supported_conventions = {
            ql.Following, ql.ModifiedFollowing, ql.Preceding, ql.ModifiedPreceding,
            ql.Unadjusted, ql.HalfMonthModifiedFollowing, ql.Nearest,
        }
        if (self.notice_convention not in supported_conventions
                or self.fee_settlement_convention not in supported_conventions):
            raise ValueError("notice and fee settlement conventions must be resolved QuantLib values")
        if self.settlement != "Physical" or self.settlement_method != "PhysicalOTC":
            raise ValueError("only physical OTC settlement is supported")
        object.__setattr__(self, "exercise_dates", dates)


@dataclass(frozen=True, slots=True)
class BermudanPrice:
    option_pv: float
    signed_pv: float
    rebates: tuple[float, ...]
    next_eligible_notionals: tuple[float, ...]
    notice_dates: tuple[date, ...] = ()
    rebate_payment_dates: tuple[date, ...] = ()


def _schedules(underlying: BermudanUnderlying, *, allow_resolved: bool = False):
    if underlying.fixed_schedule is not None:
        if not allow_resolved:
            raise ValueError("resolved source schedules are not supported by the coterminal residual product")
        fixed, floating = underlying.fixed_schedule, underlying.floating_schedule
        if len(fixed) < 2 or len(floating) < 2:
            raise ValueError("resolved schedules must contain at least one coupon on each leg")
    else:
        calendar = underlying.schedule_calendar
        start, end = _date(underlying.start), _date(underlying.end)

        def schedule(tenor):
            return ql.Schedule(start, end, ql.Period(tenor), calendar,
                               ql.ModifiedFollowing, ql.ModifiedFollowing,
                               ql.DateGeneration.Forward, False)

        fixed, floating = schedule("1Y"), schedule("6M")
    if len(underlying.fixed_notionals) != len(fixed) - 1 or len(underlying.floating_notionals) != len(floating) - 1:
        raise ValueError("notional vectors must match actual fixed and floating coupon schedules")
    for name, values, count in (
            ("fixed_rates", underlying.fixed_rates, len(fixed) - 1),
            ("floating_gearings", underlying.floating_gearings, len(floating) - 1),
            ("floating_spreads", underlying.floating_spreads, len(floating) - 1)):
        if values is not None and len(values) != count:
            raise ValueError(f"{name} must match its resolved coupon schedule")
    return fixed, floating


def _scheduled_fees(spec: BermudanSwaptionSpec) -> tuple[ExerciseFee, ...]:
    """Expand ORE fee nodes over exercise dates, preserving source semantics."""
    fees = spec.exercise_fees
    if not fees:
        return tuple(ExerciseFee(0.0, currency=spec.underlying.currency)
                     for _ in spec.exercise_dates)
    if len(fees) == 1:
        # ORE's buildScheduledVector returns a single node unchanged, then
        # normaliseToSchedule repeats it; a lone startDate therefore has no effect.
        return fees * len(spec.exercise_dates)
    if all(fee.start_date is None for fee in fees):
        if len(fees) > len(spec.exercise_dates):
            raise ValueError("positional exercise fee count exceeds the exercise date count")
        return fees + (fees[-1],) * (len(spec.exercise_dates) - len(fees))
    if fees[0].start_date is not None or any(fee.start_date is None for fee in fees[1:]):
        raise ValueError("dated ORE exercise fees require an undated base node followed by dated nodes")
    starts = tuple(fee.start_date for fee in fees[1:])
    if any(left >= right for left, right in zip(starts, starts[1:])):
        raise ValueError("dated exercise fee start dates must be strictly increasing")
    resolved = []
    current = fees[0]
    cursor = 1
    for exercise in spec.exercise_dates:
        while cursor < len(fees) and fees[cursor].start_date <= exercise:
            current = fees[cursor]
            cursor += 1
        resolved.append(current)
    return tuple(resolved)


def _rebates(spec: BermudanSwaptionSpec, fixed, floating) -> tuple[tuple[float, ...], tuple[float, ...]]:
    # ORE optiondata.cpp stores (accrualStartDate, nominal) in a std::set and
    # takes the first item: earliest date, then lowest nominal on a tie.
    coupons = []
    for schedule, notionals in ((fixed, spec.underlying.fixed_notionals),
                                (floating, spec.underlying.floating_notionals)):
        coupons.extend((schedule[index], nominal) for index, nominal in enumerate(notionals))
    ordered = sorted(coupons)
    selected, rebates = [], []
    for day, fee in zip(spec.exercise_dates, _scheduled_fees(spec)):
        eligible = [(coupon_date, nominal) for coupon_date, nominal in ordered
                    if coupon_date >= _date(day)]
        nominal = eligible[0][1] if eligible else 0.0
        selected.append(nominal)
        # ORE converts Percentage fees against the selected nominal. Its
        # accepted Relative type follows the absolute path in optiondata.cpp.
        rebates.append(-fee.amount * nominal if fee.kind == "Percentage" else -fee.amount)
    return tuple(rebates), tuple(selected)


def _notice_dates(spec: BermudanSwaptionSpec) -> tuple[ql.Date, ...]:
    calendar = spec.notice_calendar or ql.NullCalendar()
    return tuple(calendar.advance(_date(day), -spec.notice_days, ql.Days, spec.notice_convention)
                 for day in spec.exercise_dates)


def _fee_payment_dates(spec: BermudanSwaptionSpec) -> tuple[ql.Date, ...]:
    calendar = spec.fee_settlement_calendar or ql.NullCalendar()
    return tuple(calendar.advance(_date(day), spec.fee_settlement_days, ql.Days,
                                 spec.fee_settlement_convention)
                 for day in spec.exercise_dates)


def _settlement_days_from_notices(spec: BermudanSwaptionSpec, notices: tuple[ql.Date, ...],
                                  payments: tuple[ql.Date, ...]) -> int:
    """Map exercise-date fee settlements to QL's single notice-date day lag."""
    calendar = spec.fee_settlement_calendar or ql.NullCalendar()
    lags = []
    for notice, payment in zip(notices, payments):
        max_lag = max(0, payment - notice)
        match = next((days for days in range(max_lag + 1)
                      if calendar.advance(notice, days, ql.Days,
                                          spec.fee_settlement_convention) == payment), None)
        if match is None:
            raise ValueError("ORE fee settlement date cannot be represented from its notice date")
        lags.append(match)
    if len(set(lags)) != 1:
        raise ValueError("fee settlement dates need different lags from exercise notice dates")
    return lags[0]


def price_bermudan_swaption(spec: BermudanSwaptionSpec, *, asof: date,
                            discount_curve: ql.YieldTermStructureHandle,
                            forwarding_curve: ql.YieldTermStructureHandle,
                            volatility: float, reversion: float,
                            integration_points: int = 64) -> BermudanPrice:
    """Price full physical exercise using QuantLib's Gaussian1d LGM engine."""
    today = _date(asof)
    notices = _notice_dates(spec)
    if today >= notices[0]:
        raise ValueError("exercise-day or post-first-exercise notice valuation requires exercise history/event policy")
    if (not isfinite(volatility) or volatility <= 0 or not isfinite(reversion)
            or reversion < 0 or integration_points < 16):
        raise ValueError("GSR requires strictly positive volatility and valid reversion/integration points")
    if (spec.underlying.fixed_payment_lag or spec.underlying.floating_payment_lag
            or spec.underlying.fixed_payment_calendar is not None
            or spec.underlying.floating_payment_calendar is not None):
        raise ValueError("QuantLib NonstandardSwaption pricing does not support ORE payment lags or explicit payment calendars")
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount and forwarding curves are required") from exc
    if discount_curve.referenceDate() != today or forwarding_curve.referenceDate() != today:
        raise ValueError("curve reference dates must equal valuation date")
    old = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = today
        # Gaussian1d prices the named-index forward. QuantLib's process-global
        # IborCoupon default can otherwise build an at-par coupon in the swap,
        # creating a deterministic residual even as GSR volatility tends to zero.
        ql.IborCoupon.createIndexedCoupons()
        fixed, floating = _schedules(spec.underlying, allow_resolved=True)
        u = spec.underlying
        option_payer = option_underlying_payer(
            u.payer, long=spec.long, reverse_legs_for_long=u.reverse_option_legs_for_long)
        for notice_date in notices:
            # ORE's NumericLgmMultiLegOptionEngine applies the Bermudan whole-
            # coupon cutoff at the notification time (its state time), while
            # ExerciseBuilder retains the contractual exercise date separately.
            if not any(fixed[i] >= notice_date for i in range(len(fixed) - 1)):
                raise ValueError("exercise has no remaining fixed coupon")
            if not any(floating[i] >= notice_date for i in range(len(floating) - 1)):
                raise ValueError("exercise has no remaining floating coupon")
        rebates, notionals = _rebates(spec, fixed, floating)
        payment_dates = _fee_payment_dates(spec) if spec.exercise_fees else ()
        rebate_settlement_days = (_settlement_days_from_notices(spec, notices, payment_dates)
                                  if spec.exercise_fees else 0)
        swap = build_nonstandard_swap(
            u, fixed, floating, forwarding_curve=forwarding_curve, payer=option_payer)
        exercise = ql.BermudanExercise(list(notices))
        if spec.exercise_fees:
            fee_calendar = (spec.fee_settlement_calendar if spec.fee_settlement_calendar is not None
                            else ql.NullCalendar())
            exercise = ql.RebatedExercise(exercise, list(rebates), rebate_settlement_days,
                                          fee_calendar, spec.fee_settlement_convention)
        option = ql.NonstandardSwaption(swap, exercise, ql.Settlement.Physical,
                                        ql.Settlement.PhysicalOTC)
        model = ql.Gsr(discount_curve, [], [ql.QuoteHandle(ql.SimpleQuote(volatility))],
                       [ql.QuoteHandle(ql.SimpleQuote(reversion))])
        option.setPricingEngine(ql.Gaussian1dNonstandardSwaptionEngine(
            model, integration_points, 7.0, True, False))
        pv = float(option.NPV())
        if not isfinite(pv):
            raise ValueError("GSR returned a nonfinite Bermudan option value")
        return BermudanPrice(pv, pv if spec.long else -pv, rebates, notionals,
                             tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in notices),
                             tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in payment_dates))
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old
