"""Full-exercise Bermudan swaption using an explicit QuantLib Ibor index.

NonstandardSwaption is used because QuantLib 1.44's standard Gaussian1d
swaption engine does not apply RebatedExercise amounts to vanilla Swaption.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite

import QuantLib as ql


def _date(value: date) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("calendar dates are required")
    return ql.Date(value.day, value.month, value.year)


@dataclass(frozen=True, slots=True)
class BermudanUnderlying:
    """Fixed/Ibor swap with explicit index and schedule calendar."""

    start: date
    end: date
    payer: bool
    fixed_rate: float
    fixed_notionals: tuple[float, ...]
    floating_notionals: tuple[float, ...]
    index: ql.IborIndex
    schedule_calendar: ql.Calendar

    def __post_init__(self):
        _date(self.start)
        _date(self.end)
        if self.start >= self.end or not isinstance(self.payer, bool):
            raise ValueError("underlying start/end and payer are invalid")
        if not isinstance(self.index, ql.IborIndex):
            raise ValueError("underlying requires an explicit QuantLib IborIndex")
        if not isinstance(self.schedule_calendar, ql.Calendar):
            raise ValueError("underlying requires an explicit schedule calendar")
        if not isfinite(self.fixed_rate):
            raise ValueError("fixed rate must be finite")
        for name in ("fixed_notionals", "floating_notionals"):
            values = tuple(float(x) for x in getattr(self, name))
            if not values or any(not isfinite(x) or x <= 0 for x in values):
                raise ValueError(f"{name} must contain positive finite coupon notionals")
            object.__setattr__(self, name, values)

    @property
    def currency(self) -> str:
        """Currency is taken from the explicitly supplied named index."""
        return self.index.currency().code()


@dataclass(frozen=True, slots=True)
class ExerciseFee:
    """Positive amount paid on exercise in the underlying currency or a fraction."""

    amount: float
    kind: str = "Absolute"
    currency: str = field(kw_only=True)

    def __post_init__(self):
        if not isfinite(self.amount) or self.amount < 0 or self.kind not in {"Absolute", "Percentage"}:
            raise ValueError("exercise fee needs nonnegative amount and Absolute or Percentage kind")
        currency = self.currency.strip().upper()
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("exercise fee requires an explicit three-letter currency")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True, slots=True)
class BermudanSwaptionSpec:
    underlying: BermudanUnderlying
    exercise_dates: tuple[date, ...]
    exercise_fees: tuple[ExerciseFee, ...] = ()
    long: bool = True
    exercise_fraction: float = 1.0
    notice_days: int = 0
    settlement: str = "Physical"
    settlement_method: str = "PhysicalOTC"
    fee_settlement_days: int = 0

    def __post_init__(self):
        dates = tuple(self.exercise_dates)
        if not dates or any(_date(d) is None for d in dates) or any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError("exercise dates must be nonempty and strictly increasing")
        if dates[-1] >= self.underlying.end:
            raise ValueError("exercise must precede underlying maturity")
        if self.exercise_fees and len(self.exercise_fees) != len(dates):
            raise ValueError("one exercise fee is required per exercise date")
        if any(fee.currency != self.underlying.currency for fee in self.exercise_fees):
            raise ValueError("exercise fee currency must match the explicit underlying index currency")
        if not isinstance(self.long, bool) or self.exercise_fraction != 1.0:
            raise ValueError("only full exercise with explicit long/short is supported")
        if self.notice_days != 0 or self.fee_settlement_days != 0:
            raise ValueError("notice and deferred fee settlement are unsupported")
        if self.settlement != "Physical" or self.settlement_method != "PhysicalOTC":
            raise ValueError("only physical OTC settlement is supported")
        object.__setattr__(self, "exercise_dates", dates)


@dataclass(frozen=True, slots=True)
class BermudanPrice:
    option_pv: float
    signed_pv: float
    rebates: tuple[float, ...]
    next_eligible_notionals: tuple[float, ...]


def _schedules(underlying: BermudanUnderlying):
    calendar = underlying.schedule_calendar
    start, end = _date(underlying.start), _date(underlying.end)
    def schedule(tenor):
        return ql.Schedule(start, end, ql.Period(tenor), calendar,
                           ql.ModifiedFollowing, ql.ModifiedFollowing,
                           ql.DateGeneration.Forward, False)
    fixed, floating = schedule("1Y"), schedule("6M")
    if len(underlying.fixed_notionals) != len(fixed) - 1 or len(underlying.floating_notionals) != len(floating) - 1:
        raise ValueError("notional vectors must match actual fixed and floating coupon schedules")
    return fixed, floating


def _rebates(spec: BermudanSwaptionSpec, fixed, floating) -> tuple[tuple[float, ...], tuple[float, ...]]:
    # ORE optiondata.cpp selects the next coupon whose accrual start is at or
    # after exercise, across both legs. Differing leg notionals on that date
    # are ambiguous for a single percentage fee and are rejected.
    coupons: dict[ql.Date, set[float]] = {}
    for schedule, notionals in ((fixed, spec.underlying.fixed_notionals),
                                (floating, spec.underlying.floating_notionals)):
        for index, nominal in enumerate(notionals):
            coupons.setdefault(schedule[index], set()).add(nominal)
    ordered = sorted(coupons.items())
    selected = []
    rebates = []
    for day, fee in zip(
            spec.exercise_dates,
            spec.exercise_fees or (ExerciseFee(0, currency=spec.underlying.currency),)
            * len(spec.exercise_dates)):
        eligible = [(d, ns) for d, ns in ordered if d >= _date(day)]
        if not eligible:
            raise ValueError("exercise has no next eligible coupon nominal")
        values = eligible[0][1]
        if fee.kind == "Percentage" and len(values) != 1:
            raise ValueError("percentage fee has ambiguous next eligible nominal")
        nominal = next(iter(values)) if len(values) == 1 else 0.0
        selected.append(nominal)
        rebates.append(-fee.amount * nominal if fee.kind == "Percentage" else -fee.amount)
    return tuple(rebates), tuple(selected)


def price_bermudan_swaption(spec: BermudanSwaptionSpec, *, asof: date,
                            discount_curve: ql.YieldTermStructureHandle,
                            forwarding_curve: ql.YieldTermStructureHandle,
                            volatility: float, reversion: float,
                            integration_points: int = 64) -> BermudanPrice:
    """Price full physical exercise; reject exercise history and exact-day ambiguity."""
    today = _date(asof)
    if asof >= spec.exercise_dates[0]:
        raise ValueError("exercise-day or post-first-exercise valuation requires exercise history/event policy")
    if (not isfinite(volatility) or volatility <= 0 or not isfinite(reversion)
            or reversion < 0 or integration_points < 16):
        raise ValueError("GSR requires strictly positive volatility and valid reversion/integration points")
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
        fixed, floating = _schedules(spec.underlying)
        u = spec.underlying
        index = u.index.clone(forwarding_curve)
        first_fixing = index.fixingDate(floating[0])
        # The Gaussian1d nonstandard engine drops an already-begun coupon at
        # a mid-accrual exercise. This bounded product therefore permits only
        # exercise before the first floating fixing and before either leg has
        # accrued. Later dates need an explicit accrued-coupon/reset policy.
        if any(_date(d) >= first_fixing or _date(d) >= fixed[0] or _date(d) >= floating[0]
               for d in spec.exercise_dates):
            raise ValueError("exercise enters accrued or prior-fixing state; only pre-first-fixing exercise is supported")
        rebates, notionals = _rebates(spec, fixed, floating)
        swap = ql.NonstandardSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                                  list(u.fixed_notionals), list(u.floating_notionals), fixed,
                                  [u.fixed_rate] * len(u.fixed_notionals),
                                  ql.Thirty360(ql.Thirty360.BondBasis), floating, index,
                                  [1.0] * len(u.floating_notionals),
                                  [0.0] * len(u.floating_notionals), ql.Actual360(),
                                  False, False, ql.ModifiedFollowing)
        exercise = ql.BermudanExercise([_date(d) for d in spec.exercise_dates])
        if spec.exercise_fees:
            exercise = ql.RebatedExercise(exercise, list(rebates))
        option = ql.NonstandardSwaption(swap, exercise, ql.Settlement.Physical,
                                        ql.Settlement.PhysicalOTC)
        model = ql.Gsr(discount_curve, [], [ql.QuoteHandle(ql.SimpleQuote(volatility))],
                       [ql.QuoteHandle(ql.SimpleQuote(reversion))])
        option.setPricingEngine(ql.Gaussian1dNonstandardSwaptionEngine(
            model, integration_points, 7.0, True, False))
        pv = float(option.NPV())
        if not isfinite(pv):
            raise ValueError("GSR returned a nonfinite Bermudan option value")
        return BermudanPrice(pv, pv if spec.long else -pv, rebates, notionals)
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old
