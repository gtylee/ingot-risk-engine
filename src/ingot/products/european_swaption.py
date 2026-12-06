"""European fixed-versus-Ibor swaptions priced by QuantLib 1.44 engines.

This is a typed, bounded prerequisite for future ORE swaption adaptation.
It does not parse ORE XML, calibrate volatility or price Bermudan exercise.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_index


def _date(value: date, name: str) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a calendar date")
    return ql.Date(value.day, value.month, value.year)


@dataclass(frozen=True, slots=True)
class UnderlyingSwap:
    """Constant-notional fixed/Ibor swap with resolved market conventions."""

    start_date: date
    end_date: date
    notional: float
    fixed_rate: float
    payer: bool
    currency: str
    index_name: str
    fixed_tenor: str
    float_tenor: str
    fixed_calendar: ql.Calendar
    float_calendar: ql.Calendar
    index_calendar: ql.Calendar
    fixed_convention: int
    float_convention: int
    payment_convention: int
    fixed_day_count: ql.DayCounter
    float_day_count: ql.DayCounter
    fixing_days: int
    schedule_rule: int = ql.DateGeneration.Forward
    end_of_month: bool = False
    index_override: IndexOverrideSpec | None = None

    def __post_init__(self):
        _date(self.start_date, "swap start")
        _date(self.end_date, "swap end")
        if self.start_date >= self.end_date:
            raise ValueError("swap start must precede end")
        if (isinstance(self.notional, bool) or not isfinite(self.notional)
                or self.notional <= 0 or not isfinite(self.fixed_rate)):
            raise ValueError("notional must be positive and fixed rate finite")
        if (not isinstance(self.payer, bool) or isinstance(self.fixing_days, bool)
                or not isinstance(self.fixing_days, int) or self.fixing_days < 0):
            raise ValueError("payer must be bool and fixing days nonnegative")
        if (not self.currency or not self.index_name or not self.fixed_tenor
                or not self.float_tenor):
            raise ValueError("currency, index and both schedule tenors must be explicit")
        if (self.index_override is not None
                and self.index_override.identifier != self.index_name.upper()):
            raise ValueError("underlying swap index override differs from its index name")
        if any(not isinstance(calendar, ql.Calendar) for calendar in
               (self.fixed_calendar, self.float_calendar, self.index_calendar)):
            raise ValueError("schedule and index calendars must be resolved QuantLib calendars")
        if any(not isinstance(day_count, ql.DayCounter) for day_count in
               (self.fixed_day_count, self.float_day_count)):
            raise ValueError("fixed and floating day counts must be resolved QuantLib values")
        try:
            ql.Period(self.fixed_tenor)
            ql.Period(self.float_tenor)
        except Exception as exc:
            raise ValueError("unsupported swap tenor") from exc
        if (isinstance(self.schedule_rule, bool)
                or self.schedule_rule not in {ql.DateGeneration.Forward, ql.DateGeneration.Backward}
                or not isinstance(self.end_of_month, bool)):
            raise ValueError("unsupported schedule generation rule")


@dataclass(frozen=True, slots=True)
class Premium:
    """Positive premium paid by a long option in underlying currency."""

    amount: float
    pay_date: date

    def __post_init__(self):
        _date(self.pay_date, "premium payment")
        if not isfinite(self.amount) or self.amount < 0:
            raise ValueError("premium amount must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class EuropeanSwaptionSpec:
    underlying: UnderlyingSwap
    expiry: date
    settlement: str
    settlement_method: str
    settlement_date: date
    volatility_type: str
    volatility: float
    displacement: float = 0.0
    long: bool = True
    cash_annuity_model: str = "DiscountCurve"
    premium: Premium | None = None

    def __post_init__(self):
        _date(self.expiry, "expiry")
        _date(self.settlement_date, "settlement")
        if not isinstance(self.long, bool):
            raise ValueError("long must be bool")
        if self.expiry > self.underlying.start_date:
            raise ValueError("expiry must not follow underlying start")
        if self.settlement == "Physical":
            if self.settlement_method != "PhysicalOTC" or self.settlement_date != self.underlying.start_date:
                raise ValueError("physical settlement requires PhysicalOTC at underlying start")
        elif self.settlement == "Cash":
            if self.settlement_method not in {"ParYieldCurve", "CollateralizedCashPrice"} or self.settlement_date != self.expiry:
                raise ValueError("cash settlement supports ParYieldCurve or CollateralizedCashPrice at expiry")
        else:
            raise ValueError("unsupported settlement type")
        if self.cash_annuity_model not in {"DiscountCurve", "SwapRate"}:
            raise ValueError("unsupported CashAnnuityModel")
        if self.volatility_type not in {"normal", "shifted_lognormal"}:
            raise ValueError("volatility type must be normal or shifted_lognormal")
        if not isfinite(self.volatility) or self.volatility < 0 or not isfinite(self.displacement):
            raise ValueError("volatility must be nonnegative and displacement finite")
        if self.volatility_type == "normal" and self.displacement != 0:
            raise ValueError("normal volatility has no displacement")
        if self.volatility_type == "shifted_lognormal" and self.underlying.fixed_rate + self.displacement <= 0:
            raise ValueError("shifted-lognormal strike must be positive")


@dataclass(frozen=True, slots=True)
class SwaptionPrice:
    option_pv: float
    premium_pv: float
    total_pv: float
    fair_rate: float | None
    fixed_annuity: float | None


def price_european_swaption(spec: EuropeanSwaptionSpec, *, asof: date,
                            discount_curve: ql.YieldTermStructureHandle,
                            forwarding_curve: ql.YieldTermStructureHandle) -> SwaptionPrice:
    """Return signed underlying-currency PV before exercise.

    Exercise-day valuation needs an explicit event-time/exercise policy that
    this prerequisite does not carry. Post-expiry physical exercise can leave
    swap obligations, so neither case is assigned a guessed zero trade PV.
    """
    q_asof = _date(asof, "valuation")
    if asof == spec.expiry:
        raise ValueError("expiry-day valuation requires an explicit exercise event policy")
    if asof > spec.expiry and spec.settlement == "Physical":
        raise ValueError("post-expiry physical swaption requires exercise history and underlying obligations")
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount and forwarding curves are required") from exc
    if discount_curve.referenceDate() != q_asof or forwarding_curve.referenceDate() != q_asof:
        raise ValueError("curve reference dates must equal valuation date")
    original = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = q_asof
    try:
        position = 1.0 if spec.long else -1.0
        premium_pv = 0.0
        if spec.premium is not None and _date(spec.premium.pay_date, "premium payment") >= q_asof:
            premium_pv = -position * spec.premium.amount * discount_curve.discount(_date(spec.premium.pay_date, "premium payment"))
        if _date(spec.expiry, "expiry") < q_asof:
            # Cash settlement occurred at expiry by this contract's narrow
            # convention; a later unconditional premium remains separate.
            return SwaptionPrice(0.0, premium_pv, premium_pv, None, None)
        u = spec.underlying
        start, end, expiry = _date(u.start_date, "swap start"), _date(u.end_date, "swap end"), _date(spec.expiry, "expiry")
        index = make_index(u.index_name, forwarding_curve=forwarding_curve,
                           override=u.index_override)
        if (index.currency().code().upper() != u.currency.upper()
                or index.tenor() != ql.Period(u.float_tenor)
                or index.fixingCalendar().name() != u.index_calendar.name()
                or index.fixingDays() != u.fixing_days):
            raise ValueError("underlying currency, index, tenor, calendar or fixing lag do not agree")
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (
                u.fixed_convention, u.float_convention, u.payment_convention)):
            raise ValueError("schedule and payment conventions must be resolved QuantLib values")
        fixed_schedule = ql.Schedule(start, end, ql.Period(u.fixed_tenor), u.fixed_calendar,
                                     u.fixed_convention, u.fixed_convention,
                                     u.schedule_rule, u.end_of_month)
        float_schedule = ql.Schedule(start, end, ql.Period(u.float_tenor), u.float_calendar,
                                     u.float_convention, u.float_convention,
                                     u.schedule_rule, u.end_of_month)
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                              u.notional, fixed_schedule, u.fixed_rate,
                              u.fixed_day_count, float_schedule,
                              index, 0.0, u.float_day_count, u.payment_convention)
        swap.setPricingEngine(ql.DiscountingSwapEngine(discount_curve))
        try:
            fair_rate = float(swap.fairRate())
            fixed_annuity = abs(float(swap.fixedLegBPS())) / 1e-4
        except RuntimeError as exc:
            raise ValueError("underlying swap requires unavailable historical fixing or unsupported schedule") from exc
        if spec.volatility_type == "shifted_lognormal" and fair_rate + spec.displacement <= 0:
            raise ValueError("shifted-lognormal forward must be positive")
        settlement_type = ql.Settlement.Physical if spec.settlement == "Physical" else ql.Settlement.Cash
        methods = {"PhysicalOTC": ql.Settlement.PhysicalOTC,
                   "ParYieldCurve": ql.Settlement.ParYieldCurve,
                   "CollateralizedCashPrice": ql.Settlement.CollateralizedCashPrice}
        option = ql.Swaption(swap, ql.EuropeanExercise(expiry), settlement_type,
                             methods[spec.settlement_method])
        annuity_model = (ql.BlackSwaptionEngine.DiscountCurve if spec.cash_annuity_model == "DiscountCurve"
                         else ql.BlackSwaptionEngine.SwapRate)
        quote = ql.QuoteHandle(ql.SimpleQuote(spec.volatility))
        if spec.volatility_type == "normal":
            engine = ql.BachelierSwaptionEngine(discount_curve, quote, ql.Actual365Fixed(), annuity_model)
        else:
            engine = ql.BlackSwaptionEngine(discount_curve, quote, ql.Actual365Fixed(),
                                            spec.displacement, annuity_model)
        option.setPricingEngine(engine)
        option_pv = float(option.NPV())
        return SwaptionPrice(position * option_pv, premium_pv,
                             position * option_pv + premium_pv, fair_rate, fixed_annuity)
    finally:
        ql.Settings.instance().evaluationDate = original
