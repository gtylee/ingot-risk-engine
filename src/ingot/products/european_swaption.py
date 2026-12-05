"""European fixed-versus-Ibor swaptions priced by QuantLib 1.44 engines.

This is a typed, bounded prerequisite for future ORE swaption adaptation.
It does not parse ORE XML, calibrate volatility or price Bermudan exercise.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

import QuantLib as ql


def _date(value: date, name: str) -> ql.Date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a calendar date")
    return ql.Date(value.day, value.month, value.year)


@dataclass(frozen=True, slots=True)
class UnderlyingSwap:
    """Constant-notional EUR fixed/6M Ibor swap with explicit schedules."""

    start_date: date
    end_date: date
    notional: float
    fixed_rate: float
    payer: bool
    fixed_tenor: str = "1Y"
    float_tenor: str = "6M"
    calendar: str = "TARGET"
    convention: str = "ModifiedFollowing"
    fixed_day_count: str = "30/360"
    float_day_count: str = "ACT/360"
    fixing_days: int = 2

    def __post_init__(self):
        _date(self.start_date, "swap start")
        _date(self.end_date, "swap end")
        if self.start_date >= self.end_date:
            raise ValueError("swap start must precede end")
        if not isfinite(self.notional) or self.notional <= 0 or not isfinite(self.fixed_rate):
            raise ValueError("notional must be positive and fixed rate finite")
        if not isinstance(self.payer, bool) or self.fixing_days < 0:
            raise ValueError("payer must be bool and fixing days nonnegative")
        if (self.fixed_tenor, self.float_tenor, self.calendar, self.convention,
                self.fixed_day_count, self.float_day_count) != (
                "1Y", "6M", "TARGET", "ModifiedFollowing", "30/360", "ACT/360"):
            raise ValueError("only TARGET annual fixed/6M Ibor schedules and declared day counts are supported")


@dataclass(frozen=True, slots=True)
class Premium:
    """Positive premium paid by a long option in underlying EUR currency."""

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
    """Return signed EUR PV before exercise, restoring QuantLib evaluation date.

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
        calendar = ql.TARGET()
        convention = ql.ModifiedFollowing
        fixed_schedule = ql.Schedule(start, end, ql.Period(1, ql.Years), calendar,
                                     convention, convention, ql.DateGeneration.Forward, False)
        float_schedule = ql.Schedule(start, end, ql.Period(6, ql.Months), calendar,
                                     convention, convention, ql.DateGeneration.Forward, False)
        index = ql.IborIndex("EUR-EURIBOR", ql.Period(6, ql.Months), u.fixing_days,
                             ql.EURCurrency(), calendar, convention, False,
                             ql.Actual360(), forwarding_curve)
        swap = ql.VanillaSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                              u.notional, fixed_schedule, u.fixed_rate,
                              ql.Thirty360(ql.Thirty360.BondBasis), float_schedule,
                              index, 0.0, ql.Actual360(), convention)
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
