"""QuantLib SpreadCDS calibration from resolved convention and quote data."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite, log

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class SpreadQuote:
    tenor: ql.Period
    spread: float

    def __post_init__(self) -> None:
        if (not isinstance(self.tenor, ql.Period) or self.tenor.length() <= 0
                or not isfinite(float(self.spread)) or self.spread <= 0):
            raise ValueError("SpreadCDS quote needs a positive tenor and spread")


@dataclass(frozen=True, slots=True)
class SpreadCdsConvention:
    settlement_days: int
    calendar: ql.Calendar
    frequency: int
    payment_convention: int
    date_generation_rule: int
    coupon_day_counter: ql.DayCounter
    settles_accrual: bool
    pays_at_default_time: bool
    last_period_day_counter: ql.DayCounter | None = None

    def __post_init__(self) -> None:
        if (isinstance(self.settlement_days, bool) or not isinstance(self.settlement_days, int)
                or self.settlement_days < 0):
            raise ValueError("CDS settlement days must be a nonnegative integer")
        if not isinstance(self.settles_accrual, bool) or not isinstance(self.pays_at_default_time, bool):
            raise ValueError("CDS settlement flags must be boolean")
        if self.calendar is None or self.coupon_day_counter is None:
            raise ValueError("CDS calendar and coupon day counter must be resolved")


@dataclass(frozen=True, slots=True)
class SpreadCdsCalibrationSpec:
    asof: date
    quotes: tuple[SpreadQuote, ...]
    recovery: float
    curve_day_counter: ql.DayCounter
    discount_curve: ql.YieldTermStructureHandle
    convention: SpreadCdsConvention
    quote_tolerance: float = 1e-10
    extrapolate: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("CDS asof must be a calendar date")
        if not self.quotes or any(not isinstance(q, SpreadQuote) for q in self.quotes):
            raise ValueError("at least one typed SpreadCDS quote is required")
        if (not isfinite(float(self.recovery)) or not 0 <= self.recovery < 1
                or self.curve_day_counter is None):
            raise ValueError("invalid CDS recovery or curve day counter")
        if not isinstance(self.discount_curve, ql.YieldTermStructureHandle):
            raise ValueError("CDS discount curve must be a QuantLib handle")
        if not isfinite(self.quote_tolerance) or not 0 < self.quote_tolerance <= 1e-8:
            raise ValueError("CDS quote tolerance must be in (0, 1e-8]")
        if not isinstance(self.extrapolate, bool):
            raise ValueError("CDS extrapolation flag must be boolean")


@dataclass(frozen=True, slots=True)
class SpreadCdsCalibrationResult:
    curve: ql.DefaultProbabilityTermStructure
    pillar_dates: tuple[date, ...]
    pillar_survival: tuple[float, ...]
    effective_hazards: tuple[float, ...]
    quote_residuals: tuple[float, ...]
    instrument_residuals: tuple[float, ...]


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def calibrate_spread_cds(spec: SpreadCdsCalibrationSpec) -> SpreadCdsCalibrationResult:
    """Calibrate piecewise-flat hazard and independently reprice each quote."""
    if not isinstance(spec, SpreadCdsCalibrationSpec):
        raise TypeError("typed SpreadCDS calibration input is required")
    try:
        spec.discount_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("CDS discount curve must be nonempty") from exc
    if _pydate(spec.discount_curve.referenceDate()) != spec.asof:
        raise ValueError("CDS discount curve reference date must match asof")
    settings = ql.Settings.instance()
    current_date = settings.evaluationDate
    saved_evaluation_date = ql.Date(
        current_date.dayOfMonth(), current_date.month(), current_date.year())
    try:
        anchor = _qdate(spec.asof)
        settings.evaluationDate = anchor
        convention = spec.convention
        helpers = tuple(ql.SpreadCdsHelper(
            quote.spread, quote.tenor, convention.settlement_days,
            convention.calendar, convention.frequency,
            convention.payment_convention, convention.date_generation_rule,
            convention.coupon_day_counter, spec.recovery, spec.discount_curve,
            convention.settles_accrual, convention.pays_at_default_time,
            lastPeriodDayCounter=convention.last_period_day_counter,
            model=ql.CreditDefaultSwap.Midpoint,
        ) for quote in spec.quotes)
        ordered = sorted(zip(helpers, spec.quotes), key=lambda pair: pair[0].pillarDate().serialNumber())
        helpers = tuple(item[0] for item in ordered)
        quotes = tuple(item[1] for item in ordered)
        pillars_q = tuple(helper.pillarDate() for helper in helpers)
        if (len(set(pillars_q)) != len(pillars_q)
                or any(pillar <= anchor for pillar in pillars_q)):
            raise ValueError("CDS pillars must be unique and after asof")
        curve = ql.PiecewiseFlatHazardRate(anchor, list(helpers), spec.curve_day_counter)
        survival = tuple(float(curve.survivalProbability(pillar)) for pillar in pillars_q)
        residuals = tuple(float(helper.impliedQuote()) - quote.spread
                          for helper, quote in zip(helpers, quotes))
        if any(abs(value) > spec.quote_tolerance for value in residuals):
            raise ValueError("SpreadCDS helper repricing exceeds tolerance")
        probabilities = ql.DefaultProbabilityTermStructureHandle(curve)
        independent = []
        for helper, quote in zip(helpers, quotes):
            end = helper.latestDate()
            schedule = ql.Schedule(
                anchor, end, ql.Period(convention.frequency), convention.calendar,
                convention.payment_convention, ql.Unadjusted,
                convention.date_generation_rule, False,
            )
            args = (
                ql.Protection.Buyer, 1.0, quote.spread, schedule,
                convention.payment_convention, convention.coupon_day_counter,
                convention.settles_accrual, convention.pays_at_default_time, anchor,
                ql.FaceValueClaim(),
            )
            if convention.last_period_day_counter is None:
                trade = ql.CreditDefaultSwap(*args)
            else:
                trade = ql.CreditDefaultSwap(*args, convention.last_period_day_counter)
            trade.setPricingEngine(ql.MidPointCdsEngine(
                probabilities, spec.recovery, spec.discount_curve))
            leg_balance = (trade.couponLegNPV() + trade.defaultLegNPV()
                           + trade.accrualRebateNPV())
            spread_error = float(trade.fairSpread()) - quote.spread
            if (not isfinite(leg_balance) or abs(leg_balance) > spec.quote_tolerance
                    or not isfinite(spread_error) or abs(spread_error) > spec.quote_tolerance
                    or abs(float(trade.NPV())) > spec.quote_tolerance):
                raise ValueError("independent SpreadCDS instrument repricing exceeds tolerance")
            independent.append(spread_error)
        if any(not 0 < value <= 1 for value in survival) or any(
                left < right for left, right in zip(survival, survival[1:])):
            raise ValueError("CDS survival probabilities must be positive and nonincreasing")
        if spec.extrapolate:
            curve.enableExtrapolation()
        hazards_list = []
        previous_date, previous_survival = anchor, 1.0
        for pillar, probability in zip(pillars_q, survival):
            years = spec.curve_day_counter.yearFraction(previous_date, pillar)
            hazards_list.append(-log(probability / previous_survival) / years)
            previous_date, previous_survival = pillar, probability
        hazards = tuple(hazards_list)
        if any(not isfinite(value) or value < 0 for value in hazards):
            raise ArithmeticError("invalid effective CDS hazard rate")
        # PiecewiseFlatHazardRate is lazy and may rebuild against a changed
        # QuantLib evaluation date after this boundary restores global state.
        # Freeze the interval hazards into an explicit-date BackwardFlat QL
        # curve, the same piecewise-flat-hazard representation.
        curve_dates = [anchor, *pillars_q]
        curve_hazards = [hazards[0], *hazards]
        stable_curve = ql.HazardRateCurve(
            curve_dates, curve_hazards, spec.curve_day_counter,
            ql.NullCalendar(), ql.BackwardFlat())
        if spec.extrapolate:
            stable_curve.enableExtrapolation()
        return SpreadCdsCalibrationResult(
            stable_curve, tuple(_pydate(day) for day in pillars_q), survival, hazards,
            residuals, tuple(independent))
    finally:
        settings.evaluationDate = saved_evaluation_date


def flat_hazard_curve(asof: date, hazard_rate: float,
                      day_counter: ql.DayCounter, *, extrapolate: bool = True
                      ) -> ql.DefaultProbabilityTermStructure:
    """Build an explicitly dated constant hazard curve."""
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("hazard curve asof must be a calendar date")
    if not isfinite(float(hazard_rate)) or hazard_rate < 0 or day_counter is None:
        raise ValueError("hazard rate and day counter must be finite and nonnegative")
    if not isinstance(extrapolate, bool):
        raise ValueError("hazard curve extrapolation flag must be boolean")
    curve = ql.FlatHazardRate(
        _qdate(asof), ql.QuoteHandle(ql.SimpleQuote(float(hazard_rate))), day_counter)
    if extrapolate:
        curve.enableExtrapolation()
    return curve


__all__ = ["SpreadQuote", "SpreadCdsConvention", "SpreadCdsCalibrationSpec",
           "SpreadCdsCalibrationResult", "calibrate_spread_cds", "flat_hazard_curve"]
