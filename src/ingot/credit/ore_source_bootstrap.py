"""Pinned ORE SpreadCDS helper date construction and calibration semantics."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from math import exp, isfinite, log
from typing import TYPE_CHECKING, Sequence

import QuantLib as ql

if TYPE_CHECKING:
    from ingot.credit.bootstrap import CreditSpreadQuote, SpreadCdsBootstrapSpec


# ORE's SpreadCdsHelper creates a 1% running-spread CDS and uses the QL
# CreditDefaultSwap default of three cash-settlement days.
_ORE_HELPER_RUNNING_SPREAD = 0.01
_ORE_CDS_CASH_SETTLEMENT_DAYS = 3
_ORE_DEFAULT_BOOTSTRAP_ACCURACY = 1e-12
_ORE_MAX_HAZARD_RATE = 3.0
_ORE_INITIAL_AVERAGE_HAZARD_RATE = 0.01
_ORE_BOOTSTRAP_MAX_EVALUATIONS = 200


@dataclass(frozen=True, slots=True)
class _OreSpreadCdsHelper:
    quote: CreditSpreadQuote
    schedule: ql.Schedule
    protection_start: ql.Date
    pillar: ql.Date


@dataclass(frozen=True, slots=True)
class OreSpreadCdsBootstrapResult:
    curve: ql.HazardRateCurve
    pillar_dates: tuple[date, ...]
    pillar_survival: tuple[float, ...]
    quote_residuals: tuple[float, ...]
    instrument_residuals: tuple[float, ...]


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _helpers(spec: SpreadCdsBootstrapSpec) -> tuple[_OreSpreadCdsHelper, ...]:
    """Recreate ORE CdsHelper date construction from resolved conventions."""
    anchor = _qdate(spec.asof)
    convention = spec.convention
    rule = convention.date_generation_rule
    cds_rules = {ql.DateGeneration.CDS, ql.DateGeneration.CDS2015,
                 ql.DateGeneration.OldCDS}
    helpers = []
    for quote in spec.quotes:
        protection_start = anchor + convention.settlement_days
        start = protection_start
        if rule not in {ql.DateGeneration.CDS, ql.DateGeneration.CDS2015}:
            start = convention.calendar.adjust(start, convention.payment_convention)
        tenor = ql.Period(quote.tenor_years, ql.Years)
        end = (ql.cdsMaturity(anchor, tenor, rule) if rule in cds_rules
               else protection_start + tenor)
        schedule = ql.Schedule(
            start, end, ql.Period(convention.frequency), convention.calendar,
            convention.payment_convention, ql.Unadjusted, rule, False,
        )

        # Pinned ORE uses upper_bound(asof + 1) then Schedule.after(previous).
        # When the cutoff falls inside a coupon, the preceding schedule date
        # remains the first accrual date.
        cutoff = anchor + 1
        dates = list(schedule)
        next_date = bisect_right(dates, cutoff)
        if 0 < next_date < len(dates):
            schedule = schedule.after(dates[next_date - 1])
        if len(schedule) == 0 or schedule[-1] <= anchor:
            raise ValueError("ORE CDS helper schedule has no future period")
        pillar = convention.calendar.adjust(schedule[-1], convention.payment_convention)
        helpers.append(_OreSpreadCdsHelper(quote, schedule, protection_start, pillar))
    helpers.sort(key=lambda helper: helper.pillar.serialNumber())
    pillars = tuple(helper.pillar for helper in helpers)
    if len(set(pillars)) != len(pillars) or any(day <= anchor for day in pillars):
        raise ValueError("CDS helper pillars must be distinct and after asof")
    return tuple(helpers)


def _instrument(
    helper: _OreSpreadCdsHelper,
    spec: SpreadCdsBootstrapSpec,
    discount: ql.YieldTermStructureHandle,
    probability: ql.DefaultProbabilityTermStructureHandle,
    running_spread: float,
) -> ql.CreditDefaultSwap:
    convention = spec.convention
    last_period_day_counter = convention.coupon_day_counter
    if convention.coupon_day_counter == ql.Actual360():
        last_period_day_counter = ql.Actual360(True)
    trade = ql.CreditDefaultSwap(
        ql.Protection.Buyer, 100.0, running_spread, helper.schedule,
        convention.payment_convention, convention.coupon_day_counter,
        convention.settles_accrual, convention.pays_at_default_time,
        helper.protection_start, ql.FaceValueClaim(), last_period_day_counter,
        True, _qdate(spec.asof), _ORE_CDS_CASH_SETTLEMENT_DAYS,
    )
    trade.setPricingEngine(ql.MidPointCdsEngine(probability, spec.recovery, discount))
    return trade


def _hazard_curve(
    asof: ql.Date,
    pillars: Sequence[ql.Date],
    interval_hazards: Sequence[float],
    curve_day_counter: ql.DayCounter,
) -> ql.HazardRateCurve:
    dates = [asof, *pillars]
    # BackwardFlat associates each interval's hazard with its right-hand node.
    rates = [interval_hazards[0], *interval_hazards]
    return ql.HazardRateCurve(
        dates, rates, curve_day_counter, ql.NullCalendar(), ql.BackwardFlat())


def _loglinear_survival_curve(
    asof: ql.Date,
    pillars: Sequence[ql.Date],
    probabilities: Sequence[float],
    curve_day_counter: ql.DayCounter,
) -> ql.HazardRateCurve:
    """Represent ORE's LogLinear survival curve with equivalent interval hazards.

    QuantExt builds ``InterpolatedSurvivalProbabilityCurve<LogLinear>``. The
    QuantLib 1.44 Python binding exposes only a linear survival interpolator,
    so use a backward-flat hazard curve whose interval hazards are derived
    from the survival nodes. It has the same log-linear survival values.
    """
    dates = [asof, *pillars]
    values = [1.0, *probabilities]
    hazards = []
    for left, right, left_value, right_value in zip(
            dates, dates[1:], values, values[1:]):
        if not 0.0 < right_value <= left_value <= 1.0:
            raise ValueError("ORE CDS survival nodes must be positive and nonincreasing")
        width = curve_day_counter.yearFraction(left, right)
        if width <= 0.0:
            raise ValueError("ORE CDS survival pillars must increase")
        hazards.append(-log(right_value / left_value) / width)
    return _hazard_curve(asof, pillars, hazards, curve_day_counter)


def bootstrap_ore_spread_cds(
    spec: SpreadCdsBootstrapSpec,
    discount: ql.YieldTermStructureHandle,
    curve_day_counter: ql.DayCounter,
    quote_tolerance: float,
    validate_instruments: bool,
) -> OreSpreadCdsBootstrapResult:
    """Bootstrap source helpers using ORE's survival-probability node variables."""
    anchor = _qdate(spec.asof)
    helpers = _helpers(spec)
    pillars: list[ql.Date] = []
    probabilities: list[float] = []
    for helper in helpers:
        prior_pillars = tuple(pillars)
        prior_probabilities = tuple(probabilities)
        prior_date = prior_pillars[-1] if prior_pillars else anchor
        prior_probability = prior_probabilities[-1] if prior_probabilities else 1.0
        width = curve_day_counter.yearFraction(prior_date, helper.pillar)
        if width <= 0.0:
            raise ValueError("ORE CDS helper pillars must increase")
        lower = prior_probability * exp(-_ORE_MAX_HAZARD_RATE * width)
        upper = prior_probability
        if prior_probabilities:
            prior_left_date = prior_pillars[-2] if len(prior_pillars) > 1 else anchor
            prior_left_probability = prior_probabilities[-2] if len(prior_probabilities) > 1 else 1.0
            prior_width = curve_day_counter.yearFraction(prior_left_date, prior_date)
            prior_hazard = -log(prior_probability / prior_left_probability) / prior_width
            guess = prior_probability * exp(-prior_hazard * width)
        else:
            # QuantExt::SurvivalProbability::guess() in the pinned ORE source.
            guess = 1.0 / (1.0 + _ORE_INITIAL_AVERAGE_HAZARD_RATE * 0.25)

        def objective(candidate_probability: float) -> float:
            candidate_curve = _loglinear_survival_curve(
                anchor, (*prior_pillars, helper.pillar),
                (*prior_probabilities, candidate_probability), curve_day_counter,
            )
            candidate_curve.enableExtrapolation()
            probability = ql.DefaultProbabilityTermStructureHandle(candidate_curve)
            trade = _instrument(
                helper, spec, discount, probability, _ORE_HELPER_RUNNING_SPREAD)
            return float(trade.fairSpread()) - helper.quote.spread

        lower_value = objective(lower)
        upper_value = objective(upper)
        if lower_value * upper_value > 0.0:
            raise ValueError("could not bracket configured CDS survival pillar")
        guess = min(max(guess, lower), upper)
        solver = ql.Brent()
        solver.setMaxEvaluations(_ORE_BOOTSTRAP_MAX_EVALUATIONS)
        root = solver.solve(
            objective, _ORE_DEFAULT_BOOTSTRAP_ACCURACY, guess, lower, upper,
        )
        if not isfinite(float(root)) or not 0.0 < root <= prior_probability:
            raise ValueError("configured CDS pillar produced invalid survival")
        pillars.append(helper.pillar)
        probabilities.append(float(root))

    curve = _loglinear_survival_curve(anchor, pillars, probabilities, curve_day_counter)
    probability = ql.DefaultProbabilityTermStructureHandle(curve)
    residuals = []
    independent = []
    survival = []
    for helper in helpers:
        quote_error = float(_instrument(
            helper, spec, discount, probability, _ORE_HELPER_RUNNING_SPREAD).fairSpread())
        residuals.append(quote_error - helper.quote.spread)
        survival.append(float(curve.survivalProbability(helper.pillar)))
        if validate_instruments:
            trade = _instrument(helper, spec, discount, probability, helper.quote.spread)
            balance = trade.couponLegNPV() + trade.defaultLegNPV() + trade.accrualRebateNPV()
            if not isfinite(float(balance)) or abs(float(balance)) > quote_tolerance:
                raise ValueError("independent ORE CDS legs do not balance")
            independent.append(float(trade.fairSpread()) - helper.quote.spread)
    if any(abs(value) > quote_tolerance for value in residuals):
        raise ValueError("ORE CDS helper repricing exceeds quote tolerance")
    if any(abs(value) > quote_tolerance for value in independent):
        raise ValueError("independent ORE CDS repricing exceeds quote tolerance")
    return OreSpreadCdsBootstrapResult(
        curve, tuple(_date(day) for day in pillars), tuple(survival),
        tuple(residuals), tuple(independent),
    )


__all__ = ["OreSpreadCdsBootstrapResult", "bootstrap_ore_spread_cds"]
