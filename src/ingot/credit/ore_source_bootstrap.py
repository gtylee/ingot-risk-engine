"""Pinned ORE SpreadCDS helper date construction and calibration semantics."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import TYPE_CHECKING, Sequence

import QuantLib as ql

if TYPE_CHECKING:
    from ingot.credit.bootstrap import CreditSpreadQuote, SpreadCdsBootstrapSpec


# ORE's SpreadCdsHelper creates a 1% running-spread CDS and uses the QL
# CreditDefaultSwap default of three cash-settlement days.
_ORE_HELPER_RUNNING_SPREAD = 0.01
_ORE_CDS_CASH_SETTLEMENT_DAYS = 3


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


def bootstrap_ore_spread_cds(
    spec: SpreadCdsBootstrapSpec,
    discount: ql.YieldTermStructureHandle,
    curve_day_counter: ql.DayCounter,
    quote_tolerance: float,
    validate_instruments: bool,
) -> OreSpreadCdsBootstrapResult:
    """Bootstrap source helpers as log-linear survival with QuantLib's root solver."""
    anchor = _qdate(spec.asof)
    helpers = _helpers(spec)
    pillars: list[ql.Date] = []
    hazards: list[float] = []
    for helper in helpers:
        prior_pillars = tuple(pillars)
        prior_hazards = tuple(hazards)

        def objective(candidate_hazard: float) -> float:
            candidate_hazards = [*prior_hazards, candidate_hazard]
            candidate_curve = _hazard_curve(
                anchor, (*prior_pillars, helper.pillar), candidate_hazards,
                curve_day_counter,
            )
            candidate_curve.enableExtrapolation()
            probability = ql.DefaultProbabilityTermStructureHandle(candidate_curve)
            trade = _instrument(
                helper, spec, discount, probability, _ORE_HELPER_RUNNING_SPREAD)
            return float(trade.fairSpread()) - helper.quote.spread

        lower = 0.0
        lower_value = objective(lower)
        guess = max(helper.quote.spread / (1.0 - spec.recovery), 1e-8)
        upper = max(guess * 2.0, 0.01)
        upper_value = objective(upper)
        while upper_value < 0.0 and upper < 100.0:
            upper *= 2.0
            upper_value = objective(upper)
        if lower_value > 0.0 or upper_value < 0.0:
            raise ValueError("could not bracket configured CDS hazard pillar")
        root = ql.Brent().solve(
            objective, min(1e-13, quote_tolerance / 10.0),
            min(max(guess, lower), upper), lower, upper,
        )
        if not isfinite(float(root)) or root <= 0.0:
            raise ValueError("configured CDS pillar produced an invalid hazard")
        pillars.append(helper.pillar)
        hazards.append(float(root))

    curve = _hazard_curve(anchor, pillars, hazards, curve_day_counter)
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
