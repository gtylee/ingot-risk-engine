"""Explicit residual-entry Bermudan on future coupons of one coterminal swap.

QuantLib's Gaussian1d nonstandard engine selects each leg using its own
accrual reset dates. This wrapper audits that selection and rejects a retained
floating coupon whose fixing is already known at exercise. Cashflows from
begun coupons are outside this option payoff and remain separate obligations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from .bermudan_swaption import (BermudanUnderlying, BermudanSwaptionSpec, _date, _rebates,
                                 _schedules)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _supported_floating_index(underlying: BermudanUnderlying) -> ql.IborIndex:
    """Use the trade's explicit Ibor index; residual schedules are six-monthly."""
    index = underlying.index
    if not isinstance(index, ql.IborIndex) or index.tenor() != ql.Period("6M"):
        raise ValueError("coterminal residual requires an explicit six-month Ibor index")
    return index


@dataclass(frozen=True, slots=True)
class CoterminalResidualSpec:
    """Exercise enters only coupons whose accrual has not started."""

    option: BermudanSwaptionSpec
    accrued_obligations: str = "separate"
    cancellation: bool = False
    exercise_history: tuple[date, ...] = ()

    def __post_init__(self):
        if self.accrued_obligations != "separate":
            raise ValueError("accrued live obligations must remain separate")
        if self.cancellation or self.option.exercise_fraction != 1:
            raise ValueError("cancellation and partial exercise are unsupported")
        if self.exercise_history:
            raise ValueError("exercise history is unsupported")


@dataclass(frozen=True, slots=True)
class ResidualExerciseSlice:
    exercise_date: date
    first_fixed_start: date
    first_floating_start: date
    first_floating_fixing: date
    fixed_coupon_count: int
    floating_coupon_count: int
    next_fee_nominal: float
    rebate: float


@dataclass(frozen=True, slots=True)
class CoterminalResidualPrice:
    option_pv: float
    signed_pv: float
    exercise_slices: tuple[ResidualExerciseSlice, ...]
    accrued_obligations: str = "separate"


def residual_exercise_slices(spec: CoterminalResidualSpec) -> tuple[ResidualExerciseSlice, ...]:
    """Audit QuantLib's separate fixed/floating reset-date inclusion rule."""
    option = spec.option
    index = _supported_floating_index(option.underlying)
    fixed, floating = _schedules(option.underlying)
    rebates, notionals = _rebates(option, fixed, floating)
    result = []
    for exercise, nominal, rebate in zip(option.exercise_dates, notionals, rebates):
        q_exercise = _date(exercise)
        fixed_indices = [i for i in range(len(fixed) - 1) if fixed[i] >= q_exercise]
        floating_indices = [i for i in range(len(floating) - 1) if floating[i] >= q_exercise]
        if not fixed_indices or not floating_indices:
            raise ValueError("exercise has no remaining coupon on both legs")
        first_fixed, first_float = fixed[fixed_indices[0]], floating[floating_indices[0]]
        fixing = index.fixingDate(first_float)
        if fixing <= q_exercise:
            raise ValueError("retained floating fixing must be future at exercise")
        result.append(ResidualExerciseSlice(exercise, _pydate(first_fixed),
                                            _pydate(first_float), _pydate(fixing),
                                            len(fixed_indices), len(floating_indices),
                                            nominal, rebate))
    return tuple(result)


def price_coterminal_residual(spec: CoterminalResidualSpec, *, asof: date,
                              discount_curve: ql.YieldTermStructureHandle,
                              forwarding_curve: ql.YieldTermStructureHandle,
                              volatility: float, reversion: float,
                              integration_points: int = 64) -> CoterminalResidualPrice:
    """Use QuantLib's Gaussian1d backward induction over audited exercise slices."""
    today = _date(asof)
    option = spec.option
    if asof >= option.exercise_dates[0]:
        raise ValueError("exercise day/history requires an explicit event policy")
    if not isfinite(volatility) or volatility <= 0 or not isfinite(reversion) or reversion < 0 or integration_points < 16:
        raise ValueError("GSR volatility/reversion/integration points are invalid")
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount and forwarding curves are required") from exc
    if discount_curve.referenceDate() != today or forwarding_curve.referenceDate() != today:
        raise ValueError("curve reference dates must equal valuation date")
    old_date = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = today
        ql.IborCoupon.createIndexedCoupons()
        slices = residual_exercise_slices(spec)
        u = option.underlying
        source_index = _supported_floating_index(u)
        fixed, floating = _schedules(u)
        index = source_index.clone(forwarding_curve)
        swap = ql.NonstandardSwap(ql.VanillaSwap.Payer if u.payer else ql.VanillaSwap.Receiver,
                                  list(u.fixed_notionals), list(u.floating_notionals), fixed,
                                  [u.fixed_rate] * len(u.fixed_notionals),
                                  ql.Thirty360(ql.Thirty360.BondBasis), floating, index,
                                  [1.] * len(u.floating_notionals),
                                  [0.] * len(u.floating_notionals), source_index.dayCounter(),
                                  False, False, ql.ModifiedFollowing)
        exercise = ql.BermudanExercise([_date(d) for d in option.exercise_dates])
        if option.exercise_fees:
            exercise = ql.RebatedExercise(exercise, [part.rebate for part in slices])
        instrument = ql.NonstandardSwaption(swap, exercise,
                                            ql.Settlement.Physical, ql.Settlement.PhysicalOTC)
        model = ql.Gsr(discount_curve, [], [ql.QuoteHandle(ql.SimpleQuote(volatility))],
                       [ql.QuoteHandle(ql.SimpleQuote(reversion))])
        instrument.setPricingEngine(ql.Gaussian1dNonstandardSwaptionEngine(
            model, integration_points, 7.0, True, False))
        pv = float(instrument.NPV())
        if not isfinite(pv):
            raise ValueError("GSR returned a nonfinite residual option value")
        return CoterminalResidualPrice(pv, pv if option.long else -pv, slices)
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old_date
