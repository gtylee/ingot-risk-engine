"""GSR Bermudan pricing with contractual event-specific fee payment dates."""
from __future__ import annotations

from datetime import date, datetime
from math import erf, erfc, exp, isfinite, pi, sqrt

import numpy as np
import QuantLib as ql

from ingot.products.bermudan_swaption import (
    BermudanPrice,
    BermudanSwaptionSpec,
    _rebates,
    _schedules,
    _notice_dates,
    _fee_payment_dates,
)
from ingot.products.swap_leg_builder import (
    build_nonstandard_swap, coupon_legs, option_underlying_payer,
)


def _date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _spline(values: np.ndarray, spacing: float):
    """QuantLib Spline/Lagrange cubic coefficients on an even grid."""
    secants = np.diff(values) / spacing
    count = len(values)
    slope = np.zeros(count)
    slope[0] = (-11 * values[0] + 18 * values[1] - 9 * values[2] + 2 * values[3]) / (6 * spacing)
    slope[-1] = (11 * values[-1] - 18 * values[-2] + 9 * values[-3] - 2 * values[-4]) / (6 * spacing)

    lower = np.zeros(count)
    diagonal = np.ones(count)
    upper = np.zeros(count)
    rhs = slope.copy()
    for i in range(1, count - 1):
        lower[i], diagonal[i], upper[i] = 1.0, 4.0, 1.0
        rhs[i] = 3.0 * (secants[i - 1] + secants[i])
    for i in range(1, count):
        factor = lower[i] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]
    slope[-1] = rhs[-1] / diagonal[-1]
    for i in range(count - 2, -1, -1):
        slope[i] = (rhs[i] - upper[i] * slope[i + 1]) / diagonal[i]

    for i in range(count):
        if i == 0:
            target = secants[0]
            slope[i] = (np.sign(slope[i]) * min(abs(slope[i]), abs(3 * target))
                        if slope[i] * target > 0 else 0.0)
            continue
        if i == count - 1:
            target = secants[-1]
            slope[i] = (np.sign(slope[i]) * min(abs(slope[i]), abs(3 * target))
                        if slope[i] * target > 0 else 0.0)
            continue
        pm = 0.5 * (secants[i - 1] + secants[i])
        limit = 3.0 * min(abs(secants[i - 1]), abs(secants[i]), abs(pm))
        if i > 1 and (secants[i - 1] - secants[i - 2]) * (secants[i] - secants[i - 1]) > 0:
            pd = 2.0 * secants[i - 1] - 0.5 * secants[i - 2]
            if pm * pd > 0 and pm * (secants[i - 1] - secants[i - 2]) > 0:
                limit = max(limit, 1.5 * min(abs(pm), abs(pd)))
        if i < count - 2 and (secants[i] - secants[i - 1]) * (secants[i + 1] - secants[i]) > 0:
            pu = 1.5 * secants[i] - 0.5 * secants[i + 1]
            if pm * pu > 0 and -pm * (secants[i] - secants[i - 1]) > 0:
                limit = max(limit, 1.5 * min(abs(pm), abs(pu)))
        slope[i] = (np.sign(slope[i]) * min(abs(slope[i]), limit)
                    if slope[i] * pm > 0 else 0.0)

    a = slope[:-1]
    b = (3 * secants - slope[1:] - 2 * slope[:-1]) / spacing
    c = (slope[1:] + slope[:-1] - 2 * secants) / (spacing * spacing)
    return a, b, c


def _evaluate(grid: np.ndarray, values: np.ndarray, coefficients, points: np.ndarray):
    a, b, c = coefficients
    indices = np.clip(np.searchsorted(grid, points, side="right") - 1, 0, len(grid) - 2)
    delta = points - grid[indices]
    return values[indices] + delta * (a[indices] + delta * (b[indices] + delta * c[indices]))


def _phi(value: float) -> float:
    return 0.0 if abs(value) > 40 else exp(-0.5 * value * value) / sqrt(2 * pi)


def _mass(left: float, right: float) -> float:
    root_two = sqrt(2.0)
    if left >= 0:
        return 0.5 * (erfc(left / root_two) - erfc(right / root_two))
    if right <= 0:
        return 0.5 * (erfc(-right / root_two) - erfc(-left / root_two))
    return 0.5 * (erf(right / root_two) - erf(left / root_two))


def _integral_segment(x: float, left: float, right: float, value: float,
                      a: float, b: float, c: float) -> float:
    mass = _mass(left, right)
    phi_left, phi_right = _phi(left), _phi(right)
    first = phi_left - phi_right
    second = mass + left * phi_left - right * phi_right
    third = (left * left + 2) * phi_left - (right * right + 2) * phi_right
    local1 = first - x * mass
    local2 = second - 2 * x * first + x * x * mass
    local3 = third - 3 * x * second + 3 * x * x * first - x**3 * mass
    return value * mass + a * local1 + b * local2 + c * local3


def _normal_integral(grid: np.ndarray, values: np.ndarray, coefficients, *, call: bool) -> float:
    a, b, c = coefficients
    result = sum(_integral_segment(grid[i], grid[i], grid[i + 1], values[i],
                                   a[i], b[i], c[i])
                 for i in range(len(grid) - 1))
    if call:
        i = len(grid) - 2
        result += _integral_segment(grid[i], grid[-1], 100.0, values[i], a[i], b[i], c[i])
    else:
        result += _integral_segment(grid[0], -100.0, grid[0], values[0], a[0], b[0], c[0])
    return result


def _conditional_grid(process, grid: np.ndarray, current_time: float,
                      next_time: float, current_y: float) -> np.ndarray:
    total_sd = process.stdDeviation(0.0, 0.0, next_time)
    total_mean = process.expectation(0.0, 0.0, next_time)
    current_sd = process.stdDeviation(0.0, 0.0, current_time)
    next_sd = process.stdDeviation(current_time, 0.0, next_time - current_time)
    current_mean = process.expectation(0.0, 0.0, current_time)
    current_state = current_y * current_sd + current_mean
    next_mean = process.expectation(current_time, current_state, next_time - current_time)
    return (next_mean + next_sd * grid - total_mean) / total_sd


def price_with_event_fee_dates(
    spec: BermudanSwaptionSpec,
    *,
    asof: date,
    discount_curve: ql.YieldTermStructureHandle,
    forwarding_curve: ql.YieldTermStructureHandle,
    volatility: float,
    reversion: float,
    fee_payment_dates: tuple[date, ...],
    integration_points: int = 64,
) -> BermudanPrice:
    """Price ORE-style Bermudan exercise with each fee paid on its own date.

    This ports QuantLib's Gaussian1d nonstandard swaption recursion. The ORE
    fee date is discounted from each notice state with the GSR zero-coupon
    bond, while the state grid and continuation integral follow QuantLib's
    Gaussian1dEngine interpolation and terminal-measure convention.
    """
    if not isinstance(asof, date) or isinstance(asof, datetime):
        raise ValueError("valuation date must be a calendar date")
    if spec.underlying.fixed_payment_lag or spec.underlying.floating_payment_lag:
        raise ValueError("QuantLib NonstandardSwaption pricing does not support ORE payment lags or explicit payment calendars")
    if len(fee_payment_dates) != len(spec.exercise_dates):
        raise ValueError("fee payment dates must align with contractual exercise dates")
    if any(not isinstance(day, date) or isinstance(day, datetime) for day in fee_payment_dates):
        raise ValueError("fee payment dates must be calendar dates")
    if (not isfinite(volatility) or volatility <= 0 or not isfinite(reversion)
            or reversion < 0 or integration_points < 16):
        raise ValueError("GSR requires positive volatility and valid reversion/integration points")

    today = _date(asof)
    notices = _notice_dates(spec)
    if today >= notices[0]:
        raise ValueError("exercise-day or post-first-exercise notice valuation requires exercise history/event policy")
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
        ql.IborCoupon.createIndexedCoupons()
        fixed, floating = _schedules(spec.underlying, allow_resolved=True)
        rebates, notionals = _rebates(spec, fixed, floating)
        pay_dates = tuple(_date(day) for day in fee_payment_dates)
        if spec.exercise_fees:
            expected = tuple(date(day.year(), day.month(), day.dayOfMonth())
                             for day in _fee_payment_dates(spec))
            if tuple(fee_payment_dates) != expected:
                raise ValueError("event fee payment dates differ from the resolved ORE schedule")
        if any(pay < notice for pay, notice in zip(pay_dates, notices)):
            raise ValueError("exercise fee payment must not precede its notice date")

        u = spec.underlying
        model = ql.Gsr(discount_curve, [],
                       [ql.QuoteHandle(ql.SimpleQuote(volatility))],
                       [ql.QuoteHandle(ql.SimpleQuote(reversion))], 60.0)
        process = model.stateProcess()
        reference = discount_curve.referenceDate()
        times = [discount_curve.dayCounter().yearFraction(reference, d) for d in notices]
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError("notice dates must be strictly increasing on the GSR model clock")

        grid_points = int(integration_points)
        state_grid = np.linspace(-7.0, 7.0, 2 * grid_points + 1)
        spacing = state_grid[1] - state_grid[0]
        index = u.index.clone(forwarding_curve)
        fixed_rates = u.fixed_rates or (u.fixed_rate,) * len(u.fixed_notionals)
        gearings = u.floating_gearings or (1.0,) * len(u.floating_notionals)
        spreads = u.floating_spreads or (0.0,) * len(u.floating_notionals)
        payment_convention = (u.payment_convention if u.payment_convention is not None
                              else ql.ModifiedFollowing)
        option_payer = option_underlying_payer(
            u.payer, long=spec.long, reverse_legs_for_long=u.reverse_option_legs_for_long)
        call = option_payer
        swap_sign = 1.0 if option_payer else -1.0
        ql_swap = build_nonstandard_swap(
            u, fixed, floating, index=index, payer=option_payer)
        fixed_coupons, floating_coupons = coupon_legs(ql_swap)
        exercise_values = []

        for event, notice in enumerate(notices):
            event_date = notice
            event_time = times[event]
            numeraire = np.array([model.numeraire(event_time, y, discount_curve)
                                  for y in state_grid])
            fee_bond = np.array([model.zerobond(pay_dates[event], event_date, y, discount_curve)
                                 for y in state_grid])
            fixed_pv = np.zeros(len(state_grid))
            for i, nominal in enumerate(u.fixed_notionals):
                start, end = fixed[i], fixed[i + 1]
                if start < notice:
                    continue
                payment = fixed.calendar().adjust(end, payment_convention)
                amount = nominal * fixed_rates[i] * fixed_coupons[i].accrualPeriod()
                fixed_pv += amount * np.array([
                    model.zerobond(payment, event_date, y, discount_curve) for y in state_grid])

            floating_pv = np.zeros(len(state_grid))
            for i, nominal in enumerate(u.floating_notionals):
                start, end = floating[i], floating[i + 1]
                if start < notice:
                    continue
                payment = floating.calendar().adjust(end, payment_convention)
                fixing = index.fixingDate(start)
                accrual = floating_coupons[i].accrualPeriod()
                amount = np.array([
                    nominal * accrual * (gearings[i] * model.forwardRate(
                        fixing, event_date, y, index) + spreads[i]) for y in state_grid])
                bonds = np.array([model.zerobond(payment, event_date, y, discount_curve)
                                  for y in state_grid])
                floating_pv += amount * bonds

            exercise_values.append((swap_sign * (floating_pv - fixed_pv)
                                    + rebates[event] * fee_bond) / numeraire)

        continuation = np.zeros(len(state_grid))
        for event in range(len(notices) - 1, -1, -1):
            if event < len(notices) - 1:
                conditional_values = np.empty(len(state_grid))
                for k, current_y in enumerate(state_grid):
                    next_grid = _conditional_grid(process, state_grid, times[event],
                                                  times[event + 1], current_y)
                    p = _evaluate(state_grid, continuation,
                                  _spline(continuation, spacing), next_grid)
                    conditional_values[k] = _normal_integral(
                        state_grid, p, _spline(p, spacing), call=call)
                continuation = conditional_values
            continuation = np.maximum(continuation, exercise_values[event])

        first_grid = _conditional_grid(process, state_grid, 0.0, times[0], 0.0)
        first_values = _evaluate(state_grid, continuation,
                                 _spline(continuation, spacing), first_grid)
        value = float(_normal_integral(state_grid, first_values,
                                       _spline(first_values, spacing), call=call)
                      * model.numeraire(0.0, 0.0, discount_curve))
        if not isfinite(value):
            raise ValueError("event-fee GSR recursion returned a nonfinite price")
        return BermudanPrice(value, value if spec.long else -value, rebates, notionals,
                             tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in notices),
                             fee_payment_dates)
    finally:
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old
