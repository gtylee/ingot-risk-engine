"""Pathwise full-exercise marks for physical European/Bermudan swaptions.

The supplied paths are interpreted in the explicitly bound domestic LGM
measure. Exercise decisions use a cross-sectional least-squares continuation
estimate on the domestic LGM state. Raw marks are local currency values;
``deflated_marks`` are those marks divided once by the same path's domestic
LGM numeraire. This is a product kernel, not an XVA or native-parity adapter.
"""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from typing import Callable, Mapping

import numpy as np
import QuantLib as ql

from ingot.lifecycle.exercise import ExerciseLifecycleTerms
from ingot.products.bermudan_swaption import (
    BermudanUnderlying, _fee_payment_dates, _notice_dates, _rebates, _schedules,
)
from ingot.products.exercise_aware_swaption import _pricing_spec
from ingot.products.swap_leg_builder import (
    build_nonstandard_swap, coupon_legs, option_underlying_payer,
)
from ingot.scenario_pricing.lgm_exercise_path_types import LgmExercisePathValues
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _date(value: date) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("exercise path dates must be calendar dates")
    return ql.Date(value.day, value.month, value.year)


def _conditional_fit(state: np.ndarray, values: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Estimate E[values|state] with a rank-aware low-order polynomial."""
    state = np.asarray(state, dtype=float)
    values = np.asarray(values, dtype=float)
    target = np.asarray(target, dtype=float)
    if (state.ndim != 1 or values.shape != state.shape or target.ndim != 1
            or not np.isfinite(state).all() or not np.isfinite(values).all()
            or not np.isfinite(target).all()):
        raise ValueError("LGM continuation regression requires finite state vectors")
    center = float(np.mean(state))
    scale = float(np.std(state))
    if scale <= 1e-14:
        return np.full(target.shape, float(np.mean(values)))
    x = (state - center) / scale
    unique = len(np.unique(np.round(x, 12)))
    degree = min(2, unique - 1, max(0, (len(x) - 1) // 2))
    design = np.polynomial.polynomial.polyvander(x, degree)
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    result = np.polynomial.polynomial.polyval((target - center) / scale, coefficients)
    if not np.isfinite(result).all():
        raise ValueError("LGM continuation regression produced nonfinite values")
    return result


def _exercise_decisions(immediate: np.ndarray, continuation: np.ndarray) -> np.ndarray:
    """Exercise only for strictly positive signed intrinsic value.

    Least-squares continuation can be negative between sparse paths although
    all future option values are nonnegative. That regression artifact must
    never turn a zero-payoff, out-of-the-money notice into exercise.
    """
    immediate = np.asarray(immediate, dtype=float)
    continuation = np.asarray(continuation, dtype=float)
    if (immediate.ndim != 1 or continuation.shape != immediate.shape
            or not np.isfinite(immediate).all() or not np.isfinite(continuation).all()
            or np.any(immediate < 0)):
        raise ValueError("exercise policy needs finite nonnegative intrinsic and continuation vectors")
    return (immediate > 0.0) & (immediate > continuation)


def _path_digest(market: LgmScenarioMarket) -> str:
    digest = sha256()
    for currency in market.spec.currencies:
        for name, values in (("rate", market.paths.rate_states[currency]),
                             ("numeraire", market.paths.numeraires[currency])):
            array = np.ascontiguousarray(values, dtype=np.float64)
            digest.update(currency.encode("ascii"))
            digest.update(name.encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes())
    for pair, values in market.paths.fx_spots.items():
        array = np.ascontiguousarray(values, dtype=np.float64)
        digest.update(pair.encode("ascii"))
        digest.update(b"fx")
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def price_lgm_exercise_paths(
    underlying: BermudanUnderlying,
    terms: ExerciseLifecycleTerms,
    *,
    trade_id: str,
    long: bool,
    market: LgmScenarioMarket,
    projection_index: str,
    calendar_resolver: Callable[[str], ql.Calendar],
    historical_fixings: Mapping[date, float] | None = None,
) -> LgmExercisePathValues:
    """Value one full-physical-exercise swaption on an existing LGM path set.

    Every notice and fee settlement date, and each retained future floating
    fixing date, must be an exact grid date. One explicitly named same-currency
    projection curve is used. Unsupported exercise terms and currencies fail
    closed instead of silently becoming a deterministic or converted mark.
    """
    if (not isinstance(underlying, BermudanUnderlying)
            or not isinstance(market, LgmScenarioMarket)
            or not isinstance(trade_id, str) or not trade_id.strip()):
        raise ValueError("a source-configured LGM market and nonempty trade ID are required")
    if not isinstance(terms, ExerciseLifecycleTerms):
        raise ValueError("resolved ExerciseLifecycleTerms are required")
    if terms.automatic_exercise:
        raise ValueError("automatic-exercise terms are outside this optimal exercise pathwise route")
    spec = _pricing_spec(underlying, terms, long=long, calendar_resolver=calendar_resolver)
    resolved_notices = tuple(_pydate(value) for value in _notice_dates(spec))
    resolved_fees = tuple(_pydate(value) for value in _fee_payment_dates(spec)) if terms.exercise_fees else ()
    if terms.notice_dates != resolved_notices or terms.fee_payment_dates != resolved_fees:
        raise ValueError("typed notice or fee dates differ from the resolved exercise contract")
    currency = underlying.currency.upper()
    if (currency != market.measure_currency or currency not in market.spec.currencies
            or not isinstance(projection_index, str) or not projection_index.strip()):
        raise ValueError("single-currency swaption must match the explicit LGM measure currency")
    if (underlying.projection_index_id is None
            or projection_index != underlying.projection_index_id):
        raise ValueError("pathwise swaption projection index must match its resolved source identity")
    binding = market.projection_curves.get(projection_index)
    if binding is None or binding.currency != currency or not binding.reference.strip():
        raise ValueError("the named same-currency swaption projection curve is not bound to these paths")
    dates = market.paths.grid.calendar_dates
    asof = dates[0]
    if terms.notice_dates[0] <= asof:
        raise ValueError("pathwise exercise starts before the first notice; exercise history is required")
    date_index = {day: i for i, day in enumerate(dates)}
    if any(day not in date_index for day in terms.notice_dates):
        raise ValueError("all exercise notice dates must be exact scenario grid dates")
    if terms.exercise_fees and any(day not in date_index for day in terms.fee_payment_dates):
        raise ValueError("all exercise fee payment dates must be exact scenario grid dates")

    fixed, floating = _schedules(underlying, allow_resolved=True)
    ql_swap = build_nonstandard_swap(underlying, fixed, floating)
    fixed_coupons, floating_coupons = coupon_legs(ql_swap)
    rebates, _ = _rebates(spec, fixed, floating)
    fee_dates = terms.fee_payment_dates if terms.exercise_fees else ()
    if terms.exercise_fees and len(fee_dates) != len(terms.exercise_dates):
        raise ValueError("typed fee payment dates must align with exercise events")
    notices = terms.notice_dates
    if any(payment < notice for payment, notice in zip(fee_dates, notices)):
        raise ValueError("exercise fee payment may not precede its notice date")
    if (any(notice > exercise for notice, exercise in zip(notices, terms.exercise_dates))
            or any(left >= right for left, right in zip(notices, notices[1:]))):
        raise ValueError("exercise notice dates must be ordered no later than their exercise dates")

    fixed_rates = underlying.fixed_rates or (underlying.fixed_rate,) * len(underlying.fixed_notionals)
    gearings = underlying.floating_gearings or (1.0,) * len(underlying.floating_notionals)
    spreads = underlying.floating_spreads or (0.0,) * len(underlying.floating_notionals)
    index = underlying.index
    fixing_dates = tuple(_pydate(index.fixingDate(floating[i]))
                         for i in range(len(underlying.floating_notionals)))
    fixed_pay_dates = tuple(_pydate(coupon.date()) for coupon in fixed_coupons)
    pay_dates = tuple(_pydate(coupon.date()) for coupon in floating_coupons)
    if any(day not in date_index for day in (*fixed_pay_dates, *pay_dates)):
        raise ValueError("each callable swap coupon payment date must be an exact scenario grid date")
    relevant_coupons = {i for i in range(len(fixing_dates))
                        if pay_dates[i] > asof and any(
                            floating[i] >= _date(notice) for notice in notices)}
    if any(fixing_dates[i] > asof and fixing_dates[i] not in date_index
           for i in relevant_coupons):
        raise ValueError("each retained future floating fixing date must be an exact scenario grid date")
    fixings = {}
    for fixing, raw in (historical_fixings or {}).items():
        if isinstance(fixing, datetime) or not isinstance(fixing, date) or isinstance(raw, bool):
            raise ValueError("historical fixing inputs require calendar dates and finite numeric rates")
        rate = float(raw)
        if not isfinite(rate):
            raise ValueError("historical fixing inputs must be finite")
        fixings[fixing] = rate
    for i, fixing in enumerate(fixing_dates):
        if i in relevant_coupons and fixing <= asof and fixing not in fixings:
            raise ValueError(f"historical Ibor fixing required for {fixing}")

    periods = []
    realized_rates = []
    for i, fixing in enumerate(fixing_dates):
        if i not in relevant_coupons:
            periods.append(None)
            realized_rates.append(np.zeros(len(market.paths.path_ids)))
            continue
        if fixing <= asof:
            periods.append(None)
            realized_rates.append(np.full(len(market.paths.path_ids), fixings.get(fixing, 0.0)))
            continue
        q_fix = _date(fixing)
        value_date = index.valueDate(q_fix)
        maturity = index.maturityDate(value_date)
        accrual = float(index.dayCounter().yearFraction(value_date, maturity))
        py_value, py_maturity = _pydate(value_date), _pydate(maturity)
        if not accrual > 0:
            raise ValueError("named Ibor fixing period must have positive accrual")
        periods.append((py_value, py_maturity, accrual))
        realized_rates.append(market.forward_rate(
            projection_index, fixing, py_value, py_maturity, accrual))

    count = len(market.paths.path_ids)
    event_intrinsic = []
    event_rows = tuple(date_index[day] for day in notices)
    option_payer = option_underlying_payer(
        underlying.payer, long=long,
        reverse_legs_for_long=underlying.reverse_option_legs_for_long)
    fixed_sign, float_sign = ((-1.0, 1.0) if option_payer else (1.0, -1.0))

    def floating_rate(coupon: int, valuation: date) -> np.ndarray:
        fixing = fixing_dates[coupon]
        if fixing <= asof or fixing <= valuation:
            return realized_rates[coupon]
        value_date, maturity, accrual = periods[coupon]
        if value_date < valuation:
            raise ValueError("future fixing has a value date before valuation; fixing bridge is unsupported")
        return market.forward_rate(projection_index, valuation, value_date, maturity, accrual)

    def swap_mark(valuation: date, cutoff: date) -> np.ndarray:
        mark = np.zeros(count, dtype=float)
        for i, nominal in enumerate(underlying.fixed_notionals):
            start, end = fixed[i], fixed[i + 1]
            if start < _date(cutoff):
                continue
            payment_date = fixed_pay_dates[i]
            if payment_date <= valuation:
                continue
            amount = nominal * fixed_rates[i] * fixed_coupons[i].accrualPeriod() * fixed_sign
            mark += market.cashflow_mark(currency, amount, valuation, payment_date)
        for i, nominal in enumerate(underlying.floating_notionals):
            start, end = floating[i], floating[i + 1]
            if start < _date(cutoff):
                continue
            payment_date = pay_dates[i]
            if payment_date <= valuation:
                continue
            rate = floating_rate(i, valuation)
            accrual = floating_coupons[i].accrualPeriod()
            amount = nominal * accrual * (gearings[i] * rate + spreads[i]) * float_sign
            mark += market.cashflow_mark(currency, amount, valuation, payment_date)
        return mark

    for event, notice in enumerate(notices):
        underlying_value = swap_mark(notice, notice)
        if fee_dates:
            pay = fee_dates[event]
            fee_value = (rebates[event] if pay == notice else
                         rebates[event] * market.conditional_bond(currency, notice, pay))
            underlying_value = underlying_value + fee_value
        # The holder may decline exercise; a short's counterparty follows the
        # same contractual optimal exercise policy.
        event_intrinsic.append(np.maximum(underlying_value, 0.0))

    # Backward least-squares recursion at notices. The event values are
    # deflated to the same LGM measure before comparing exercise and hold.
    grid_count = len(dates)
    event_values = np.zeros((len(notices), count), dtype=float)
    decisions = [np.zeros(count, dtype=bool) for _ in notices]
    domestic_state = market.paths.rate_states[currency]
    numeraires = market.paths.numeraires[currency]
    for event in range(len(notices) - 1, -1, -1):
        row = event_rows[event]
        continuation = (np.zeros(count) if event == len(notices) - 1 else
                        _conditional_fit(domestic_state[row], event_values[event + 1],
                                         domestic_state[row]))
        immediate = event_intrinsic[event] / numeraires[row]
        decisions[event] = _exercise_decisions(immediate, continuation)
        event_values[event] = np.where(decisions[event], immediate, continuation)
    deflated = np.zeros((grid_count, count), dtype=float)
    for row in range(grid_count):
        if row > event_rows[-1]:
            continue
        event = int(np.searchsorted(event_rows, row, side="left"))
        if row == event_rows[event]:
            deflated[row] = event_values[event]
        else:
            deflated[row] = _conditional_fit(domestic_state[row], event_values[event],
                                             domestic_state[row])
    position = 1.0 if long else -1.0
    raw = position * deflated * numeraires

    exercised = np.full(count, -1, dtype=int)
    for event, selected in enumerate(decisions):
        newly = (exercised < 0) & selected
        exercised[newly] = event
    paid = np.zeros((grid_count, count), dtype=float)
    paid_coupons = np.zeros((grid_count, count), dtype=float)
    obligations = np.zeros((grid_count, count), dtype=float)
    pending_fees = np.zeros((grid_count, count), dtype=float)
    for event, notice in enumerate(notices):
        selected_paths = np.flatnonzero(exercised == event)
        if not selected_paths.size:
            continue
        cutoff = notices[event]
        fee_date = fee_dates[event] if fee_dates else None
        if fee_date is not None:
            paid[date_index[fee_date], selected_paths] = position * rebates[event]
        for i, nominal in enumerate(underlying.fixed_notionals):
            coupon = fixed_coupons[i]
            if _pydate(coupon.accrualStartDate()) < cutoff:
                continue
            payment_date = fixed_pay_dates[i]
            if payment_date <= asof:
                continue
            amount = (nominal * fixed_rates[i] * coupon.accrualPeriod()
                      * fixed_sign * position)
            paid_coupons[date_index[payment_date], selected_paths] += amount
        for i, nominal in enumerate(underlying.floating_notionals):
            coupon = floating_coupons[i]
            if _pydate(coupon.accrualStartDate()) < cutoff:
                continue
            payment_date = pay_dates[i]
            if payment_date <= asof:
                continue
            amount = (nominal * coupon.accrualPeriod()
                      * (gearings[i] * realized_rates[i] + spreads[i])
                      * float_sign * position)
            paid_coupons[date_index[payment_date], selected_paths] += amount[selected_paths]
        for row in range(grid_count):
            valuation = dates[row]
            if valuation < cutoff:
                continue
            underlying_value = swap_mark(valuation, cutoff)
            obligations[row, selected_paths] = position * underlying_value[selected_paths]
            if fee_date is not None and fee_date > valuation:
                fee_value = rebates[event] * market.conditional_bond(currency, valuation, fee_date)
                pending_fees[row, selected_paths] = position * fee_value[selected_paths]
                underlying_value = underlying_value + fee_value
            raw[row, selected_paths] = position * underlying_value[selected_paths]
    # Keep the already-paid fee cashflow out of the mark on and after its date.
    raw = np.asarray(raw, dtype=float)
    deflated_result = np.vstack([
        market.deflate(raw[row], value_date) for row, value_date in enumerate(dates)
    ])
    return LgmExercisePathValues(
        trade_id, currency, tuple(dates), market.paths.identity, raw,
        deflated_result, numeraires, obligations, pending_fees, paid, paid_coupons,
        tuple(int(value) for value in exercised),
        tuple(terms.exercise_dates), tuple(notices), tuple(fee_dates),
        projection_index, binding.reference,
        market.paths.curve_fingerprints[market.discount_curves[currency].reference],
        market.paths.curve_fingerprints[binding.reference],
        tuple(market.paths.model_fingerprints.items()),
        market.paths.model_spec_fingerprint, _path_digest(market),
    )


__all__ = ["LgmExercisePathValues", "price_lgm_exercise_paths"]
