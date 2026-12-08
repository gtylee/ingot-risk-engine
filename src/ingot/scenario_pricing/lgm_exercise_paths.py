"""Pathwise full-exercise marks for physical European/Bermudan swaptions.

The supplied paths are interpreted in the explicitly bound domestic LGM
measure. Exercise decisions use a cross-sectional least-squares continuation
estimate on the domestic LGM state. Raw marks are local currency values;
``deflated_marks`` are those marks divided once by the same path's domestic
LGM numeraire. This is a product kernel, not an XVA or native-parity adapter.
"""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
from typing import Callable, Mapping

import numpy as np
import QuantLib as ql

from ingot.lifecycle.exercise import ExerciseLifecycleTerms
from ingot.conventions.daycounts import day_counter
from ingot.scenario_pricing.exercise_coupon_fraction import coupon_participation
from ingot.products.bermudan_swaption import (
    BermudanUnderlying, _fee_payment_dates, _notice_dates, _rebates, _schedules,
)
from ingot.products.exercise_aware_swaption import _pricing_spec
from ingot.products.swap_leg_builder import (
    build_nonstandard_swap, coupon_legs, option_underlying_payer,
)
from ingot.scenario_pricing.lgm_exercise_path_types import LgmExercisePathValues
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_exercise_policy import (
    apply_exercise_policy, path_digest, validate_training_market,
)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _date(value: date) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("exercise path dates must be calendar dates")
    return ql.Date(value.day, value.month, value.year)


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
    training_market: LgmScenarioMarket | None = None,
) -> LgmExercisePathValues:
    """Value one full-physical-exercise swaption on an existing LGM path set.

    Where selected by the source terms, mid-coupon exercise prorates the
    retained original fixed/Ibor coupon amount on the declared model clock,
    preserving its original fixing, accrual reference and payment dates.

    Every notice and fee settlement date, and each retained future floating
    fixing date, must be an exact grid date. One explicitly named same-currency
    projection curve is used. Unsupported exercise terms and currencies fail
    closed instead of silently becoming a deterministic or converted mark.
    Independent training paths can be supplied; otherwise results explicitly
    carry the in-sample (diagnostic) policy designation.
    """
    if (not isinstance(underlying, BermudanUnderlying)
            or not isinstance(market, LgmScenarioMarket)
            or not isinstance(trade_id, str) or not trade_id.strip()):
        raise ValueError("a source-configured LGM market and nonempty trade ID are required")
    if not isinstance(terms, ExerciseLifecycleTerms):
        raise ValueError("resolved ExerciseLifecycleTerms are required")
    if terms.automatic_exercise:
        raise ValueError("automatic-exercise terms are outside this optimal exercise pathwise route")
    spec = _pricing_spec(underlying, terms, long=long, calendar_resolver=calendar_resolver,
                         allow_mid_coupon=True)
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
    if any(day > asof and day not in date_index for day in (*fixed_pay_dates, *pay_dates)):
        raise ValueError("each callable swap coupon payment date must be an exact scenario grid date")
    participation_args = dict(mid_coupon=terms.mid_coupon_exercise, asof=asof,
        clock=(day_counter(dict(market.spec.rate_params)[currency].model_day_counter)
               if terms.mid_coupon_exercise else ql.Actual365Fixed()),
        notice_calendar=spec.notice_calendar or ql.NullCalendar(),
        notice_days=spec.notice_days, notice_convention=spec.notice_convention)
    fixed_fraction = coupon_participation(fixed_coupons, notices, **participation_args)
    floating_fraction = coupon_participation(floating_coupons, notices, **participation_args)
    event_by_notice = {notice: event for event, notice in enumerate(notices)}
    relevant_coupons = {i for i in range(len(fixing_dates))
                        if pay_dates[i] > asof and any(row[i]>0 for row in floating_fraction)}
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
    for i, fixing in enumerate(fixing_dates):
        if i not in relevant_coupons or fixing <= asof:
            periods.append(None)
            continue
        q_fix = _date(fixing)
        value_date = index.valueDate(q_fix)
        maturity = index.maturityDate(value_date)
        accrual = float(index.dayCounter().yearFraction(value_date, maturity))
        if not accrual > 0:
            raise ValueError("named Ibor fixing period must have positive accrual")
        periods.append((_pydate(value_date), _pydate(maturity), accrual))

    count = len(market.paths.path_ids)
    event_rows = tuple(date_index[day] for day in notices)
    option_payer = option_underlying_payer(
        underlying.payer, long=long,
        reverse_legs_for_long=underlying.reverse_option_legs_for_long)
    fixed_sign, float_sign = ((-1.0, 1.0) if option_payer else (1.0, -1.0))

    def market_cashflows(view):
        path_count = len(view.paths.path_ids)
        realized_rates = []
        for i, fixing in enumerate(fixing_dates):
            if i not in relevant_coupons:
                realized_rates.append(np.zeros(path_count))
            elif fixing <= asof:
                realized_rates.append(np.full(path_count, fixings[fixing]))
            else:
                realized_rates.append(view.forward_rate(projection_index, fixing, *periods[i]))

        def floating_rate(coupon: int, valuation: date) -> np.ndarray:
            fixing = fixing_dates[coupon]
            if fixing <= asof or fixing <= valuation:
                return realized_rates[coupon]
            value_date, maturity, accrual = periods[coupon]
            if value_date < valuation:
                raise ValueError("future fixing has a value date before valuation; fixing bridge is unsupported")
            return view.forward_rate(projection_index, valuation, value_date, maturity, accrual)

        def swap_mark(valuation: date, cutoff: date) -> np.ndarray:
            mark = np.zeros(path_count, dtype=float)
            event = event_by_notice[cutoff]
            for i, nominal in enumerate(underlying.fixed_notionals):
                fraction = fixed_fraction[event][i]
                if fraction <= 0 or fixed_pay_dates[i] <= valuation:
                    continue
                amount = nominal * fixed_rates[i] * fixed_coupons[i].accrualPeriod() * fixed_sign * fraction
                mark += view.cashflow_mark(currency, amount, valuation, fixed_pay_dates[i])
            for i, nominal in enumerate(underlying.floating_notionals):
                fraction = floating_fraction[event][i]
                if fraction <= 0 or pay_dates[i] <= valuation:
                    continue
                rate = floating_rate(i, valuation)
                accrual = floating_coupons[i].accrualPeriod()
                amount = nominal * accrual * (gearings[i] * rate + spreads[i]) * float_sign * fraction
                mark += view.cashflow_mark(currency, amount, valuation, pay_dates[i])
            return mark

        intrinsic = []
        for event, notice in enumerate(notices):
            underlying_value = swap_mark(notice, notice)
            if fee_dates:
                pay = fee_dates[event]
                fee_value = (rebates[event] if pay == notice else
                             rebates[event] * view.conditional_bond(currency, notice, pay))
                underlying_value = underlying_value + fee_value
            intrinsic.append(np.maximum(underlying_value, 0.0) / view.paths.numeraires[currency][event_rows[event]])
        return swap_mark, realized_rates, np.asarray(intrinsic)

    swap_mark, realized_rates, intrinsic = market_cashflows(market)
    training = market if training_market is None else training_market
    if training_market is not None:
        validate_training_market(training, market, currency, projection_index)
        _, train_rates, training_intrinsic = market_cashflows(training)
    else:
        training_intrinsic = intrinsic
        train_rates = realized_rates

    # A contractual fixing can precede its notice. Preserve the observed
    # rate in the regression state if that coupon is retained on exercise;
    # do not look ahead to fixings not yet known at the valuation date.
    def observed_fixing_state(rates):
        features = {}
        for event, notice in enumerate(notices):
            candidates = [i for i in relevant_coupons
                          if asof < fixing_dates[i] < notice and floating_fraction[event][i]>0]
            if len(candidates) > 1:
                raise ValueError("exercise supports at most one known stochastic fixing per notice state")
            for i in candidates:
                for row in range(date_index[fixing_dates[i]], event_rows[event]):
                    features[(row, event)] = (rates[i],)
        return features

    deflated, exercised, stopping_payoffs = apply_exercise_policy(
        training.paths.rate_states[currency], training_intrinsic,
        market.paths.rate_states[currency], intrinsic, event_rows,
        training_fixings=observed_fixing_state(train_rates),
        evaluation_fixings=observed_fixing_state(realized_rates),
    )
    grid_count = len(dates)
    numeraires = market.paths.numeraires[currency]
    position = 1.0 if long else -1.0
    raw = position * deflated * numeraires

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
            fraction = fixed_fraction[event][i]
            if fraction <= 0:
                continue
            payment_date = fixed_pay_dates[i]
            if payment_date <= asof:
                continue
            amount = (nominal * fixed_rates[i] * coupon.accrualPeriod()
                      * fixed_sign * position * fraction)
            paid_coupons[date_index[payment_date], selected_paths] += amount
        for i, nominal in enumerate(underlying.floating_notionals):
            coupon = floating_coupons[i]
            fraction = floating_fraction[event][i]
            if fraction <= 0:
                continue
            payment_date = pay_dates[i]
            if payment_date <= asof:
                continue
            amount = (nominal * coupon.accrualPeriod()
                      * (gearings[i] * realized_rates[i] + spreads[i])
                      * float_sign * position * fraction)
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
        market.paths.model_spec_fingerprint, path_digest(market),
        position * stopping_payoffs, training.paths.identity, path_digest(training),
        training_market is not None,
        scope=("controlled_lgm_measure_physical_swaption_broken_coupon_path_marks"
               if terms.mid_coupon_exercise else "controlled_lgm_measure_physical_swaption_path_marks"),
    )


__all__ = ["LgmExercisePathValues", "price_lgm_exercise_paths"]
