from dataclasses import replace

import numpy as np
import pytest

from ingot.aad_exercise import (prepare_frozen_exercise_cashflows,
    replay_frozen_exercise_cashflows, stable_exercise_decisions)
from ingot.numerical.backend import NumericalBackend
from ingot.scenario_pricing.lgm_exercise_paths import price_lgm_exercise_paths
from ingot.scenario_pricing.lgm_exercise_policy import exercise_decisions

from tests.unit.scenario_pricing.test_lgm_exercise_paths import _market, _source, _trim_first_event, CALENDARS


def exercise(spec, terms, market, underlying=None, *, long=None):
    return price_lgm_exercise_paths(spec.underlying if underlying is None else underlying,
        terms, trade_id="frozen-exercise", long=spec.long if long is None else long, market=market,
        projection_index="EUR-EURIBOR-3M", calendar_resolver=CALENDARS.__getitem__)


def candidates(reference):
    """Actual native dated payments at each selected event/path, zero elsewhere."""
    shape = (len(reference.notice_dates), *reference.paid_fee_cashflows.shape)
    fees, coupons = np.zeros(shape), np.zeros(shape)
    for path, event in enumerate(reference.exercise_event_by_path):
        if event >= 0:
            fees[event, :, path] = reference.paid_fee_cashflows[:, path]
            coupons[event, :, path] = reference.paid_coupon_cashflows[:, path]
    return fees, coupons


def test_actual_six_notice_native_fee_and_coupon_ledger_frozen_replay():
    spec, terms, _ = _source()
    market = _market(spec, terms)
    reference = exercise(spec, terms, market)
    fees, coupons = candidates(reference)
    assert np.count_nonzero(fees) and np.count_nonzero(coupons)
    plan = prepare_frozen_exercise_cashflows(reference, fees, coupons)
    result = replay_frozen_exercise_cashflows(plan, fees, coupons, backend=NumericalBackend.numpy())
    np.testing.assert_array_equal(result.paid_fee_cashflows, reference.paid_fee_cashflows)
    np.testing.assert_array_equal(result.paid_coupon_cashflows, reference.paid_coupon_cashflows)
    with pytest.raises(ValueError, match="native ledger"):
        prepare_frozen_exercise_cashflows(reference, fees * 2, coupons)


def test_frozen_policy_native_notional_bumps_preserve_exercise_and_coupon_gradient():
    torch = pytest.importorskip("torch")
    spec, terms, _ = _source(_trim_first_event(include_fee=False))
    base = _market(spec, terms, paths=2)
    notice = base.paths.grid.calendar_dates.index(terms.notice_dates[0])
    states = np.zeros_like(base.paths.rate_states["EUR"])
    states[notice:, 0], states[notice:, 1] = .04, -.04
    market = _market(spec, terms, paths=2, rate_states=states)
    reference = exercise(spec, terms, market, long=True)
    assert reference.exercise_event_by_path == (0, -1)
    fees, coupons = candidates(reference)
    # An amount conditional on exercise must stay absent for a lapsed path.
    coupons[:, -1, 1] = 100_000.0
    plan = prepare_frozen_exercise_cashflows(reference, fees, coupons)
    ops = NumericalBackend.torch()
    scale = ops.array(np.array(1.,dtype=np.float64), requires_grad=True)
    result = replay_frozen_exercise_cashflows(plan, fees, ops.array(coupons)*scale, backend=ops)
    np.testing.assert_array_equal(result.paid_coupon_cashflows.detach().numpy(), reference.paid_coupon_cashflows)
    weighted = result.total_paid_cashflows / ops.array(reference.numeraire_values.copy())
    objective = weighted.sum() / 2.0
    gradient, = torch.autograd.grad(objective, scale)
    for h in (1e-4, 1e-5):
        values = []
        for bump in (-h, h):
            underlying = replace(spec.underlying,
                fixed_notionals=tuple(x*(1+bump) for x in spec.underlying.fixed_notionals),
                floating_notionals=tuple(x*(1+bump) for x in spec.underlying.floating_notionals))
            shifted = exercise(spec, terms, market, underlying, long=True)
            assert shifted.path_arrays_fingerprint == reference.path_arrays_fingerprint
            assert shifted.exercise_event_by_path == reference.exercise_event_by_path
            values.append(np.sum((shifted.paid_coupon_cashflows + shifted.paid_fee_cashflows)
                                  / shifted.numeraire_values)/2.)
        assert gradient.item() == pytest.approx((values[1]-values[0])/(2*h), rel=1e-9, abs=1e-5)
    with pytest.raises(ValueError, match="recalculated exercise"):
        replay_frozen_exercise_cashflows(plan, fees, coupons, backend=ops, policy="recalculate")


def test_native_tie_has_directional_policy_change_and_guard_refuses_gradient():
    immediate, continuation = np.array([1., 0.]), np.array([1., 0.])
    assert not exercise_decisions(immediate, continuation).any()
    with pytest.raises(ValueError, match="decision tie"):
        stable_exercise_decisions(immediate, continuation)
    assert stable_exercise_decisions(np.array([1.01]), np.array([1.])).tolist() == [True]
    assert stable_exercise_decisions(np.array([.99]), np.array([1.])).tolist() == [False]
