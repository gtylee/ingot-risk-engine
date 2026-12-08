"""Least-squares exercise policy with separate training and evaluation paths.

Train on realized discounted stopping payoffs, not forecasts from preceding
regressions. Apply the fitted rule to hold-out paths without refitting there.
A nonnegative continuation prevents regression artifacts producing negative
unexercised option values or exercise of zero intrinsic value.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations_with_replacement

import numpy as np

from typing import Mapping

from ingot.curve_views import curve_fingerprint
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


def conditional_fit(state: np.ndarray, values: np.ndarray, target: np.ndarray) -> np.ndarray:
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
    degree = min(3, unique - 1, max(0, (len(x) - 1) // 2))
    design = np.polynomial.polynomial.polyvander(x, degree)
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    result = np.polynomial.polynomial.polyval((target - center) / scale, coefficients)
    if not np.isfinite(result).all():
        raise ValueError("LGM continuation regression produced nonfinite values")
    return result


def _condition_with_fixings(state, values, target, known_fixings, target_fixings):
    """Include the one retained, already observed coupon fixing when needed."""
    if not known_fixings:
        return conditional_fit(state, values, target)
    if len(known_fixings) != len(target_fixings) or len(known_fixings) > 1:
        raise ValueError("exercise supports at most one known stochastic fixing per notice state")
    train = np.column_stack((state, *known_fixings))
    test = np.column_stack((target, *target_fixings))
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("exercise state and observed fixing must be finite")
    center, scale = np.mean(train, axis=0), np.std(train, axis=0)
    active = scale > 1e-14
    if not active.any():
        return np.full(len(test), np.mean(values))
    x = (train[:, active] - center[active]) / scale[active]
    y = (test[:, active] - center[active]) / scale[active]
    # Two-dimensional quadratic basis with a rank-aware linear fallback.
    terms = [()] + [(k,) for k in range(x.shape[1])]
    if len(train) >= 2 * (len(terms) + 3):
        terms += list(combinations_with_replacement(range(x.shape[1]), 2))
    def design(matrix):
        return np.column_stack([np.prod(matrix[:, term], axis=1) for term in terms])
    fit, *_ = np.linalg.lstsq(design(x), values, rcond=1e-10)
    result = design(y) @ fit
    if not np.isfinite(result).all():
        raise ValueError("exercise fixing-state regression produced nonfinite continuation")
    return result


def exercise_decisions(immediate: np.ndarray, continuation: np.ndarray) -> np.ndarray:
    immediate = np.asarray(immediate, dtype=float)
    continuation = np.asarray(continuation, dtype=float)
    if (immediate.ndim != 1 or continuation.shape != immediate.shape
            or not np.isfinite(immediate).all() or not np.isfinite(continuation).all()
            or np.any(immediate < 0)):
        raise ValueError("exercise policy needs finite intrinsic and continuation vectors")
    return (immediate > 0.0) & (immediate > np.maximum(continuation, 0.0))


def path_digest(market: LgmScenarioMarket) -> str:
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
        digest.update(array.tobytes())
    return digest.hexdigest()


def validate_training_market(training: LgmScenarioMarket, evaluation: LgmScenarioMarket,
                             currency: str, projection_index: str) -> None:
    """Require the same pricing state space and a separately identified path run."""
    if not isinstance(training, LgmScenarioMarket):
        raise TypeError("exercise training requires a typed LGM scenario market")
    train, test = training.paths, evaluation.paths
    if (train.grid != test.grid or training.measure_currency != currency
            or train.identity.base_currency != test.identity.base_currency
            or train.model_spec_fingerprint != test.model_spec_fingerprint
            or train.model_fingerprints != test.model_fingerprints
            or train.curve_fingerprints != test.curve_fingerprints
            or training.conditional_curve_grid != evaluation.conditional_curve_grid
            or set(training.projection_curves) != set(evaluation.projection_curves)
            or set(training.discount_curves) != set(evaluation.discount_curves)):
        raise ValueError("exercise training market model, curves, and calendar grid must match evaluation")
    for key, other, kind in ((currency, evaluation.discount_curves, training.discount_curves),
                             (projection_index, evaluation.projection_curves, training.projection_curves)):
        if kind[key].reference != other[key].reference or kind[key].currency != other[key].currency:
            raise ValueError("exercise training and evaluation have different selected curve roles")
    for a, b in ((training.conditional_discount_curves, evaluation.conditional_discount_curves),
                 (training.conditional_projection_curves, evaluation.conditional_projection_curves)):
        if set(a) != set(b) or any(
                curve_fingerprint(a[key], train.grid.calendar_dates, train.grid.model_times)
                != curve_fingerprint(b[key], test.grid.calendar_dates, test.grid.model_times)
                for key in a):
            raise ValueError("exercise training and evaluation have different conditional curves")
    if train.identity.run_id == test.identity.run_id:
        raise ValueError("exercise training and evaluation require distinct scenario runs")
    train_state, test_state = train.rate_states[currency], test.rate_states[currency]
    if (not np.all(train_state[0] == train_state[0, 0])
            or not np.all(test_state[0] == train_state[0, 0])):
        raise ValueError("exercise training and evaluation must share a deterministic initial state")
    # Distinct labels alone are not evidence of hold-out independence. Reject
    # exact reuse even after permuting/subsetting the path axis. Independent
    # streams remain a caller responsibility; this detects literal overlap.
    training_columns = {sha256(np.ascontiguousarray(column).tobytes()).digest()
                        for column in train_state.T}
    if any(sha256(np.ascontiguousarray(column).tobytes()).digest() in training_columns
           for column in test_state.T):
        raise ValueError("exercise training and evaluation repeat the same path prefix or columns")


def apply_exercise_policy(training_states: np.ndarray, training_intrinsic: np.ndarray,
                          evaluation_states: np.ndarray, evaluation_intrinsic: np.ndarray,
                          event_rows: tuple[int, ...], *,
                          training_fixings: Mapping[tuple[int, int], tuple[np.ndarray, ...]] | None = None,
                          evaluation_fixings: Mapping[tuple[int, int], tuple[np.ndarray, ...]] | None = None,
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return held-out deflated marks, selected events, and realized stopping payoffs.

    The state matrices are date/path ordered. Intrinsic matrices are
    event/path ordered, already deflated. Rows after a selected exercise are
    replaced by the cashflow valuation kernel, not option regression.
    """
    train_state, test_state = np.asarray(training_states), np.asarray(evaluation_states)
    train_immediate, test_immediate = np.asarray(training_intrinsic), np.asarray(evaluation_intrinsic)
    n_events = len(event_rows)
    if (train_state.ndim != 2 or test_state.ndim != 2 or train_state.shape[0] != test_state.shape[0]
            or train_immediate.shape != (n_events, train_state.shape[1])
            or test_immediate.shape != (n_events, test_state.shape[1]) or not n_events
            or not train_state.shape[1] or not test_state.shape[1]
            or any(not isinstance(row, int) or row < 0 or row >= train_state.shape[0] for row in event_rows)
            or any(left >= right for left, right in zip(event_rows, event_rows[1:]))
            or not np.isfinite(train_state).all() or not np.isfinite(test_state).all()
            or not np.isfinite(train_immediate).all() or not np.isfinite(test_immediate).all()
            or np.any(train_immediate < 0) or np.any(test_immediate < 0)):
        raise ValueError("exercise policy requires aligned nonnegative deflated intrinsic matrices")
    training_fixings = training_fixings or {}
    evaluation_fixings = evaluation_fixings or {}
    if set(training_fixings) != set(evaluation_fixings):
        raise ValueError("training and evaluation need the same observed-fixing state definition")

    def predict(row, event, future, on_training=False):
        known = training_fixings.get((row, event), ())
        if on_training:
            return _condition_with_fixings(train_state[row], future, train_state[row], known, known)
        observed = evaluation_fixings.get((row, event), ())
        return _condition_with_fixings(train_state[row], future, test_state[row], known, observed)

    train_payoffs = np.zeros_like(train_immediate)
    test_values = np.zeros_like(test_immediate)
    decisions = np.zeros_like(test_immediate, dtype=bool)
    for event in range(n_events - 1, -1, -1):
        row = event_rows[event]
        if event == n_events - 1:
            train_cont = np.zeros(train_state.shape[1])
            test_cont = np.zeros(test_state.shape[1])
            future_cash = train_cont
        else:
            future_cash = train_payoffs[event + 1]
            train_cont = np.maximum(predict(row, event+1, future_cash, on_training=True), 0.0)
            test_cont = np.maximum(predict(row, event+1, future_cash), 0.0)
        train_exercise = exercise_decisions(train_immediate[event], train_cont)
        train_payoffs[event] = np.where(train_exercise, train_immediate[event], future_cash)
        decisions[event] = exercise_decisions(test_immediate[event], test_cont)
        test_values[event] = np.where(decisions[event], test_immediate[event], test_cont)

    marks = np.zeros_like(test_state, dtype=float)
    for row in range(event_rows[-1] + 1):
        event = int(np.searchsorted(event_rows, row, side="left"))
        marks[row] = (test_values[event] if row == event_rows[event] else
                      np.maximum(predict(row, event, train_payoffs[event]), 0.0))
    selected = np.full(test_state.shape[1], -1, dtype=int)
    realized = np.zeros(test_state.shape[1], dtype=float)
    for event in range(n_events):
        newly = (selected < 0) & decisions[event]
        selected[newly] = event
        realized[newly] = test_immediate[event, newly]
    return marks, selected, realized
