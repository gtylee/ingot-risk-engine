"""Independent exact empirical risk and interval/refinement property tests."""
from fractions import Fraction
from math import ceil

import numpy as np
import pytest

from ingot.market_risk.rank_refinement import (
    ExactRepriceError,
    LossIntervalContradiction,
    loss_risk_bounds,
    refine_tail_risk,
)


def exact_reference(losses, confidence, weights=None):
    """Independent rational CDF/integral oracle (not the refinement code)."""
    if weights is None:
        weights = np.ones(len(losses))
    source = [
        (Fraction(float(x)), Fraction(float(w)))
        for x, w in zip(losses, weights, strict=True) if w > 0
    ]
    source.sort()
    total = sum((w for _, w in source), Fraction())
    q = Fraction(str(float(confidence)))
    cdf = Fraction()
    rank = None
    integral = Fraction()
    # Integrate the inverse empirical CDF on [q,1] in ascending order,
    # including the exact fractional mass crossing q.
    for loss, weight in source:
        previous = cdf
        cdf += weight / total
        if rank is None and cdf >= q:
            rank = loss
        width = max(Fraction(), cdf - max(previous, q))
        integral += width * loss
    return float(rank), float(integral / (1 - q))


def _ids(n):
    return tuple(f"scenario-{i:05d}" for i in range(n))


def _lookup(ids, truth):
    values = dict(zip(ids, truth, strict=True))
    calls = []

    def callback(batch):
        assert isinstance(batch, tuple)
        assert not set(batch).intersection(calls)
        calls.extend(batch)
        return [values[key] for key in batch]

    return callback, calls


def _assert_exact(result, truth, confidence, weights=None):
    rank, es = exact_reference(truth, confidence, weights)
    assert result.bounds.var_lower == result.bounds.var_upper == rank
    assert result.bounds.expected_shortfall_lower == pytest.approx(es, rel=3e-15, abs=1e-14)
    assert result.bounds.expected_shortfall_upper == result.bounds.expected_shortfall_lower


def _assert_nested(result, original_lo, original_hi, var_tol=0., es_tol=0.):
    """Every chosen guaranteed row was a possible influencer at that batch."""
    lo = np.array(original_lo, dtype=float)
    hi = np.array(original_hi, dtype=float)
    keys = {key: i for i, key in enumerate(result.scenario_ids)}
    exact = dict(result.exact_losses)
    for previous, current in zip(result.trace, result.trace[1:]):
        old, new = previous.bounds, current.bounds
        assert old.var_lower <= new.var_lower <= new.var_upper <= old.var_upper
        assert old.expected_shortfall_lower <= new.expected_shortfall_lower
        assert new.expected_shortfall_upper <= old.expected_shortfall_upper
        for key in current.repriced_ids:
            i = keys[key]
            assert lo[i] < hi[i]
            could_change_rank = (
                old.var_width > var_tol and hi[i] > old.var_lower and lo[i] < old.var_upper
            )
            could_change_es = (
                old.es_width > es_tol and hi[i] > old.tail_cutoff_lower
            )
            assert could_change_rank or could_change_es
            lo[i] = hi[i] = exact[key]


def test_signed_loss_left_quantile_and_fractional_es_with_nonuniform_weights():
    losses = [-8., -2., 10., 30., 2000.]
    weights = [1., 2., 4., 3., 0.]
    # q=.65: VaR=10; whole 30 loss mass=3, residual .5 mass at 10.
    bounds = loss_risk_bounds(losses, losses, confidence=.65, weights=weights)
    assert bounds.var_lower == bounds.var_upper == 10.
    assert bounds.expected_shortfall_lower == pytest.approx((3*30 + .5*10)/3.5)
    assert bounds.expected_shortfall_upper == bounds.expected_shortfall_lower
    assert bounds.es_width == bounds.var_width == 0.
    gain = loss_risk_bounds([-9., -4., -2.], [-9., -4., -2.], confidence=.5)
    assert gain.var_lower == -4.
    assert gain.expected_shortfall_lower == pytest.approx((-2. - .5*4.)/1.5)


@pytest.mark.parametrize("confidence", [.9, .95, .99, .999])
def test_exact_uniform_boundary_does_not_select_next_atom(confidence):
    losses = np.arange(1000, dtype=float)
    bounds = loss_risk_bounds(losses, losses, confidence=confidence)
    assert bounds.var_lower == ceil(confidence * len(losses)) - 1
    var, es = exact_reference(losses, confidence)
    assert bounds.var_upper == var
    assert bounds.expected_shortfall_lower == pytest.approx(es)


def test_weighted_ties_exact_decimal_rank_and_fractional_boundary():
    losses = [4., 4., 10., 10., 10.]
    weights = [1., 3., 1., 2., 3.]
    # q=.4 means all first two atoms exactly meet the CDF threshold; VaR
    # must not jump from 4 to 10 and the ES should be entirely the 10 tail.
    bounds = loss_risk_bounds(losses, losses, confidence=.4, weights=weights)
    assert bounds.var_lower == bounds.var_upper == 4.
    assert bounds.expected_shortfall_lower == bounds.expected_shortfall_upper == 10.


def test_exact_weighted_tail_arithmetic_handles_huge_signed_losses_and_weights():
    losses = [-1.7976931348623157e308, 1.7976931348623157e308, 13.]
    weights = [1e308, 1e308, 1e-308]
    for confidence in (.1, .5, .999):
        bounds = loss_risk_bounds(losses, losses, confidence=confidence, weights=weights)
        expected = exact_reference(losses, confidence, weights)
        assert (bounds.var_lower, bounds.expected_shortfall_lower) == expected


def test_refinement_ignores_definitely_irrelevant_and_zero_weight_losses():
    ids = _ids(6)
    truth = [-20., -15., -1., 3., 8., 1e9]
    lo = [-100., -100., -2., 2., 7., -1e9]
    hi = [-10., -9., 0., 4., 9., 1e10]
    weights = [1, 1, 1, 1, 1, 0]
    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, lo, hi, callback, confidence=.6, weights=weights,
        assurance="guaranteed", batch_size=1,
    )
    _assert_exact(result, truth, .6, weights)
    _assert_nested(result, lo, hi)
    assert result.is_certified and not result.full_exact_reference
    assert result.certification == "caller_guaranteed_intervals"
    assert result.stop_reason == "tolerances_met"
    assert result.reprice_count == 3
    assert set(calls) == set(ids[2:5])
    assert result.positive_weight_count == 5
    assert tuple(result.final_lower[i] for i in (0, 1, 5)) == (-100., -100., -1e9)


def test_var_only_can_refine_without_repricing_known_exact_tail():
    ids = _ids(4)
    truth = [0., 2., 3., 100.]
    lo = [-9., 1., 2.5, 100.]
    hi = [-1., 2.5, 4., 100.]
    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, lo, hi, callback, confidence=.75, assurance="guaranteed",
        batch_size=1,
    )
    _assert_exact(result, truth, .75)
    assert calls == [ids[2]]
    assert result.bounds.expected_shortfall_lower == 100.
    assert result.bounds.var_lower == 3.


def test_es_uses_strict_worst_tail_cutoff_at_exact_left_rank_boundary():
    ids = _ids(10)
    truth = [-20.] * 8 + [0., 100.5]
    lo = [-30.] * 8 + [0., 100.]
    hi = [20.] * 8 + [0., 101.]
    callback, calls = _lookup(ids, truth)
    # VaR is already within 20 units; ES tail is just the worst atom.
    result = refine_tail_risk(
        ids, lo, hi, callback, confidence=.9, assurance="guaranteed",
        var_tolerance=20., es_tolerance=0., batch_size=1,
    )
    assert result.bounds.var_lower == 0.
    assert result.bounds.var_upper == 20.
    assert result.trace[0].bounds.tail_cutoff_lower == 100.
    assert result.bounds.expected_shortfall_lower == 100.5
    assert result.bounds.expected_shortfall_upper == 100.5
    assert calls == [ids[-1]]


def test_tolerances_and_hard_budget_are_explicit_and_input_is_immutable():
    ids = _ids(100)
    truth = np.linspace(-2., 5., len(ids))
    lo, hi = truth - .01, truth + .01
    original_lo, original_hi = lo.copy(), hi.copy()
    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, lo, hi, callback, confidence=.99, assurance="guaranteed",
        var_tolerance=.03, es_tolerance=.03,
    )
    assert result.tolerances_met and result.reprice_count == 0 and not calls
    assert result.stop_reason == "tolerances_met"
    limited = refine_tail_risk(
        ids, lo, hi, callback, confidence=.95, assurance="guaranteed",
        max_reprices=1, batch_size=50,
    )
    assert limited.stop_reason == "budget_exhausted" and limited.reprice_count == 1
    assert limited.is_certified and not limited.tolerances_met
    rank, es = exact_reference(truth, .95)
    assert limited.bounds.var_lower <= rank <= limited.bounds.var_upper
    assert limited.bounds.expected_shortfall_lower <= es <= limited.bounds.expected_shortfall_upper
    np.testing.assert_array_equal(lo, original_lo)
    np.testing.assert_array_equal(hi, original_hi)


def test_hard_contradictions_fail_closed_and_statistical_contradictions_are_receipted():
    ids = _ids(3)
    lo, hi = [-100., -1., 0.], [-90., 1., 3.]
    truth = [1000., 0., 50.]  # concealed actual high loss in apparently safe interval
    callback, _ = _lookup(ids, truth)
    with pytest.raises(LossIntervalContradiction) as excinfo:
        refine_tail_risk(ids, lo, hi, callback, confidence=.5, assurance="guaranteed")
    assert excinfo.value.scenario_id == ids[2]
    assert excinfo.value.exact == 50.

    callback, calls = _lookup(ids, truth)
    full = refine_tail_risk(
        ids, lo, hi, callback, confidence=.5, assurance="statistical",
        batch_size=1,
    )
    assert full.full_exact_reference and full.is_certified
    assert full.stop_reason == "full_exact_reference"
    assert full.certification == "full_exact_weighted_reference"
    assert set(calls) == set(ids)
    assert set(full.contradicted_ids) == {ids[0], ids[2]}
    assert any(step.mode == "statistical_full_reference" for step in full.trace)
    _assert_exact(full, truth, .5)

    callback, calls = _lookup(ids, truth)
    approximate = refine_tail_risk(
        ids, lo, hi, callback, confidence=.5, assurance="statistical",
        statistical_fallback=False, batch_size=1,
    )
    assert ids[0] not in calls
    assert not approximate.is_certified
    assert approximate.certification == "statistical_estimate_only"
    # Demonstrate why a proxy tail certificate is unsafe: the actual largest
    # loss was wholly below the estimated lower VaR.
    assert exact_reference(truth, .5)[1] > approximate.bounds.expected_shortfall_upper


def test_zero_width_estimates_are_not_actual_exact_and_budget_can_block_fallback():
    ids = _ids(5)
    estimates = np.arange(5.)
    truth = [100., 1., 2., 3., -30.]
    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, estimates, estimates, callback, confidence=.8, assurance="statistical",
        max_reprices=2, batch_size=10,
    )
    assert result.reprice_count == 2 and result.stop_reason == "budget_exhausted"
    assert not result.is_certified and not result.full_exact_reference
    assert result.certification == "statistical_estimate_only"
    assert len(result.exact_losses) == 2
    assert ids[0] in result.contradicted_ids

    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, estimates, estimates, callback, confidence=.8, assurance="statistical",
        statistical_fallback=False,
    )
    assert result.reprice_count == 0 and result.tolerances_met and not calls
    assert not result.is_certified


def test_supplied_exact_rows_and_zero_weight_support_do_not_consume_budget():
    ids = _ids(4)
    truth = [100., -1., 3., 2.]
    callback, calls = _lookup(ids, truth)
    result = refine_tail_risk(
        ids, [-200., -4., 0., 1.], [200., 4., 4., 2.],
        callback, confidence=.75, weights=[0., 1., 1., 1.],
        assurance="statistical", exact_losses={ids[1]: -1., ids[2]: 3.},
        max_reprices=1,
    )
    assert calls == [ids[3]]
    assert result.is_certified and result.full_exact_reference
    assert result.positive_weight_count == 3
    assert result.reprice_count == 1
    assert dict(result.exact_losses) == {ids[1]: -1., ids[2]: 3., ids[3]: 2.}
    _assert_exact(result, truth, .75, [0, 1, 1, 1])


@pytest.mark.parametrize("bad_callback", [
    lambda _batch: [],
    lambda _batch: [np.nan],
    lambda _batch: ["1"],
    lambda _batch: [1, 2, 3, 4],
    lambda _batch: {"not-aligned": 1},
])
def test_callback_invalid_results_fail_closed(bad_callback):
    ids = _ids(2)
    with pytest.raises(ExactRepriceError) as excinfo:
        refine_tail_risk(
            ids, [0., 1.], [2., 3.], bad_callback, confidence=.75,
            assurance="guaranteed", batch_size=1,
        )
    assert len(excinfo.value.scenario_ids) == 1


def test_callback_exception_is_preserved_and_no_silent_retry():
    calls = []

    def callback(batch):
        calls.append(batch)
        raise OSError("valuation unavailable")

    with pytest.raises(ExactRepriceError) as excinfo:
        refine_tail_risk(
            _ids(2), [0., 1.], [2., 3.], callback,
            confidence=.75, assurance="guaranteed",
        )
    assert len(calls) == 1
    assert isinstance(excinfo.value.__cause__, OSError)


@pytest.mark.parametrize("lower, upper, weights, confidence", [
    ([], [], None, .9),
    ([0., 1.], [2.], None, .9),
    ([0., 1.], [2., 0.], None, .9),
    ([0., np.nan], [2., 3.], None, .9),
    ([0., 1.], [2., np.inf], None, .9),
    ([[0., 1.]], [[2., 3.]], None, .9),
    ([False, True], [2., 3.], None, .9),
    ([0., 1.], [2., 3.], [0., 0.], .9),
    ([0., 1.], [2., 3.], [-1., 1.], .9),
    ([0., 1.], [2., 3.], [np.inf, 1.], .9),
    ([0., 1.], [2., 3.], [1.], .9),
    ([0., 1.], [2., 3.], None, 0),
    ([0., 1.], [2., 3.], None, 1),
    ([0., 1.], [2., 3.], None, True),
])
def test_invalid_interval_mass_or_confidence_rejected(lower, upper, weights, confidence):
    with pytest.raises(ValueError):
        loss_risk_bounds(lower, upper, confidence=confidence, weights=weights)


def test_invalid_control_and_exact_receipt_inputs_rejected():
    ids = _ids(2)
    for kwargs in (
        {"batch_size": 0}, {"batch_size": True}, {"max_reprices": -1},
        {"max_reprices": True}, {"var_tolerance": -1}, {"es_tolerance": np.inf},
        {"statistical_fallback": "yes"}, {"exact_losses": {ids[0]: np.nan}},
        {"exact_losses": {"missing": 0.}},
    ):
        with pytest.raises(ValueError):
            refine_tail_risk(
                ids, [0., 1.], [2., 3.], lambda _: [0.],
                assurance="guaranteed", **kwargs,
            )
    with pytest.raises(ValueError, match="scenario IDs"):
        refine_tail_risk(
            (ids[0], ids[0]), [0., 1.], [2., 3.], lambda _: [0.],
            assurance="guaranteed",
        )
    with pytest.raises(ValueError, match="assurance"):
        refine_tail_risk(
            ids, [0., 1.], [2., 3.], lambda _: [0.],
            assurance="proxy",
        )
    with pytest.raises(LossIntervalContradiction):
        refine_tail_risk(
            ids, [0., 1.], [2., 3.], lambda _: [0.],
            assurance="guaranteed", exact_losses={ids[0]: -1.},
        )


def test_random_weighted_bounds_and_refinement_monte_carlo_properties():
    rng = np.random.default_rng(1939)
    for n in (2, 3, 5, 11, 35):
        for confidence in (.13, .5, .81, .99):
            for _ in range(5):
                # Repeated signed loss levels exercise tie and fractional atoms.
                truth = rng.integers(-12, 15, size=n).astype(float)
                lower = truth - rng.integers(0, 6, size=n)
                upper = truth + rng.integers(0, 6, size=n)
                weights = rng.integers(0, 7, size=n).astype(float)
                weights[0] = 1.
                bounds = loss_risk_bounds(lower, upper, confidence=confidence, weights=weights)
                expected = exact_reference(truth, confidence, weights)
                assert bounds.var_lower <= expected[0] <= bounds.var_upper
                assert bounds.expected_shortfall_lower - 1e-12 <= expected[1]
                assert expected[1] <= bounds.expected_shortfall_upper + 1e-12
                ids = _ids(n)
                callback, calls = _lookup(ids, truth)
                result = refine_tail_risk(
                    ids, lower, upper, callback, confidence=confidence,
                    weights=weights, assurance="guaranteed", batch_size=3,
                )
                _assert_exact(result, truth, confidence, weights)
                _assert_nested(result, lower, upper)
                assert not any(weights[ids.index(key)] == 0 for key in calls)


@pytest.mark.parametrize("confidence", [.99, .999])
def test_seeded_10k_hard_interval_selective_reprice_matches_full_reference(confidence):
    rng = np.random.default_rng(2077)
    size = 10_000
    # Synthetic losses, including gains, not a speed or economic proof.
    true_losses = rng.normal(0, 150, size=size)
    # Known constructed error bound; this is intentionally not a fitted
    # statistical residual confidence interval.
    center = true_losses + rng.uniform(-4., 4., size=size)
    lower, upper = center - 4., center + 4.
    ids = _ids(size)
    callback, calls = _lookup(ids, true_losses)
    result = refine_tail_risk(
        ids, lower, upper, callback, confidence=confidence,
        assurance="guaranteed", batch_size=16,
    )
    _assert_exact(result, true_losses, confidence)
    _assert_nested(result, lower, upper)
    assert 0 < result.reprice_count < 0.05 * size
    assert len(calls) == result.reprice_count
    assert result.is_certified and not result.full_exact_reference
    assert result.tolerances_met


@pytest.mark.parametrize("masked_result", [
    np.ma.array([2.], mask=True),
    np.ma.array([2.], mask=False),
    [np.ma.masked],
    [np.ma.array(2., mask=False)],
])
def test_masked_callback_never_collapses_an_interval(masked_result):
    # Exercise both certified rank selection and funded statistical fallback.
    for assurance in ("guaranteed", "statistical"):
        known_inputs = [0., 1.]
        calls = []

        def callback(batch):
            calls.append(batch)
            return masked_result

        with pytest.raises(ExactRepriceError, match="masked") as excinfo:
            refine_tail_risk(_ids(2), known_inputs, [2., 3.], callback, confidence=.75,
                             assurance=assurance, batch_size=1)
        assert excinfo.value.scenario_ids == calls[0]
        assert len(calls) == 1
        assert known_inputs == [0., 1.]


def test_masked_ids_and_preknown_losses_are_invalid_before_callback():
    ids = _ids(2)
    callback = lambda _: pytest.fail("invalid inputs must fail before repricing")
    with pytest.raises(ValueError, match="scenario IDs"):
        refine_tail_risk(np.ma.array(ids, mask=False), [0., 1.], [2., 3.], callback,
                         assurance="guaranteed")
    with pytest.raises(ValueError, match="masked"):
        refine_tail_risk(ids, [0., 1.], [2., 3.], callback,
                         assurance="guaranteed", exact_losses={ids[0]: np.ma.array(1., mask=True)})


def test_tail_bounds_direct_constructor_rejects_boolean_and_masked_values():
    from ingot.market_risk.rank_refinement import TailRiskBounds

    from dataclasses import replace

    bounds = TailRiskBounds(.99, 1., 2., 3., 4., 2., 3.)
    for valid_field in ("var_lower", "var_upper", "expected_shortfall_lower",
                        "expected_shortfall_upper", "tail_cutoff_lower", "tail_cutoff_upper"):
        for invalid in (True, np.bool_(True), np.ma.array(2., mask=True)):
            with pytest.raises(ValueError):
                replace(bounds, **{valid_field: invalid})
    with pytest.raises(ValueError):
        replace(bounds, confidence=True)


def test_refinement_receipt_owns_immutable_source_and_callback_data():
    from dataclasses import FrozenInstanceError

    ids = list(_ids(2))
    original_ids = tuple(ids)
    lo, hi = np.array([0., 1.]), np.array([2., 3.])
    returned = np.array([1., 2.])
    weights = [1., 2.]
    result = refine_tail_risk(ids, lo, hi, lambda _: returned, weights=weights,
                              confidence=.75, assurance="statistical", batch_size=2)
    ids[0] = "replacement"
    lo[:] = hi[:] = returned[:] = 100.
    weights[:] = [100., 0.]
    assert result.scenario_ids == original_ids
    assert result.exact_losses == tuple(zip(original_ids, (1., 2.), strict=True))
    assert result.final_lower == result.final_upper == (1., 2.)
    assert result.trace[-1].repriced_ids == original_ids
    assert result.trace[-1].callback_batch_sizes == (2,)
    with pytest.raises(FrozenInstanceError):
        result.certification = "caller_guaranteed_intervals"


def test_full_budget_statistical_fallback_prices_100k_in_bounded_slabs_and_sorts_once(monkeypatch):
    from ingot.market_risk.empirical_tail import EmpiricalWeights
    from ingot.market_risk.exact_reference import weighted_var_es

    rng = np.random.default_rng(857)
    n = 100_000
    ids = _ids(n)
    truth = rng.normal(0., 50., size=n)
    estimates = truth + rng.normal(0., 4., size=n)
    lower, upper = estimates - 2., estimates + 2.
    weights = rng.uniform(.01, 10., size=n)
    weights[::100] = 0.
    known = {ids[1]: float(truth[1])}
    oracle = weighted_var_es(truth, weights, .999)
    expected_ids = tuple(key for key, weight in zip(ids, weights, strict=True) if weight and key not in known)
    expected_contradictions = {ids[i] for i in np.flatnonzero(
        ((truth < lower) | (truth > upper)) & (weights > 0))}
    lookup = dict(zip(ids, truth, strict=True))
    calls = []
    sort_calls = []
    ordered = EmpiricalWeights.ordered

    def callback(batch):
        calls.append(batch)
        return [lookup[key] for key in batch]

    def counted_ordered(self, losses):
        sort_calls.append(self.size)
        return ordered(self, losses)

    monkeypatch.setattr(EmpiricalWeights, "ordered", counted_ordered)
    result = refine_tail_risk(
        ids, lower, upper, callback, weights=weights, confidence=.999,
        assurance="statistical", exact_losses=known, batch_size=32,
        max_reprices=len(expected_ids),
    )
    # Two initial endpoint sorts, then just one full-reference reducer.
    # Do not rerank all 100k scenarios once per 32-row pricing slab.
    assert sort_calls == [n, n, n]
    assert result.full_exact_reference and result.is_certified
    assert result.stop_reason == "full_exact_reference"
    assert result.reprice_count == len(expected_ids)
    assert result.repriced_ids == expected_ids
    assert tuple(key for batch in calls for key in batch) == expected_ids
    assert 1 <= min(map(len, calls)) <= max(map(len, calls)) <= 32
    assert result.bounds.var_lower == result.bounds.var_upper == oracle.var
    assert result.bounds.expected_shortfall_lower == result.bounds.expected_shortfall_upper == oracle.expected_shortfall
    assert set(result.contradicted_ids) == expected_contradictions
    assert len(result.trace) == 2
    bulk = result.trace[-1]
    assert bulk.mode == "statistical_full_reference"
    assert bulk.repriced_ids == result.repriced_ids
    assert bulk.callback_batch_sizes == tuple(map(len, calls))
    assert set(result.trace[0].contradicted_ids) | set(bulk.contradicted_ids) == expected_contradictions


def test_limited_statistical_budget_preserves_tail_priority_and_uncertified_status():
    ids = _ids(3)
    callback, calls = _lookup(ids, [100., 2., 20.])
    result = refine_tail_risk(ids, [-50., 1., 10.], [-40., 3., 30.], callback,
                              confidence=.9, assurance="statistical", max_reprices=1,
                              batch_size=1)
    assert calls == [ids[-1]]  # not the first apparently safe proxy row
    assert result.stop_reason == "budget_exhausted"
    assert not result.is_certified
    assert result.trace[-1].callback_batch_sizes == (1,)
