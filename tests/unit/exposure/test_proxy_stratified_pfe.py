from dataclasses import replace
from datetime import date
from fractions import Fraction
from itertools import combinations
from math import ceil, sqrt

import numpy as np
import pytest

from ingot.exposure.pfe import native_pfe_order_statistic
from ingot.exposure.proxy_stratification import (
    ExposurePoint, delta_proxy_scores, prepare_proxy_stratification,
)
from ingot.exposure.proxy_stratified import (
    ExactPfeSample, ProxyStratifiedPfeRequest, estimate_proxy_stratified_pfe,
    select_proxy_strata,
)
from ingot.scenario_identity import ScenarioIdentity


def _point(size, *, closeout=False, basis="raw", path_ids=None):
    point = ExposurePoint(
        identity=ScenarioIdentity(
            "synthetic-equal-pool", "GBP", "GBP", "risk_neutral",
            date(2024, 1, 2), "ACT/365F",
            tuple(range(size)) if path_ids is None else tuple(path_ids),
        ),
        netting_set="legal-net-B",
        observation_date=date(2025, 1, 2),
        closeout_date=date(2025, 1, 16) if closeout else None,
        exposure_definition="closeout-minus-frozen-collateral" if closeout else "signed-net-mark",
        value_basis=basis,
    )
    return point


def _estimate(plan, marks, budget, *, seed=621, confidence=.99):
    by_id = dict(zip(plan.point.identity.path_ids, marks, strict=True))
    calls = []

    def exact(point, ids):
        calls.append((point, ids))
        return ExactPfeSample(point, ids, [by_id[i] for i in ids])

    request = ProxyStratifiedPfeRequest(plan, budget, seed, confidence)
    receipt = estimate_proxy_stratified_pfe(request, evaluate_exact=exact)
    assert calls == [(plan.point, receipt.selected_ids)]
    return receipt


def test_rank_ties_and_small_population_empty_cut_buckets_are_deterministic():
    point = _point(5, path_ids=("z", "a", 7, "b", 2))
    plan = prepare_proxy_stratification(
        point=point, proxy_id="tie", proxy_scores=[0, 0, 0, 0, 0],
        stratum_cuts=(.05, .1, .40, .41, .99),
    )
    # No path-ID sorting: tied ranks retain original path ordering.
    assert [s.positions for s in plan.strata] == [(0, 1), (2, 3), (4,)]
    assert [s.label for s in plan.strata] == ["ranks:0:2", "ranks:2:4", "ranks:4:5"]
    result = _estimate(plan, [3, -3, 8, -7, 10], 3)
    assert result.exact_count == 3
    assert result.selected_ids[-1] == 2
    assert result.pfe == 10
    assert sum(result.probability_weights) == 1
    # All non-census singletons have unknown design variance.
    assert result.cdf_at(5).standard_error is None


def test_equal_count_capped_allocation_redistributes_and_preserves_exact_mass():
    plan = prepare_proxy_stratification(
        point=_point(23), proxy_id="fixed", stratum_labels=["a"]*20+["b"]+["c"]*2,
    )
    result = _estimate(plan, np.arange(23), 10, confidence=.9)
    assert [s.population_count for s in result.selections] == [20, 1, 2]
    assert [s.sample_count for s in result.selections] == [7, 1, 2]
    assert len(set(result.selected_ids)) == 10
    weights = result.probability_weights
    assert weights[:7] == (Fraction(20, 23*7),)*7
    assert weights[7:] == (Fraction(1, 23),)*3
    assert sum(weights) == 1
    assert result.cdf_at(19).estimate == float(Fraction(20, 23))
    assert result.cdf_at(19).standard_error == 0.
    assert result.cdf_at(100).estimate == 1.



def test_water_fill_redistributes_before_assigning_ordered_remainder():
    # Initial remainder allocation in the old algorithm produced (1,2,3,1)
    # even though a capped common level of two is feasible.
    plan = prepare_proxy_stratification(
        point=_point(9), proxy_id="fixed", stratum_labels=["a"]+["b"]*2+["c"]*4+["d"]*2,
    )
    result = _estimate(plan, np.arange(9), 7)
    assert [s.sample_count for s in result.selections] == [1, 2, 2, 2]
    assert sum(result.probability_weights) == 1

    # Declared stratum order breaks only truly residual ties once the
    # common capped level is established.
    result = _estimate(plan, np.arange(9), 6)
    assert [s.sample_count for s in result.selections] == [1, 2, 2, 1]

    # Actual recorded benchmark budgets are all common levels; no
    # revised membership or measured result is needed for these cases.
    pilot = prepare_proxy_stratification(
        point=_point(50_000), proxy_id="rank", proxy_scores=np.arange(50_000),
    )
    for budget in (100,250,500):
        selection = select_proxy_strata(ProxyStratifiedPfeRequest(pilot,budget,9000))
        assert [s.sample_count for s in selection] == [budget//5]*5

def test_weighted_left_inverse_exact_probability_and_native_rank_are_distinct():
    plan = prepare_proxy_stratification(
        point=_point(5), proxy_id="rank", proxy_scores=[0, 1, 2, 3, 4], stratum_cuts=(.6,),
    )
    result = _estimate(plan, [1, 2, 3, 100, 101], 5, confidence=.6)
    assert result.is_census
    assert result.pfe == 3
    # Full census still uses the left inverse CDF; demonstrate the
    # intentional difference from ORE's nearest rank at a half-mass cut.
    larger = prepare_proxy_stratification(
        point=_point(10), proxy_id="rank", proxy_scores=np.arange(10), stratum_cuts=(.8,),
    )
    census = _estimate(larger, np.arange(10), 10, confidence=.8)
    assert census.pfe == 7
    # nearest rank floor(.8*9+.5)=7 also coincides; q=.5 -> floor(4.5+.5)=5.
    census = _estimate(larger, np.arange(10), 10, confidence=.5)
    assert census.pfe == 4
    assert native_pfe_order_statistic(np.arange(10), .5) == 5
    assert census.quantile_convention == "weighted_left_empirical_cdf"


def test_unequal_stratum_probability_boundary_is_not_moved_by_float_roundoff():
    plan = prepare_proxy_stratification(
        point=_point(100), proxy_id="strata", stratum_labels=["base"]*90+["tail"]*10,
    )
    result = _estimate(plan, [2]*90+[1000]*10, 14, confidence=.9)
    assert [s.sample_count for s in result.selections] == [7, 7]
    assert result.probability_weights[0] == Fraction(9, 70)
    assert result.pfe == 2
    assert result.cdf_at(2).estimate == .9
    assert result.cdf_at(1).estimate == 0.
    assert _estimate(plan, [2]*90+[1000]*10, 14, confidence=.9000000000001).pfe == 1000


def test_only_exact_net_marks_enter_cdf_and_negative_marks_are_clipped_once():
    point = _point(6, closeout=True, basis="numeraire_deflated")
    plan = prepare_proxy_stratification(
        point=point, proxy_id="arbitrarily-bad-proxy", proxy_scores=[900, -8, 5, 9, 99, 3],
        stratum_cuts=(.5,),
    )
    marks = [-5, -3, -1, -0.0, 0.0, 7]
    result = _estimate(plan, marks, 6, confidence=.8)
    assert result.pfe == 0.
    assert result.cdf_at(-.1).estimate == 0.
    assert result.cdf_at(0).estimate == 5/6
    assert result.cdf_at(0).standard_error == 0.
    assert result.exact_sample.point.closeout_date == date(2025, 1, 16)
    assert result.exact_sample.point.value_basis == "numeraire_deflated"
    assert result.exact_sample.point.currency == "GBP"
    actual = dict(zip(result.selected_ids, result.exact_sample.signed_marks, strict=True))
    assert actual == dict(enumerate(marks))
    assert _estimate(plan, [-10]*6, 6).pfe == 0.


def test_receipts_bind_source_scope_seed_order_and_are_immutable():
    point = _point(20)
    scores = np.arange(20, dtype=float)
    plan = prepare_proxy_stratification(
        point=point, proxy_id="frozen", proxy_scores=scores, stratum_cuts=(.5,),
    )
    digest = plan.digest
    scores[:] = -1.
    view = plan.proxy_scores.array
    with pytest.raises(ValueError):
        view[0] = 200.
    view.dtype = np.uint64
    assert plan.proxy_scores.array.dtype == np.float64
    assert plan.proxy_scores.array.shape == (20,)
    assert plan.digest == digest
    assert replace(plan, proxy_scores=np.zeros(20)).digest != digest
    assert replace(plan, point=replace(point, netting_set="another")).digest != digest
    same = _estimate(plan, np.arange(20), 8, seed=19)
    again = _estimate(plan, np.arange(20), 8, seed=19)
    changed = _estimate(plan, np.arange(20), 8, seed=20)
    assert same.selected_ids == again.selected_ids
    assert same.digest == again.digest
    assert same.selected_ids != changed.selected_ids
    assert same.digest != changed.digest
    with pytest.raises(ValueError, match="seeded"):
        replace(same, request=replace(same.request, seed=20))
    with pytest.raises(ValueError, match="identity"):
        replace(same, exact_sample=replace(same.exact_sample, point=replace(point, netting_set="wrong")))
    assert same.exact_sample.signed_marks.array.shape == (8,)
    with pytest.raises(ValueError):
        same.exact_sample.signed_marks.array[0] = 200.
    changed_exposures = same.exposures
    changed_exposures[0] = 1e10
    assert same.pfe == again.pfe
    assert np.max(same.exposures) < 20


@pytest.mark.parametrize("mismatch", ["scope", "closeout", "basis", "path_order", "ids", "run"])
def test_callback_mismatches_fail_closed(mismatch):
    point = _point(6, closeout=True)
    plan = prepare_proxy_stratification(
        point=point, proxy_id="fixed", proxy_scores=np.arange(6), stratum_cuts=(.5,),
    )
    request = ProxyStratifiedPfeRequest(plan, 4, 21)

    def bad(p, ids):
        if mismatch == "scope":
            p = replace(p, netting_set="another")
        elif mismatch == "closeout":
            p = replace(p, closeout_date=None)
        elif mismatch == "basis":
            p = replace(p, value_basis="numeraire_deflated")
        elif mismatch == "run":
            p = replace(p, identity=replace(p.identity, run_id="another"))
        elif mismatch == "path_order":
            ids = ids[::-1]
        elif mismatch == "ids":
            ids = (*ids[:-1], "new")
        return ExactPfeSample(p, ids, np.zeros(len(ids)))

    with pytest.raises(ValueError, match="identity"):
        estimate_proxy_stratified_pfe(request, evaluate_exact=bad)


def test_fixed_threshold_finite_population_cdf_variance_matches_design_formula():
    plan = prepare_proxy_stratification(
        point=_point(12), proxy_id="strata", stratum_labels=["a"]*8+["b"]*4,
    )
    request = ProxyStratifiedPfeRequest(plan, 6, 3, .9)
    picks = select_proxy_strata(request)
    # Construct a population with selected indicators [1, 1, 0] and
    # [1, 0, 0] in the two strata.
    good = set(picks[0].path_ids[:2]) | {picks[1].path_ids[0]}
    marks = [0 if i in good else 10 for i in range(12)]
    receipt = _estimate(plan, marks, 6, seed=3, confidence=.9)
    result = receipt.cdf_at(1)
    expected = Fraction(8, 12)*Fraction(2, 3) + Fraction(4, 12)*Fraction(1, 3)
    variance = (8/12)**2*(1-3/8)*(2/3)*(1/3)/2 + (4/12)**2*(1-3/4)*(1/3)*(2/3)/2
    assert result.estimate == float(expected)
    assert result.standard_error == pytest.approx(sqrt(variance), abs=1e-15)


def test_seeded_cdf_sampling_unbiased_in_mean_even_with_uninformative_strata():
    # Enumerate the exact sampling design independently, then compare the
    # distribution of actual seeded estimates and mean estimated variance.
    labels = ["a"]*6 + ["b"]*4
    marks = np.asarray([0, 10, 10, 0, 0, 10, 10, 0, 10, 10], float)
    plan = prepare_proxy_stratification(point=_point(10), proxy_id="labels", stratum_labels=labels)
    reference_cdf = np.mean(marks <= 0.)
    possibilities = []
    for a in combinations(range(6), 2):
        for b in combinations(range(6, 10), 2):
            possibilities.append(.6*np.mean(marks[list(a)] <= 0.) + .4*np.mean(marks[list(b)] <= 0.))
    assert np.mean(possibilities) == pytest.approx(reference_cdf, abs=1e-15)
    estimates, variances = [], []
    for seed in range(800):
        cdf = _estimate(plan, marks, 4, seed=seed).cdf_at(0.)
        estimates.append(cdf.estimate)
        variances.append(cdf.standard_error**2)
    assert np.mean(estimates) == pytest.approx(reference_cdf, abs=.02)
    assert np.var(estimates) == pytest.approx(np.var(possibilities), rel=.15)
    assert np.mean(variances) == pytest.approx(np.var(possibilities), rel=.10)


def test_census_independent_reference_many_confidences_unsorted_ties():
    point = _point(17)
    marks = np.array([0, -5, 3, 4, -3, 1, 7, 8, 1, -9, 11, 0, 5, 6, -7, 15, 20], float)
    plan = prepare_proxy_stratification(
        point=point, proxy_id="inverse", proxy_scores=-marks,
    )
    order = np.sort(np.maximum(marks, 0.))
    for q in [.1, .5, .8, .9, .95, .99]:
        result = _estimate(plan, marks, 17, confidence=q)
        assert result.pfe == order[ceil(Fraction(str(q))*17)-1]
        assert all(w == Fraction(1, 17) for w in result.probability_weights)
        assert result.cdf_at(result.pfe).standard_error == 0.


@pytest.mark.parametrize(
    "scores", [[1, 2], [1, 2, float("nan")], [1, 2, float("inf")],
               [1, True, 2], [1, 2, 3j], [1, 2, "3"], np.array([[1,2,3]]),
               np.ma.array([1,2,3],mask=[False,True,False]),
               [1, np.ma.array(2, mask=False), 3]],
)
def test_invalid_proxy_arrays_rejected(scores):
    with pytest.raises(ValueError):
        prepare_proxy_stratification(point=_point(3), proxy_id="x", proxy_scores=scores)


@pytest.mark.parametrize("kwargs", [
    {}, {"proxy_scores": [1,2,3], "stratum_labels": ["a"]*3},
    {"stratum_labels": ["a"]}, {"stratum_labels": ["a","", "b"]},
    {"stratum_labels": ["a"]*3, "stratum_cuts": (.5,)},
    {"proxy_scores": [1,2,3], "stratum_cuts": (.6,.5)},
    {"proxy_scores": [1,2,3], "stratum_cuts": (.5,.5)},
    {"proxy_scores": [1,2,3], "stratum_cuts": (0.,)},
    {"proxy_scores": [1,2,3], "stratum_cuts": (True,)},
    {"proxy_scores": [1,2,3], "nominal_weighting": "importance"},
])
def test_invalid_partition_controls_rejected(kwargs):
    with pytest.raises(ValueError):
        prepare_proxy_stratification(point=_point(3), proxy_id="x", **kwargs)


@pytest.mark.parametrize("budget,seed,confidence", [
    (1, 1, .99), (5, 1, .99), (True, 1, .99), (2, -1, .99), (2, True, .99),
    (2, 1, 0), (2, 1, 1), (2, 1, np.nan), (2, 1, True),
])
def test_invalid_request_rejected_before_exact_callback(budget, seed, confidence):
    plan = prepare_proxy_stratification(
        point=_point(4), proxy_id="x", proxy_scores=np.arange(4), stratum_cuts=(.5,),
    )
    with pytest.raises(ValueError):
        ProxyStratifiedPfeRequest(plan, budget, seed, confidence)


def test_callback_invalid_marks_and_duplicate_ids_rejected():
    point = _point(3)
    for marks in ([3, np.nan, 0], [1, 2], [1, True, 3],
                  np.ma.array([1,2,3], mask=True), [1,np.ma.array(2),3]):
        with pytest.raises(ValueError):
            ExactPfeSample(point, (0,1,2), marks)
    with pytest.raises(ValueError):
        ExactPfeSample(point, (0,1,1), [1,2,3])


def test_frozen_and_dynamic_closeout_delta_proxy_vectorized_units():
    moves = np.array([[2., -3.], [-4., 6.], [1., 3.]])
    deltas = np.array([1.5, -.5])
    base = 3.
    frozen = delta_proxy_scores(factor_moves=moves, deltas=deltas, reference_mark=base)
    assert np.array_equal(frozen, np.array([7.5,-6,3]))
    dynamic = delta_proxy_scores(
        factor_moves=moves, deltas=np.array([[2.,1.],[.5,1.],[-1.,-.5]]),
        reference_mark=np.array([2.,0.,-1.]), positive_part=True,
    )
    assert np.array_equal(dynamic, np.array([3.,4.,0.]))
    with pytest.raises(ValueError):
        delta_proxy_scores(factor_moves=moves, deltas=np.ones((2,2)))
    with pytest.raises(ValueError):
        delta_proxy_scores(factor_moves=moves, deltas=deltas, reference_mark=np.ones((3,1)))
    with pytest.raises(ValueError):
        delta_proxy_scores(factor_moves=[[1e308]], deltas=[1e308])
    with pytest.raises(ValueError):
        delta_proxy_scores(factor_moves=np.ma.array(moves, mask=True), deltas=deltas)


def test_point_date_and_basis_guard():
    point = _point(2)
    with pytest.raises(ValueError):
        replace(point, observation_date=date(2023, 1, 1))
    with pytest.raises(ValueError):
        replace(point, closeout_date=date(2024, 1, 1))
    with pytest.raises(ValueError):
        replace(point, value_basis="wrong")


def test_actual_black_closeout_frozen_and_dynamic_proxy_with_independent_ql_reference():
    import QuantLib as ql

    from ingot.products.black_option import black_scalar_value

    point = _point(80, closeout=True)
    rng = np.random.default_rng(251)
    st = 100*np.exp(.2*rng.standard_normal(80))
    su = st*np.exp(.04*rng.standard_normal(80))
    sigma, rate = .25, .02
    t, gap = 1.2, 14/365
    payoff = ql.PlainVanillaPayoff(ql.Option.Call, 105.)

    def calculator(spot, remaining):
        discount = np.exp(-rate*remaining)
        return ql.BlackCalculator(payoff, float(spot/discount), sigma*sqrt(remaining), discount)

    def ingot_value(spot, remaining):
        discount = np.exp(-rate*remaining)
        return discount*black_scalar_value(float(spot/discount), 105., sigma*sqrt(remaining), True)

    oracle = np.array([
        calculator(u, t-gap).value()-calculator(s, t).value()
        for s,u in zip(st,su,strict=True)
    ])
    # VM frozen at the default mark; no gap interest/cash payments in this
    # deliberately simplified one-option reference.
    for delta in (
        [calculator(100., t).delta(100.)],
        np.array([[calculator(s, t).delta(float(s))] for s in st]),
    ):
        proxy = delta_proxy_scores(
            factor_moves=(su-st)[:,None], deltas=delta, positive_part=True,
        )
        plan = prepare_proxy_stratification(
            point=point, proxy_id="actual-option-delta", proxy_scores=proxy,
        )

        def exact(p, ids):
            return ExactPfeSample(p, ids, [
                ingot_value(su[i],t-gap)-ingot_value(st[i],t) for i in ids
            ])

        for budget in (15,80):
            result = estimate_proxy_stratified_pfe(
                ProxyStratifiedPfeRequest(plan,budget,433,.95), evaluate_exact=exact,
            )
            assert result.exact_count == budget
            assert np.allclose(
                result.exact_sample.signed_marks.array, oracle[list(result.selected_ids)],
                rtol=0, atol=1e-12,
            )
            if budget == len(oracle):
                # Exact finite-sample convention, independently sorted.
                expected = np.sort(np.maximum(oracle,0))[ceil(.95*80)-1]
                assert result.is_census
                assert result.pfe == pytest.approx(expected, abs=1e-12)
