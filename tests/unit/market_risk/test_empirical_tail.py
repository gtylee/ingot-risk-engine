"""Combined wave A/B agreement and shared empirical-distribution receipts."""
import numpy as np
import pytest

from ingot.market_risk.empirical_tail import EmpiricalWeights
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import loss_risk_bounds, refine_tail_risk


def test_reusable_ordered_distribution_cutoff_and_source_order_tail_mass():
    # The exact q threshold reaches loss 4, whereas the fractional ES tail
    # starts at loss 10; zero-weight rows play no role in either statistic.
    losses = [10., 4., 10., 4., 500.]
    weights = [1., 3., 5., 1., 0.]
    mass = EmpiricalWeights.from_weights(len(losses), weights)
    ordered = mass.ordered(losses)
    assert ordered.losses == (4., 4., 10., 10.)
    assert ordered.masses == (3, 1, 1, 5)
    assert ordered.tail(.4).var == 4.
    assert ordered.tail(.4).tail_cutoff == ordered.tail(.4).expected_shortfall == 10.
    assert ordered.tail(.7).tail_cutoff == ordered.tail(.7).var == 10.
    influence = mass.tail_influence(.7)
    np.testing.assert_allclose(influence, (1/3, 1., 1., 1/3, 0.))
    with pytest.raises(ValueError):
        influence.setflags(write=True)


def test_public_exact_and_interval_risk_arithmetic_bitwise_agreement():
    rng = np.random.default_rng(113)
    for count in (2, 3, 5, 100, 1000, 10000):
        for confidence in (.1, .5, .9, .99, .999):
            for _ in range(4):
                losses = rng.normal(size=count)
                weights = rng.uniform(0, 5, size=count)
                weights[rng.uniform(size=count) < .2] = 0
                weights[0] = 1.
                exact = weighted_var_es(losses, weights, confidence)
                bounds = loss_risk_bounds(losses, losses, confidence=confidence, weights=weights)
                assert bounds.var_lower == bounds.var_upper == exact.var
                assert bounds.expected_shortfall_lower == exact.expected_shortfall
                assert bounds.expected_shortfall_upper == exact.expected_shortfall


def test_public_refined_hard_bounds_match_both_weighted_exact_apis():
    rng = np.random.default_rng(8321)
    count = 1000
    values = rng.integers(-10, 20, size=count).astype(float)
    weights = rng.uniform(0, 2, size=count)
    weights[::10] = 0.
    ids = tuple(f"case-{i}" for i in range(count))
    lookup = dict(zip(ids, values, strict=True))
    proxy = values + rng.uniform(-.25, .25, size=count)
    result = refine_tail_risk(
        ids, proxy-.25, proxy+.25,
        lambda batch: [lookup[key] for key in batch],
        confidence=.975, weights=weights, assurance="guaranteed", batch_size=8,
    )
    reference = weighted_var_es(values, weights, .975)
    # The shared arithmetic produces exactly the same rounded results.
    assert result.bounds.var_lower == result.bounds.var_upper == reference.var
    assert result.bounds.expected_shortfall_lower == result.bounds.expected_shortfall_upper == reference.expected_shortfall
    assert result.reprice_count > 0
    assert result.reprice_count < count / 5


@pytest.mark.parametrize("values,weights", [
    ([True, 2.], [1., 1.]),
    ([1., 2.], [True, 2.]),
])
def test_mixed_boolean_input_is_rejected_consistently(values, weights):
    with pytest.raises(ValueError, match="numeric"):
        weighted_var_es(values, weights, .99)
    with pytest.raises(ValueError, match="numeric"):
        loss_risk_bounds(values, values, confidence=.99, weights=weights)


def test_rank_controls_fail_closed_on_extreme_and_padded_input():
    ids = ("first", "second")
    for kwargs in ({"confidence": 10**1000}, {"var_tolerance": 10**1000}):
        with pytest.raises(ValueError):
            refine_tail_risk(ids, [0., 1.], [2., 3.], lambda batch: [1.]*len(batch),
                             assurance="guaranteed", **kwargs)
    with pytest.raises(ValueError, match="scenario IDs"):
        refine_tail_risk((" first ", "second"), [0., 1.], [2., 3.], lambda _: [],
                         assurance="guaranteed")


@pytest.mark.parametrize("masked", [
    np.ma.array([100., 2.], mask=[True, False]),
    np.ma.array([100., 2.], mask=False),
    [np.ma.array(100., mask=True), 2.],
    [np.ma.array(100., mask=False), 2.],
    [np.ma.masked, 2.],
])
def test_masked_losses_and_weights_never_materialize_hidden_observations(masked):
    with pytest.raises(ValueError, match="masked"):
        weighted_var_es(masked, [1., 1.], .99)
    with pytest.raises(ValueError, match="masked"):
        EmpiricalWeights.from_weights(2, masked)
    with pytest.raises(ValueError, match="masked"):
        EmpiricalWeights.from_weights(2).ordered(masked)
    with pytest.raises(ValueError, match="masked"):
        loss_risk_bounds(masked, [100., 2.], confidence=.99)
    with pytest.raises(ValueError, match="masked"):
        loss_risk_bounds([0., 0.], masked, confidence=.99)
    with pytest.raises(ValueError, match="masked"):
        loss_risk_bounds([0., 1.], [2., 3.], weights=masked, confidence=.99)
