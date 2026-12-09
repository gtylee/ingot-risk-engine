"""Weighted distribution reference and full exact callback lifecycle."""
from fractions import Fraction

import numpy as np
import pytest

from ingot.market_risk.exact_reference import (
    run_exact_market_risk, weighted_var_es,
)
from ingot.market_risk.shocks import MarketShockBatch, ShockAxis
from ingot.risk_factors import QuoteKey, RiskFactorDefinition, RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation


def _batch(shocks=(.1, -.3, .2, 0.), weights=(1., 2., 1., 0.)):
    key = RiskFactorKey("PRICE", "instrument")
    definition = RiskFactorDefinition(key, "price", "currency_per_unit", "GBP", "market_price", QuoteKey("price"))
    ids = tuple(f"case:{i}" for i in range(len(shocks)))
    return MarketShockBatch(
        scenario_ids=ids, axes=(ShockAxis(definition, "absolute"),),
        shocks=np.asarray(shocks)[:, None], weights=np.array(weights),
        base_values={key: 1.}, base_id="explicit-base", reporting_currency="GBP", provenance="joint P", measure="P",
    )


def test_positive_downside_sign_explicit_base_and_zero_weight_receipts():
    batch = _batch()
    calls = []
    def exact(levels):
        with pytest.raises(TypeError):
            levels[batch.factor_keys[0]] = 123.
        level = levels[batch.factor_keys[0]]
        calls.append(level)
        return ScenarioValuation(npv=1000.*level, fingerprint=f"rebuilt:{level.hex()}", rebuilt=1, reused=0)
    result = run_exact_market_risk(batch, exact, confidence_levels=(.5, .75, .99))
    assert calls == [1., 1.1, .7, 1.2, 1.]
    assert result.base_id == "explicit-base"
    assert result.reporting_currency == "GBP"
    assert result.batch_digest == batch.digest
    assert result.base.npv == 1000.
    assert result.base.fingerprint == "rebuilt:0x1.0000000000000p+0"
    assert result.scenario_ids == batch.scenario_ids
    np.testing.assert_array_equal(result.weights, batch.weights)
    np.testing.assert_allclose(result.npvs, [1100.,700.,1200.,1000.], atol=1e-12)
    np.testing.assert_allclose(result.losses, [-100.,300.,-200.,0.], atol=1e-12)
    assert result.scenarios[-1].weight == 0 and result.scenarios[-1].valuation == result.base
    assert [r.valuation.rebuilt for r in result.scenarios] == [1] * 4
    assert [r.confidence for r in result.tail_risk] == [.5,.75,.99]
    assert result.tail_risk[0].var == -100.  # upper loss tail is at +300, not −200
    assert result.tail_risk[0].expected_shortfall == 300.
    assert result.tail_risk[1].var == 300.
    assert result.tail_risk[-1].expected_shortfall == 300.
    for arr in (result.npvs, result.losses, result.weights):
        with pytest.raises(ValueError):
            arr.setflags(write=True)


@pytest.mark.parametrize("losses,weights,alpha,var,es", [
    ([1,2,3,4], [1,1,1,1], .5, 2., 3.5),
    ([1,2,3,4], [1,1,1,1], .75, 3., 4.),
    ([1,2,3,4], [1,1,1,1], .625, 3., 11./3),
    ([0,10,20], [7,2,1], .75, 10., 14.),
    ([-10,-2,-2,7], [2,3,4,1], .5, -2., -.2),
    ([-10,-5,-1], [1,1,1], .5, -5., -7./3),
    ([-10,100000,-1], [1,0,1], .5, -10., -1.),
    ([99,-1,5], [0,2,0], .999, -1., -1.),
    ([10,10,10], [1,2,3], .95, 10., 10.),
    ([1e308,1e308], [1e308,1e308], .1, 1e308, 1e308),
    ([-1e308, 1e308], [1e308,1e308], .5, -1e308, 1e308),
])
def test_fractional_tail_mass_and_signed_losses(losses, weights, alpha, var, es):
    result = weighted_var_es(losses, weights, alpha)
    assert result.confidence == alpha
    assert result.var == var
    assert result.expected_shortfall == pytest.approx(es, rel=2e-15, abs=1e-15)


def test_high_confidence_exact_discrete_boundaries_no_epsilon_or_interpolation():
    x = np.arange(1,1001,dtype=float)
    w = np.ones(1000)
    result = weighted_var_es(x, w, .999)
    assert result.var == 999
    assert result.expected_shortfall == 1000
    assert weighted_var_es(x, w, .9991).var == 1000
    assert weighted_var_es(x, w, .9999999999999999).var == 1000

    # Near the exact half-weight boundary, even a subnormal mass on a loss
    # changes the exact weighted rank. Float cumulative sums would lose it.
    tiny = np.nextafter(0., 1.)
    assert weighted_var_es([1.,2.,3.], [1.,tiny,1.], .5).var == 2.
    assert weighted_var_es([1.,2.,3.], [1.,tiny,1.], .5).expected_shortfall == 3.


def _independent_fractional(losses, weights, confidence):
    # Independent discrete CDF-interval integration with exact Fraction
    # arithmetic and no integer-aligned accumulator or rank loop from INGOT.
    q = Fraction(str(confidence))
    pairs = sorted((float(x), Fraction.from_float(float(w))) for x,w in zip(losses,weights) if w > 0)
    total = sum(w for _,w in pairs)
    prev = Fraction(0)
    var = None
    integral = Fraction(0)
    for loss, mass in pairs:
        cdf = prev + mass / total
        if var is None and cdf >= q:
            var = loss
        overlap = max(Fraction(0), cdf-max(prev,q))
        integral += Fraction.from_float(loss) * overlap
        prev = cdf
    return var,float(integral/(1-q))


def test_randomized_nonuniform_weights_and_ties_against_fraction_cdf_integral():
    rng = np.random.default_rng(44)
    for size in (5, 61, 1000):
        losses = rng.integers(-15, 21, size).astype(float)
        weights = rng.lognormal(size=size)
        weights[::5] = 0.
        for alpha in (.013, .5, .99, .999):
            expected = _independent_fractional(losses,weights,alpha)
            order = rng.permutation(size)
            result = weighted_var_es(losses[order],weights[order],alpha)
            assert (result.var, result.expected_shortfall) == expected


@pytest.mark.parametrize("losses,weights,alpha,msg", [
    ([],[],.99,"nonempty"),
    ([1.,np.nan],[1.,1.],.99,"finite"),
    ([True,2.],[1.,1.],.99,"numeric"),
    ([1.,np.inf],[1.,0.],.99,"finite"),
    ([[1.]], [1.],.5,"one-dimensional"),
    ([1.,2.],[1.],.99,"shape"),
    ([1.,2.],[-1.,1.],.99,"nonnegative"),
    ([1.,2.],[0.,0.],.99,"positive"),
    ([1.,2.],[np.inf,1.],.99,"finite"),
    ([1.,2.],[True,False],.99,"numeric"),
    ([1.,2.],[True,1.],.99,"numeric"),
    ([1.,2.],[1.,1.],10**1000,"confidence"),
    ([1.,2.],[1.,1.],0.,"confidence"),
    ([1.,2.],[1.,1.],1.,"confidence"),
    ([1.,2.],[1.,1.],float("nan"),"confidence"),
    ([1.,2.],[1.,1.],True,"confidence"),
])
def test_malformed_loss_distributions_are_rejected(losses,weights,alpha,msg):
    with pytest.raises(ValueError, match=msg):
        weighted_var_es(losses,weights,alpha)


def test_callback_failures_invalid_receipts_and_confidence_validation():
    batch = _batch()
    calls = []
    def price(values):
        calls.append(values)
        if len(calls) == 3:
            raise ArithmeticError("pricing unsupported")
        return ScenarioValuation(npv=1., fingerprint="market")
    for levels in ((),(.99,.99),(1.,)):
        with pytest.raises(ValueError, match="confidence"):
            run_exact_market_risk(batch,price,levels)
    assert not calls
    with pytest.raises(ArithmeticError, match="unsupported"):
        run_exact_market_risk(batch,price)
    assert len(calls) == 3
    with pytest.raises(TypeError, match="ScenarioValuation"):
        run_exact_market_risk(batch, lambda _: 1.)
    with pytest.raises(ValueError, match="finite"):
        run_exact_market_risk(
            batch, lambda levels: ScenarioValuation(
                npv=1e308 if next(iter(levels.values())) == 1. else -1e308, fingerprint="market"
            ),
        )


@pytest.mark.parametrize("currency", ["GBP", "EUR"])
def test_raw_joint_shocks_rebuild_selected_curves_and_match_quantlib_primal(currency):
    """Actual quote rebootstrap, not treating calibration quotes as zero nodes."""
    from dataclasses import replace
    from hashlib import sha256
    from ingot import run
    from ingot.risk_factors.native_keys import native_quote_definition
    from tests.unit.numerical.quote_calibration_fixtures import (
        DISCOUNT, PROJECTION, independent_bump, independent_price, raw_request,
    )

    request = raw_request(currency)
    first = native_quote_definition(DISCOUNT, currency, "3y")
    second = native_quote_definition(PROJECTION, currency, "swap-2y")
    batch = MarketShockBatch(
        scenario_ids=("high-rates", "steepen", "flatten", "zero"),
        axes=(ShockAxis(first, "absolute"), ShockAxis(second, "absolute")),
        shocks=[[.001,.003],[-.002,.002],[.002,-.003],[0.,0.]],
        weights=[1.,2.,3.,1.],
        base_values={first.key:.036, second.key:.043},
        base_id="selected native curve market", reporting_currency=currency,
        provenance="constructed nonuniform joint rate shocks", measure="P",
    )

    def market_from_levels(levels):
        market = request.market
        for key, level in levels.items():
            market = independent_bump(market,key,level-batch.base_values[key])
        return market

    def exact(levels):
        shifted = market_from_levels(levels)
        result = run(replace(request, market=shifted))
        calibrations = {receipt.curve_id: receipt for receipt in result.market.curve_calibrations}
        # Discount changes must rebind the dependent projection calibration.
        assert calibrations[PROJECTION].dependency_identity == calibrations[DISCOUNT].source_identity
        return ScenarioValuation(
            npv=sum(result.pricing.npvs.values()),
            fingerprint=sha256(repr(result.market.curve_identities).encode()).hexdigest(),
            rebuilt=len(calibrations), reused=0,
        )

    result = run_exact_market_risk(batch,exact,confidence_levels=(.5,.9,.999))
    expected_base = independent_price(request, market_from_levels(batch.base_values))
    expected = np.array([
        independent_price(request, market_from_levels(batch.scenario_values(i)))
        for i in range(len(batch.scenario_ids))
    ])
    assert result.base.npv == pytest.approx(expected_base,abs=1e-7)
    np.testing.assert_allclose(result.npvs,expected,atol=1e-7,rtol=0.)
    np.testing.assert_allclose(result.losses,expected_base-expected,atol=2e-7,rtol=0.)
    for tail in result.tail_risk:
        q,es = _independent_fractional(expected_base-expected,batch.weights,tail.confidence)
        assert tail.var == pytest.approx(q,abs=2e-7)
        assert tail.expected_shortfall == pytest.approx(es,abs=2e-7)
    assert all(row.valuation.rebuilt == 2 for row in result.scenarios)
    assert len({row.valuation.fingerprint for row in result.scenarios}) == len(batch.scenario_ids)
    assert result.base.fingerprint == result.scenarios[-1].valuation.fingerprint


@pytest.mark.filterwarnings("ignore:Setting the dtype on a NumPy array:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
def test_exact_result_public_arrays_cannot_mutate_receipts_or_tail():
    from dataclasses import replace

    batch = _batch()
    result = run_exact_market_risk(batch, lambda levels: ScenarioValuation(
        npv=1000.*levels[batch.factor_keys[0]], fingerprint="realized"),
        confidence_levels=(.5,.99))
    expected_tail = result.tail_risk
    for attribute in ("npvs", "losses", "weights"):
        view = getattr(result, attribute)
        before = view.copy()
        view.dtype = np.uint64
        view.shape = (1, view.size)
        if isinstance(view.base, np.ndarray):
            view.base.dtype = np.uint64
            view.base.shape = (1,view.base.size)
        fresh = getattr(result, attribute)
        assert fresh.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(fresh, before)
        assert fresh is not view
    assert expected_tail == result.tail_risk
    for tail in expected_tail:
        assert tail == weighted_var_es(result.losses, result.weights, tail.confidence)
    with pytest.raises(ValueError, match="base IDs must be distinct"):
        replace(result, base_id=result.scenario_ids[0])


@pytest.mark.parametrize("losses,weights", [
    (np.ma.array([1.,2.,3.], mask=[0,1,0]), [1.,1.,1.]),
    (np.ma.array([1.,2.,3.], mask=False), [1.,1.,1.]),
    ([1., np.ma.masked, 3.], [1.,1.,1.]),
    ([1.,2.,3.], np.ma.array([1.,1.,1.], mask=[0,1,0])),
    ([1.,2.,3.], np.ma.array([1.,1.,1.], mask=False)),
    ([1.,2.,3.], [1., np.ma.masked, 1.]),
])
def test_exact_tail_rejects_masked_inputs_before_numpy_coercion(losses, weights):
    with pytest.raises(ValueError, match="masked"):
        weighted_var_es(losses, weights, .99)


def test_direct_prepared_plan_marker_requires_typed_batch_binding():
    from functools import partial

    batch = _batch()
    calls = []

    class PreparedPlan:
        def evaluate_absolute(self, values, *, workspace=1024):
            calls.append(values)
            return ScenarioValuation(npv=1., fingerprint="must not price")
        evaluate_absolute._ingot_requires_typed_market_risk_bridge = True

    plan = PreparedPlan()
    for callback in (plan.evaluate_absolute, partial(plan.evaluate_absolute, workspace=512)):
        with pytest.raises(ValueError, match="run_batched_market_risk"):
            run_exact_market_risk(batch, callback)
    assert not calls
