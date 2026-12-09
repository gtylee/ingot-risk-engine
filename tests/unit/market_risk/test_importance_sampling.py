"""Source-bound defensive Gaussian tilting and separate finite-sample tail estimators."""
from dataclasses import replace
from datetime import date
from math import exp, pi, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from ingot.market.fx_spot import FxSpotQuote
from ingot.market_risk.exact_reference import run_exact_market_risk, weighted_var_es
from ingot.market_risk.importance_sampling import (
    GaussianImportanceDraw, GaussianMixtureProposal, GaussianPhysicalModel,
    direct_likelihood_ratio_survival, directional_gaussian_mixture,
    estimate_draw_tail, estimate_draw_tails, estimate_likelihood_ratio_tail, fit_gaussian_tail_pilot,
)
from ingot.market_risk.shocks import ShockAxis
from ingot.risk_factors.native_keys import native_zero_node_definition
from ingot.sensitivity.repricing import ScenarioValuation

ASOF=date(2024,1,3)
RATE=native_zero_node_definition("curve-disc","GBP",date(2027,1,4))
SPOT=FxSpotQuote("GBP","USD",1.25,"spot source",ASOF).definition


def model(**updates):
    values=dict(latent_names=("rates","fx"),axes=(ShockAxis(RATE,"absolute"),ShockAxis(SPOT,"relative")),
        loading=[[.01,.002],[.015,.04]],base_values={RATE.key:.04,SPOT.key:1.25},
        base_id="close",reporting_currency="USD",provenance="explicit synthetic P Gaussian model")
    return GaussianPhysicalModel(**(values|updates))


def exact(batch):
    def price(values):
        # Positive losses follow the latent gradient's first-order rate and
        # log-FX loading; an economically irrelevant constant tests base sign.
        pv=100.-2000.*(values[RATE.key]-.04)-100.*np.log(values[SPOT.key]/1.25)
        return ScenarioValuation(float(pv),str(tuple(values.values())))
    return run_exact_market_risk(batch,price,(.99,.999))


def test_immutable_model_mapping_and_reproducible_source_draw():
    loading=np.array([[.01,.002],[.015,.04]])
    physical=model(loading=loading)
    ident=physical.identity
    loading[0,0]=9.
    assert physical.identity==ident and physical.loading[0,0]==.01
    assert model(provenance="different source").identity!=ident
    latent=np.array([[.6,-.7],[-1.2,.8]])
    batch=physical.shock_batch(latent,[3.,7.],("a","b"),provenance="fixed latent design")
    mapped=latent@physical.loading.T
    np.testing.assert_allclose(batch.scenario_value_matrix(),
        np.column_stack((.04+mapped[:,0],1.25*np.exp(mapped[:,1]))),atol=3e-16,rtol=0)
    means=np.array([[0.,0.],[2.,1.],[-1.,2.]])
    proposal=GaussianMixtureProposal(physical,probabilities=(.2,.4,.4),means=means,
                                    provenance="explicit test shifts")
    means[-1,0]=90.
    draw=GaussianImportanceDraw(physical,proposal,count=128,seed=123)
    repeat=GaussianImportanceDraw(physical,proposal,count=128,seed=123)
    assert draw.identity==repeat.identity and draw.batch.digest==repeat.batch.digest
    np.testing.assert_array_equal(draw.component_ids,repeat.component_ids)
    np.testing.assert_array_equal(draw.innovations,repeat.innovations)
    assert draw.identity!=GaussianImportanceDraw(physical,proposal,count=128,seed=124).identity
    assert physical.measure==draw.batch.measure=="P" and draw.batch.risk_axis.keys==(RATE.key,SPOT.key)
    for array in (physical.loading,proposal.means,draw.innovations,draw.likelihood_ratios):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    view=draw.innovations
    view=np.reshape(view,(64,4))
    assert view.shape==(64,4)
    assert draw.innovations.shape==(128,2)
    assert proposal.means[-1,0]==-1.
    assert physical.identity in draw.batch.provenance and proposal.identity in draw.batch.provenance


def test_raw_mixture_weights_match_independent_density_and_are_bounded():
    physical=model()
    p=np.array([.2,.4,.4])
    means=np.array([[0.,0.],[2.,1.],[-1.,2.]])
    proposal=GaussianMixtureProposal(physical,probabilities=p,means=means,provenance="density test")
    z=np.array([[-2.,-1.],[0.,0.],[1.,1.],[3.,4.]])
    source_density=np.exp(-.5*np.sum(z*z,axis=1))/(2*pi)
    component_density=np.exp(-.5*np.sum((z[:,None,:]-means[None,:,:])**2,axis=2))/(2*pi)
    expected=source_density/(component_density@p)
    np.testing.assert_allclose(proposal.likelihood_ratio(z),expected,rtol=2e-15)
    np.testing.assert_allclose(proposal.log_likelihood_ratio(z),np.log(expected),rtol=2e-14,atol=1e-15)
    draw=GaussianImportanceDraw(physical,proposal,count=30000,seed=2116)
    weights=draw.likelihood_ratios
    assert np.all(weights>0) and np.all(weights<=5.00000000000001)
    assert abs(weights.mean()-1.)<.025
    # E_q[w Z] = E_p[Z] = zero; E_q[w Z Z'] = identity.
    moments=(draw.innovations.T*weights)@draw.innovations/len(weights)
    np.testing.assert_allclose((draw.innovations*weights[:,None]).mean(axis=0),np.zeros(2),atol=.04)
    np.testing.assert_allclose(moments,np.eye(2),atol=.06)


def test_deterministic_pilot_has_independent_cost_and_source_receipts():
    physical=model()
    pilot=fit_gaussian_tail_pilot(physical,exact,step=.001,valuation_identity="fixed linear book")
    expected=2000.*physical.loading[0]+100.*physical.loading[1]
    np.testing.assert_allclose(pilot.gradient,expected,atol=2e-9,rtol=0)
    assert pilot.scenario_pricings==4 and pilot.base_pricings==1
    assert pilot.total_pricings==5 and pilot.seed is None
    assert abs(np.linalg.norm(pilot.direction)-1.)<1e-15
    assert pilot.identity==fit_gaussian_tail_pilot(physical,exact,
        step=.001,valuation_identity="fixed linear book").identity
    with pytest.raises(TypeError,match="construct"):
        replace(pilot,direction=(1.,0.))
    proposal=directional_gaussian_mixture(physical,pilot)
    assert proposal.probabilities==pytest.approx((.2,.4,.4))
    assert np.linalg.norm(proposal.means[1])==pytest.approx(NormalDist().inv_cdf(.99))
    assert np.linalg.norm(proposal.means[2])==pytest.approx(NormalDist().inv_cdf(.999))
    draw=GaussianImportanceDraw(physical,proposal,count=1024,seed=2191)
    result=exact(draw.batch)
    multiple=estimate_draw_tails(draw,result,(.99,.999),method="direct")
    for level,combined in zip((.99,.999),multiple,strict=True):
        sn=estimate_draw_tail(draw,result,level)
        assert sn.risk==weighted_var_es(result.losses,result.weights,level)
        direct=estimate_draw_tail(draw,result,level,method="direct")
        assert direct==combined
        assert direct.risk.expected_shortfall>=direct.risk.var
        assert direct.strict_survival_at_var<=1-level<=direct.inclusive_survival_at_var
        assert direct.mean_weight>0.
        assert 1.<=direct.tail_effective_sample_size<=direct.tail_count+1e-12
    with pytest.raises(ValueError,match="source shock batch"):
        estimate_draw_tail(GaussianImportanceDraw(physical,proposal,count=1024,seed=32),result,.99)
    with pytest.raises(ValueError,match="physical target"):
        directional_gaussian_mixture(model(provenance="different"),pilot)
    with pytest.raises(ValueError,match="source shock batch"):
        fit_gaussian_tail_pilot(physical,lambda batch:result,valuation_identity="wrong evaluator")
    with pytest.raises(ValueError,match="zero pilot"):
        fit_gaussian_tail_pilot(physical,lambda batch:run_exact_market_risk(batch,
            lambda _:ScenarioValuation(1.,"constant")),valuation_identity="constant book")


@pytest.mark.parametrize("level",[.99,.999])
def test_standard_normal_var_es_analytic_accuracy(level):
    physical=GaussianPhysicalModel(latent_names=("normal",),axes=(ShockAxis(RATE,"absolute"),),
        loading=[[.01]],base_values={RATE.key:0.},base_id="analytic",reporting_currency="GBP",
        provenance="standard Gaussian analytic loss")
    proposal=GaussianMixtureProposal(physical,probabilities=(.2,.4,.4),
        means=[[0.],[NormalDist().inv_cdf(.99)],[NormalDist().inv_cdf(.999)]],provenance="analytic tail")
    draw=GaussianImportanceDraw(physical,proposal,count=30000,seed=5212)
    target=NormalDist().inv_cdf(level)
    es=exp(-target**2/2)/sqrt(2*pi)/(1-level)
    for method in ("self_normalized","direct"):
        estimate=estimate_likelihood_ratio_tail(draw.innovations[:,0],draw.likelihood_ratios,level,method=method)
        assert estimate.risk.var==pytest.approx(target,abs=.035,rel=0)
        assert estimate.risk.expected_shortfall==pytest.approx(es,abs=.035,rel=0)
        assert estimate.tail_count>2000 and estimate.tail_effective_sample_size>1000
    assert direct_likelihood_ratio_survival(draw.innovations[:,0],draw.likelihood_ratios,target)==pytest.approx(
        1-level,rel=.035)


def test_direct_absolute_tail_mass_differs_from_normalized_and_ties_are_order_invariant():
    losses=np.array([1.,3.,3.,5.])
    weights=np.array([.5,.25,.75,.75])
    # Total raw LR mass .5625. For q=.75 raw tail mass is 1 (4*.25),
    # consuming .75 at 5 and .25 among the tied 3 rows.
    direct=estimate_likelihood_ratio_tail(losses,weights,.75,method="direct")
    normalized=estimate_likelihood_ratio_tail(losses,weights,.75)
    assert direct.risk.var==3. and direct.risk.expected_shortfall==4.5
    assert direct.tail_cutoff==3. and direct.tail_count==3
    assert direct.mean_weight==.5625
    assert direct.strict_survival_at_var==.1875
    assert direct.inclusive_survival_at_var==.4375
    assert normalized.risk.var==5. and normalized.risk.expected_shortfall==5.
    assert direct.tail_effective_sample_size==pytest.approx(
        (.75+.0625+.1875)**2/(.75**2+.0625**2+.1875**2))
    for permutation in ([1,3,0,2],[2,1,3,0]):
        assert estimate_likelihood_ratio_tail(losses[permutation],weights[permutation],.75,method="direct")==direct
    # A strict survival boundary exactly equals alpha. Smallest observed
    # VaR is the next lower atom, despite ES consuming only the upper row.
    exact=estimate_likelihood_ratio_tail(losses,np.ones(4),.75,method="direct")
    assert exact.risk.var==3. and exact.risk.expected_shortfall==5.
    assert exact.tail_cutoff==5. and exact.tail_count==1
    assert direct_likelihood_ratio_survival([1,2],[3,3],0.)==3.
    with pytest.raises(ValueError,match="finite tail crossing"):
        estimate_likelihood_ratio_tail(losses,np.full(4,.1),.75,method="direct")
    with pytest.raises(ValueError,match="finite tail crossing"):
        estimate_likelihood_ratio_tail(losses,np.full(4,.25),.75,method="direct")


@pytest.mark.parametrize("updates",[
    {"latent_names":("a","a")},{"loading":[[True,.1],[.2,.3]]},
    {"loading":np.ma.array([[1.,2.],[3.,4.]],mask=False)},
    {"loading":[[1.,2.],[3.,float("nan")]]},
    {"axes":(ShockAxis(RATE,"relative"),ShockAxis(SPOT,"relative")),
     "base_values":{RATE.key:-.04,SPOT.key:1.25}},
])
def test_bad_physical_models_fail_closed(updates):
    with pytest.raises(ValueError):
        model(**updates)


@pytest.mark.parametrize("updates",[
    {"probabilities":[.1,.4,.4]},{"probabilities":[0.,.5,.5]},
    {"probabilities":[True,.2,.4]},{"means":[[1.,0.],[2.,0.],[3.,0.]]},
    {"means":[[0.,0.],[0.,0.],[3.,0.]]},{"means":[[0.,0.],[2.,0.],[float("inf"),0.]]},
])
def test_bad_proposals_fail_closed(updates):
    physical=model()
    args=dict(probabilities=(.2,.4,.4),means=[[0.,0.],[2.,0.],[3.,0.]],provenance="bad proposal")
    with pytest.raises(ValueError):
        GaussianMixtureProposal(physical,**(args|updates))


def test_invalid_draws_and_weights_are_not_silently_normalized_or_clipped():
    physical=model()
    proposal=GaussianMixtureProposal.nominal(physical)
    for count,seed in ((0,1),(True,1),(2,-1),(2,True)):
        with pytest.raises(ValueError):
            GaussianImportanceDraw(physical,proposal,count=count,seed=seed)
    draw=GaussianImportanceDraw(physical,proposal,count=10,seed=1)
    np.testing.assert_array_equal(draw.likelihood_ratios,np.ones(10))
    with pytest.raises(ValueError,match="physical target"):
        GaussianImportanceDraw(model(provenance="other"),proposal,count=10,seed=1)
    extreme=GaussianMixtureProposal(physical,probabilities=(.2,.8),
        means=[[0.,0.],[100.,0.]],provenance="unrepresentable extreme")
    with pytest.raises(ValueError,match="unrepresentable"):
        extreme.likelihood_ratio([[100.,0.]])
    with pytest.raises(ValueError,match="too negative"):
        physical.shock_batch([[0.,-2000.]],[1.],["extreme"],provenance="extreme log shock")
    for weights in ([0.,1.],[1.,-1.],[1.,float("nan")],[True,1.]):
        with pytest.raises(ValueError):
            estimate_likelihood_ratio_tail([0,1],weights,.99)



def test_direct_and_normalized_tails_preserve_negative_losses_and_extreme_finite_values():
    for method in ("self_normalized","direct"):
        risk=estimate_likelihood_ratio_tail([-10.,-8.,-6.,-2.],np.ones(4),.5,method=method)
        assert risk.risk.var==-8. and risk.risk.expected_shortfall==-4.
    # Exact binary mass arithmetic avoids the overflow/cancellation that
    # multiplying large loss and weight in a float numerator could cause.
    direct=estimate_likelihood_ratio_tail([-1e308,1e308],[2.,2.],.75,method="direct")
    assert direct.risk.var==direct.risk.expected_shortfall==1e308
    normalized=estimate_likelihood_ratio_tail([-1e308,1e308],[1e308,1e308],.5)
    assert normalized.risk.var==-1e308 and normalized.risk.expected_shortfall==1e308
    ultra=estimate_likelihood_ratio_tail([0.,1.],[1.,5e-324],np.nextafter(1.,0.),method="direct")
    assert ultra.risk.var==0. and np.isfinite(ultra.risk.expected_shortfall)



def test_exact_tail_ess_does_not_underflow_when_direct_mass_is_tiny_relative_to_lrs():
    confidence=np.nextafter(1.,0.)
    direct=estimate_likelihood_ratio_tail([0.,1.],[1e308,1e308],confidence,method="direct")
    assert direct.risk.var==direct.risk.expected_shortfall==1.
    assert direct.tail_count==1 and direct.tail_effective_sample_size==1.
    assert direct.weight_effective_sample_size==2.
    mixed=estimate_likelihood_ratio_tail([0.,1.],[1e308,1e-100],confidence,method="direct")
    assert mixed.tail_count==2 and mixed.tail_effective_sample_size==1.
    tied=estimate_likelihood_ratio_tail([1.,1.],[1e308,1e308],confidence,method="direct")
    assert tied.tail_count==2 and tied.tail_effective_sample_size==2.


def test_exact_lr_mean_and_survival_preserve_subnormal_finite_weights():
    weight=np.nextafter(0.,1.)
    assert direct_likelihood_ratio_survival([1.,2.],[weight,weight],0.)==weight
    result=estimate_likelihood_ratio_tail([1.,2.],[weight,weight],.5)
    assert result.mean_weight==weight
    assert result.weight_effective_sample_size==2.
    assert result.strict_survival_at_var==.5 and result.inclusive_survival_at_var==1.
