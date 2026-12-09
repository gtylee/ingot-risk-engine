"""Budgeted search receipts, feasible physical coordinates and exact native prices."""
from dataclasses import replace
from datetime import date,timedelta
from functools import partial

import numpy as np
import pytest

from ingot import Portfolio
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorRegistry
from ingot.risk_factors.native_keys import native_zero_node_definition
from ingot.sensitivity.repricing import ScenarioValuation
from ingot.stress import (
    BasisPoints, FxLimit, HistoricalDependence, JointStressConstraint, Percent,
    RatesLimit, StressDomain, StressMarket, StressObjective,
)
from ingot.stress.search_policy import (
    StressPolicySource, StressPolicyValuation, StressSearchPolicy,
    search_batched_with_policy, search_with_policy,
)
from tests.unit.market_risk.test_batched_exact import _source,_oracle
from tests.unit.stress.test_domain import _market,_rate,_rules
from tests.unit.stress.test_search import _prepare


def _rate_domain(d, *, covariance=None, radius=1., joint=(), anchor=None):
    portfolio=Portfolio((_rate("USD","trade"),))
    definitions=tuple(native_zero_node_definition("usd-disc","USD",date(2027,1,1)+timedelta(days=31*i))
                      for i in range(d))
    keys=tuple(row.key for row in definitions)
    market=StressMarket.from_registry(portfolio=portfolio,registry=RiskFactorRegistry(definitions),
        base_values=dict.fromkeys(keys,.03),trade_factors={"trade":keys},
        reporting_currency="USD",provenance="synthetic physical stress source")
    dependence=None if covariance is None else HistoricalDependence(risk_axis=market.risk_axis,
       coordinate_units=("basis_points",)*d,covariance=covariance,radius=radius,
       provenance="explicit test geometry")
    return StressDomain.from_portfolio(portfolio=portfolio,market=market,limits=[RatesLimit(move=BasisPoints(-100.,100.))],
        dependence=dependence,joint_constraints=joint,feasible_anchor=anchor)


def _source_binding(domain,fidelity="exact-test-f64"):
    return StressPolicySource(domain.market.identity,"source-bound-test-pricer",fidelity,domain.market.reporting_currency)


def _exact_callback(domain,loss,calls):
    def evaluate(req):
        calls.append(req)
        # Read actual physical absolute levels, not proxy labels.
        x=np.array([(req.physical_values[key]-.03)*100. for key in domain.factor_keys])
        val=ScenarioValuation(float(2e6-loss(x)),stable_digest(req.physical_values))
        return StressPolicyValuation.for_request(req,val)
    return evaluate


def test_balanced_24d_unit_ellipsoid_known_linear_max_and_reproducibility():
    domain=_rate_domain(24,covariance=np.eye(24)*10000.)
    weights=np.arange(1.,25.); weights/=np.linalg.norm(weights)
    callback_loss=lambda x:1e6*(x @ weights)
    calls=[]
    policy=StressSearchPolicy(proposal_count=512)
    result=search_with_policy(domain,source=_source_binding(domain),
        evaluate=_exact_callback(domain,callback_loss,calls),policy=policy)
    assert result.status=="complete",result.failure_reason
    assert result.effective_dimension==24
    assert result.exact_valuation_count==len(calls)==57
    assert dict(result.exact_counts_by_stage)==dict(base=1,training=32,holdout=8,verification=8,adaptive=8,direct=0)
    assert result.selected.loss>=.995e6
    assert result.selected.loss<=1e6+1e-7
    assert result.global_optimum_proven is False
    assert result.scope=="evaluated_feasible_points_only"
    assert all(domain.contains(row.coordinates) for row in result.evaluations)
    assert len({tuple(req.physical_values.values()) for req in calls})==len(calls)
    assert all(row.receipt.request_identity==row.request.identity for row in result.attempts)
    assert all(row.request.source.fidelity_id=="exact-test-f64" for row in result.attempts)
    again=search_with_policy(domain,source=_source_binding(domain),
        evaluate=_exact_callback(domain,callback_loss,[]),policy=policy)
    assert tuple(row.request.identity for row in result.attempts)==tuple(row.request.identity for row in again.attempts)
    assert result.selected==again.selected
    with pytest.raises(TypeError):
        result.attempts[1].request.physical_values[domain.factor_keys[0]]=1.
    with pytest.raises(TypeError,match="only by exact"):
        replace(result,status="complete")


def test_narrow_singular_covariance_only_moves_in_actual_range():
    covariance=np.array([[10000.,10000.,0.],[10000.,10000.,0.],[0.,0.,0.]])
    domain=_rate_domain(3,covariance=covariance)
    calls=[]
    result=search_with_policy(domain,source=_source_binding(domain),
        evaluate=_exact_callback(domain,lambda x:1e5*(x[0]+x[1]),calls),
        policy=StressSearchPolicy(training_count=8,holdout_count=4,verify_count=3,adaptive_count=2,proposal_count=128))
    assert result.status=="complete",result.failure_reason
    assert result.effective_dimension==1
    for row in result.evaluations:
        assert row.coordinates[2]==0.
        assert domain.contains(row.coordinates)
        assert row.coordinates[0]==pytest.approx(row.coordinates[1],abs=1e-10)
    assert result.selected.loss==pytest.approx(2e5,abs=1e-6)


def test_nonzero_feasible_anchor_base_is_priced_but_is_not_candidate():
    initial=_rate_domain(2)
    keys=initial.factor_keys
    joint=JointStressConstraint("only positive scenario",coefficients={keys[0]:1.},
        units={keys[0]:"basis_points"},lower=20.)
    domain=_rate_domain(2,joint=(joint,),anchor=(30.,0.))
    calls=[]
    result=search_with_policy(domain,source=_source_binding(domain),
        evaluate=_exact_callback(domain,lambda x:-1e5*x[0],calls),
        policy=StressSearchPolicy(strategy="direct_exact",max_exact_valuations=12,proposal_count=64))
    assert result.status=="complete",result.failure_reason
    assert result.base.npv==2e6
    assert result.attempts[0].evaluation is None
    assert len(result.evaluations)==11
    assert all(domain.contains(row.coordinates) for row in result.evaluations)
    assert result.selected.loss<0.
    assert all(row.coordinates[0]>=20. for row in result.evaluations)


def test_reverse_exact_refinement_selects_only_qualifying_evaluations():
    domain=_rate_domain(2,covariance=np.eye(2)*10000.)
    source=_source_binding(domain)
    calls=[]
    policy=StressSearchPolicy(strategy="direct_exact",max_exact_valuations=32,proposal_count=64)
    callback=_exact_callback(domain,lambda x:1e5*x[0],calls)
    obj=StressObjective("reverse_min_severity",30000.)
    result=search_with_policy(domain,source=source,policy=policy,objective=obj,evaluate=callback)
    assert result.status=="complete",result.failure_reason
    assert result.target_reached is True
    qualifying=[row for row in result.evaluations if row.loss>=30000.]
    assert result.selected==min(qualifying,key=lambda row:(row.severity,-row.loss))
    assert result.selected.severity<.45
    missing=search_with_policy(domain,source=source,policy=policy,
        objective=StressObjective("reverse_min_severity",200000.),evaluate=callback)
    assert missing.status=="complete" and missing.target_reached is False
    tally=len(calls)
    with pytest.raises(ValueError,match="proxy reverse"):
        search_with_policy(domain,source=source,objective=obj,evaluate=callback)
    assert len(calls)==tally


def test_receipt_replay_wrong_source_fidelity_and_failure_count():
    domain=_rate_domain(2)
    source=_source_binding(domain)
    policy=StressSearchPolicy(strategy="direct_exact",max_exact_valuations=8)
    saved=[]
    def replay(req):
        if not saved:
            saved.append(StressPolicyValuation.for_request(req,ScenarioValuation(123.,"base")))
        return saved[0]
    result=search_with_policy(domain,source=source,evaluate=replay,policy=policy)
    assert result.status=="incomplete" and result.exact_valuation_count==2
    assert result.successful_exact_valuation_count==1
    assert result.attempts[-1].receipt is None and result.attempts[-1].evaluation is None
    assert "does not bind" in result.failure_reason
    def mismatch(req):
        return StressPolicyValuation(req.identity,replace(source,fidelity_id="different"),
                                     ScenarioValuation(3.,"wrong"))
    result=search_with_policy(domain,source=source,evaluate=mismatch,policy=policy)
    assert result.status=="incomplete" and result.exact_valuation_count==1
    assert result.base is None and result.selected is None
    def exploding(req):
        raise RuntimeError("actual backend failure")
    result=search_with_policy(domain,source=source,evaluate=exploding,policy=policy)
    assert result.status=="incomplete" and "actual backend failure" in result.failure_reason
    assert result.exact_valuation_count==1

    with pytest.raises(ValueError,match="source"):
        search_with_policy(domain,source=replace(source,market_identity="wrong"),evaluate=exploding,policy=policy)
    with pytest.raises(ValueError,match="reporting"):
        search_with_policy(domain,source=replace(source,reporting_currency="JPY"),evaluate=exploding,policy=policy)


def test_holdout_is_never_used_for_training_or_adaptive_refit(monkeypatch):
    import ingot.stress.search_policy as module
    domain=_rate_domain(3)
    calls=[]
    real=module.fit_ridge_models
    fit_history=[]
    adaptive_anchors=[]
    real_pool=module._adaptive_pool
    def capture_pool(geometry,pool,best,rng):
        adaptive_anchors.append(best.loss)
        return real_pool(geometry,pool,best,rng)
    monkeypatch.setattr(module,"_adaptive_pool",capture_pool)
    def capture(points,losses,**kwargs):
        fit_history.append(tuple(float(v) for v in losses))
        return real(points,losses,**kwargs)
    monkeypatch.setattr(module,"fit_ridge_models",capture)
    def callback(req):
        calls.append(req)
        # Distinct exact label to audit every fit input, irrespective of
        # how models interpret them. Only source receipt establishes loss.
        label=req.ordinal+1000 if req.stage=="holdout" else req.ordinal
        return StressPolicyValuation.for_request(req,ScenarioValuation(10e6-label,str(req.ordinal)))
    r=search_with_policy(domain,source=_source_binding(domain),evaluate=callback,
        policy=StressSearchPolicy(training_count=8,holdout_count=4,verify_count=4,adaptive_count=4,proposal_count=128))
    assert r.status=="complete",r.failure_reason
    holdout={row.loss for row in r.evaluations if row.candidate_id.startswith("holdout")}
    train={row.loss for row in r.evaluations if row.candidate_id.startswith("training")}
    assert set(fit_history[0])==train
    assert len(fit_history)==3
    assert all(not holdout.intersection(history) for history in fit_history)
    assert len(fit_history[1])==12
    assert len(fit_history[2])==14
    assert not holdout.intersection(adaptive_anchors)
    assert r.selected.loss in holdout  # independent exact marks can win the final audit


def test_dimension_budget_and_no_direction_fail_closed():
    domain=_rate_domain(32)
    source=_source_binding(domain)
    calls=[]
    callback=_exact_callback(domain,lambda x:sum(x),calls)
    with pytest.raises(ValueError,match="effective dimension"):
        search_with_policy(domain,source=source,evaluate=callback)
    assert not calls
    result=search_with_policy(domain,source=source,evaluate=callback,
        policy=StressSearchPolicy(training_count=40,holdout_count=4,verify_count=4,adaptive_count=0,proposal_count=128))
    assert result.status=="complete",result.failure_reason
    assert result.exact_valuation_count==49
    assert {row.name for row in result.proxy_diagnostics}=={"ridge_linear","ridge_diagonal"}

    singleton=_rate_domain(2,covariance=np.zeros((2,2)),radius=0.)
    result=search_with_policy(singleton,source=_source_binding(singleton),
       evaluate=_exact_callback(singleton,lambda x:0.,[]),policy=StressSearchPolicy(proposal_count=64))
    assert result.status=="incomplete" and result.effective_dimension==0
    assert result.exact_valuation_count==1
    assert result.selected.loss==0.
    with pytest.raises(ValueError,match="base and all"):
        StressSearchPolicy(max_exact_valuations=50)


def test_native_batched_authenticates_and_reprices_checked_stages_against_independent_ql():
    source=_source();prepared=_prepare(source)
    base_domain=StressDomain.from_portfolio(portfolio=source["portfolio"],market=prepared.market,
        limits=[RatesLimit(move=BasisPoints(-75.,75.)),FxLimit(move=Percent(-5.,5.))])
    rate=next(k for k in base_domain.factor_keys if k.kind!="FX_SPOT")
    joint=JointStressConstraint("one rate limited",coefficients={rate:1.},
        units={rate:"basis_points"},lower=-20.,upper=35.)
    domain=StressDomain.from_portfolio(portfolio=source["portfolio"],market=prepared.market,
        limits=base_domain.limits,joint_constraints=[joint])
    policy=StressSearchPolicy(training_count=24,holdout_count=4,verify_count=4,adaptive_count=2,proposal_count=256)
    result=search_batched_with_policy(domain,prepared=prepared,policy=policy)
    assert result.status=="complete",result.failure_reason
    assert result.source.pricing_identity==prepared.plan.identity
    assert result.evaluation_mode=="native_compiled_exact_plan"
    assert result.exact_valuation_count==35
    stage_samples={}
    for attempt in result.attempts:
        row=attempt.evaluation
        assert domain.contains(row.coordinates)
        assert row.valuation==prepared.plan.evaluate_absolute(row.physical_values)
        stage_samples.setdefault(attempt.request.stage,row)
    # Every stage plus the winner goes through independent QL instruments;
    # all rows use the actual exact plan. Full 35 independent QL checks
    # were run during development, but keeping this unit gate bounded.
    for row in (*stage_samples.values(),result.selected):
        ordered=tuple(row.physical_values[key] for key in domain.factor_keys)
        independent=np.sum(_oracle(source,prepared.plan,ordered))
        assert row.valuation.npv==pytest.approx(independent,abs=1.e-7,rel=1.e-12)
    with pytest.raises(ValueError,match="authenticated"):
        search_with_policy(domain,source=_source_binding(domain),evaluate=prepared.plan.evaluate_absolute)
    with pytest.raises(ValueError,match="authenticated"):
        search_with_policy(domain,source=_source_binding(domain),evaluate=partial(prepared.plan.evaluate_absolute))
    changed=dict(source)
    target=changed["portfolio"].trades[0]
    changed["portfolio"]=Portfolio((replace(target,bought_amount=target.bought_amount*1.01),
        *changed["portfolio"].trades[1:]))
    with pytest.raises(ValueError,match="different pricing"):
        search_batched_with_policy(domain,prepared=_prepare(changed),policy=policy)
