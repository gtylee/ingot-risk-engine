"""Optional bounded stress-search policy: only exact receipts establish a loss.

The policy proposes coordinates; StressDomain owns their meaning/feasibility
and the existing pricing adapter owns valuation. One pricing source and
numerical fidelity per run. No global optimum or confidence bound is implied.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import chain
from math import isfinite
from time import perf_counter

import numpy as np

from ingot.sensitivity.repricing import ScenarioValuation

from ._search_geometry import ProposalGeometry, proposal_stream
from ._search_surrogate import fit_ridge_models, model_candidates, model_metrics
from .domain import StressDomain
from .search import StressEvaluation, StressObjective


from ._search_policy_types import (
    StressSearchPolicy, StressPolicySource, StressPolicyRequest, StressPolicyValuation,
    StressPolicyAttempt, StressProxyDiagnostic, StressPolicyResult, _RESULT_TOKEN,
)


class _Incomplete(Exception):
    pass


def _physical_identity(values):
    # Equivalent physical market states are not billed twice merely because
    # a distinct movement rounds to the same representable factor levels.
    return tuple(0.0 if value==0.0 else float(value) for value in values.values())


class _Ledger:
    def __init__(self,domain,source,policy,evaluate):
        self.domain,self.source,self.policy,self.evaluate=domain,source,policy,evaluate
        self.attempts=[]
        self.physical=set()
        self.base=None

    def _request(self,stage,coords,physical,proposed_by=None):
        if len(self.attempts)>=self.policy.max_exact_valuations:
            raise _Incomplete("exact valuation budget exhausted")
        request=StressPolicyRequest(self.source,self.domain.identity,len(self.attempts),stage,
                                    coords,physical,proposed_by)
        start=perf_counter()
        receipt=None
        evaluation=None
        failure=None
        try:
            actual=self.evaluate(request)
            if (type(actual) is not StressPolicyValuation or actual.source!=request.source
                    or actual.request_identity!=request.identity
                    or type(actual.valuation) is not ScenarioValuation):
                raise ValueError("exact pricing receipt does not bind the requested source/fidelity/coordinates")
            value=actual.valuation
            if stage=="base":
                self.base=value
            if stage!="base" or self.domain.contains(coords):
                loss=float(self.base.npv-value.npv)
                severity=self.domain.severity(coords)
                if not isfinite(loss) or not isfinite(severity):
                    raise ValueError("exact stress loss or severity is nonfinite")
                evaluation=StressEvaluation(
                    candidate_id=f"{stage}-{request.ordinal}",coordinates=coords,
                    physical_values=request.physical_values,valuation=value,loss=loss,severity=severity)
            receipt=actual
        except Exception as exc:
            failure=f"{type(exc).__name__}: {str(exc)[:300]}"
        self.attempts.append(StressPolicyAttempt(request,receipt,evaluation,perf_counter()-start,failure))
        if failure is not None:
            if stage=="base":
                self.base=None
            raise _Incomplete(f"{stage} exact valuation failed: {failure}")
        self.physical.add(_physical_identity(physical))
        return evaluation

    def price_base(self):
        return self._request("base",(0.,)*len(self.domain.factor_keys),self.domain.base_values)

    def mark(self,stage,point,proposed_by=None):
        coords=self.domain.validate_coordinates(point)
        physical=self.domain.scenario_values(coords)
        key=_physical_identity(physical)
        if key in self.physical:
            return None
        return self._request(stage,coords,physical,proposed_by)

    def best(self):
        rows=tuple(row.evaluation for row in self.attempts if row.evaluation is not None)
        return max(rows,key=lambda row:row.loss) if rows else None


def _rng(seed):
    # Separate deterministic streams: holdout draws do not follow learning
    # outcomes or consume the random state used to propose training points.
    return [np.random.default_rng(sequence) for sequence in np.random.SeedSequence(seed).spawn(5)]


def _labels(ledger,stage,points,count):
    found=[]
    for point in points:
        row=ledger.mark(stage,point)
        if row is not None:
            found.append(row)
            if len(found)==count:
                return found
    raise _Incomplete(f"insufficient distinct feasible physical points for {stage}: {len(found)}/{count}")


def _pool(geometry,rng,count):
    rows=[];seen=set()
    for point in proposal_stream(geometry,rng,attempts=8*count):
        if point not in seen:
            seen.add(point);rows.append(point)
            if len(rows)>=count:
                break
    if not rows:
        raise _Incomplete("insufficient distinct feasible proposal points")
    return rows


def _prices(rows,geometry):
    return geometry.latent([row.coordinates for row in rows]),np.array([row.loss for row in rows])


def _verify_models(ledger,models,geometry,pool,count,stage):
    ranked={model.name:model_candidates(model,geometry,pool,count=max(8,count)) for model in models}
    verified=[]
    for i in range(max(map(len,ranked.values()))):
        for model in models:
            points=ranked[model.name]
            if i<len(points):
                row=ledger.mark(stage,points[i],model.name)
                if row is not None:
                    verified.append(row)
                    if len(verified)==count:
                        return verified
    # Diversity is a proposal heuristic, not a reason to misreport work or
    # to give an unpriced proxy prediction. Fill remaining checks exactly.
    for point in pool:
        row=ledger.mark(stage,point,"feasible_reserve")
        if row is not None:
            verified.append(row)
            if len(verified)==count:
                return verified
    raise _Incomplete(f"insufficient unique feasible {stage} points")


def _adaptive_pool(geometry,pool,best,rng):
    latent=geometry.latent([best.coordinates])[0]
    candidates=list(pool)
    for _ in range(256):
        direction=rng.standard_normal(geometry.dimension)
        norm=float(direction @ direction)
        if norm<=0.:
            continue
        if float(latent @ latent)>0.:
            direction-=float(direction @ latent)*latent/float(latent @ latent)
        length=np.linalg.norm(direction)
        if length<=1e-12:
            continue
        point=geometry.ray(latent+.12*direction/length)
        if point is not None:
            candidates.append(point)
    return list(dict.fromkeys(candidates))


def _proxy(ledger,geometry,policy,streams,diagnostics):
    train_rng,holdout_rng,pool_rng,adapt_rng,_=streams
    training=_labels(ledger,"training",proposal_stream(
        geometry,train_rng,balanced=True,attempts=32*policy.training_count),policy.training_count)
    holdout=_labels(ledger,"holdout",proposal_stream(
        geometry,holdout_rng,axes=False,attempts=64*policy.holdout_count),policy.holdout_count)
    train_x,train_y=_prices(training,geometry)
    holdout_x,holdout_y=_prices(holdout,geometry)
    zero=(0.,)*len(geometry.domain.factor_keys)
    base_origin=geometry.latent([zero])[0] if geometry.domain.contains(zero) else None
    centered=train_x-train_x.mean(axis=0) if base_origin is None else train_x-base_origin
    if np.linalg.matrix_rank(centered)<geometry.dimension:
        raise _Incomplete("feasible training design does not span the declared effective search dimension")
    models=fit_ridge_models(train_x,train_y,base_origin=base_origin)
    for model in models:
        maximum,rmse=model_metrics(model,holdout_x,holdout_y)
        diagnostics.append(StressProxyDiagnostic(model.name,maximum,rmse))
    diagnostics.sort(key=lambda row:(row.heldout_max_absolute_error,row.heldout_rmse,row.name))
    ordered=[next(model for model in models if model.name==row.name) for row in diagnostics]
    pool=_pool(geometry,pool_rng,policy.proposal_count)
    verified=_verify_models(ledger,ordered,geometry,pool,policy.verify_count,"verification")
    paid=training+verified
    # Holdout rows never train the adaptive surrogate; the chosen model is
    # frozen before verification, then refit on actual training/check labels.
    for count in (policy.adaptive_count//2,policy.adaptive_count-policy.adaptive_count//2):
        if not count:
            continue
        x,y=_prices(paid,geometry)
        model=next(model for model in fit_ridge_models(x,y,base_origin=base_origin)
                   if model.name==diagnostics[0].name)
        proposals=_adaptive_pool(geometry,pool,max(paid,key=lambda row:row.loss),adapt_rng)
        paid+=_verify_models(ledger,[model],geometry,proposals,count,"adaptive")


def _direct(ledger,geometry,policy,objective,rng):
    budget=policy.max_exact_valuations-1
    if not budget:
        return
    # Stronger than iid sampling: reserve half of the budget for exact
    # local refinement of observed incumbents. Never fit a loss proxy.
    stream=proposal_stream(geometry,rng,axes=budget>=2*geometry.dimension,
                           attempts=64*policy.max_exact_valuations)
    initial=max(1,(budget+1)//2)
    _labels(ledger,"direct",chain((tuple(float(v) for v in geometry.anchor),),stream),initial)
    remaining=budget-initial
    if not remaining:
        return
    for i in range(64*remaining):
        if len(ledger.attempts)==policy.max_exact_valuations:
            return
        incumbent=(_selected(ledger,objective) or ledger.best())
        if incumbent is None or not geometry.dimension:
            break
        if objective.kind=="reverse_min_severity" and incumbent.loss>=objective.loss_target:
            # Try a closer feasible candidate. One deterministic proposal
            # uses a previously checked loss/severity ratio, but the actual
            # evaluation (not proportional-loss extrapolation) decides.
            zero=tuple(0. for _ in geometry.anchor)
            base_feasible=geometry.domain.contains(zero)
            target=None
            if base_feasible and i%3==0:
                positive=[row.evaluation for row in ledger.attempts if row.evaluation is not None
                          and row.evaluation.loss>objective.loss_target and row.evaluation.severity>0.]
                if positive:
                    efficient=max(positive,key=lambda row:row.loss/row.severity)
                    fraction=objective.loss_target/efficient.loss*float(rng.uniform(1.001,1.05))
                    if 0.<fraction<1.:
                        target=geometry.interpolate(zero,efficient.coordinates,fraction)
            if target is None:
                target=geometry.interpolate(incumbent.coordinates,zero if base_feasible
                    else tuple(geometry.anchor),float(rng.uniform(.05,.6)))
        else:
            current=geometry.latent([incumbent.coordinates])[0]
            direction=rng.standard_normal(geometry.dimension)
            norm=float(current @ current)
            if norm>0.:
                direction-=float(direction @ current)*current/norm
            length=float(np.linalg.norm(direction))
            target=(geometry.ray(current+(0.15 if i%4<2 else .05)*direction/length)
                    if length>1e-12 else None)
        if target is not None:
            ledger.mark("direct",target,"exact_local_poll")
        if i%3==2 and len(ledger.attempts)<policy.max_exact_valuations:
            try:
                candidate=next(stream)
            except StopIteration:
                break
            ledger.mark("direct",candidate,"feasible_reserve")
    left=policy.max_exact_valuations-len(ledger.attempts)
    if left:
        _labels(ledger,"direct",stream,left)


def _selected(ledger,objective):
    rows=[row.evaluation for row in ledger.attempts if row.evaluation is not None]
    if objective.kind=="max_loss":
        return max(rows,key=lambda row:row.loss) if rows else None
    qualifying=[row for row in rows if row.loss>=objective.loss_target]
    return min(qualifying,key=lambda row:(row.severity,-row.loss)) if qualifying else None


def _run(domain,source,evaluate,objective,policy,mode):
    if type(domain) is not StressDomain or type(source) is not StressPolicySource:
        raise TypeError("typed stress domain and explicit bound pricing source required")
    if type(objective) is not StressObjective or type(policy) is not StressSearchPolicy:
        raise TypeError("typed stress objective and search policy required")
    if source.market_identity!=domain.market.identity or source.reporting_currency!=domain.market.reporting_currency:
        raise ValueError("stress pricing source does not bind this market/reporting currency")
    if not callable(evaluate):
        raise TypeError("exact stress evaluator required")
    proxy=policy.strategy=="balanced_proxy"
    if proxy and objective.kind!="max_loss":
        raise ValueError("proxy reverse stress is unsupported; use direct_exact for evaluated least severity")
    start=perf_counter()
    geometry=ProposalGeometry(domain)
    if proxy and (geometry.dimension>64 or policy.training_count<geometry.dimension+1):
        raise ValueError("proxy needs effective dimension+1 training rows (default max 31D; 64D ceiling); use a larger explicit training count or direct_exact")
    ledger=_Ledger(domain,source,policy,evaluate)
    diagnostics=[]
    reason=None
    try:
        ledger.price_base()
        if proxy:
            if not geometry.dimension:
                raise _Incomplete("stress domain has no nonzero search directions")
            _proxy(ledger,geometry,policy,_rng(policy.seed),diagnostics)
        else:
            _direct(ledger,geometry,policy,objective,_rng(policy.seed)[4])
        if len(ledger.attempts)!=policy.planned_exact_valuations:
            raise _Incomplete("declared exact policy stages did not complete")
    except Exception as exc:
        reason=str(exc) if isinstance(exc,_Incomplete) else f"{type(exc).__name__}: {str(exc)[:300]}"
    return StressPolicyResult(
        domain.identity,source,objective,policy,domain.severity_kind,
        "complete" if reason is None else "incomplete",reason,mode,tuple(ledger.attempts),
        _selected(ledger,objective),geometry.dimension,tuple(float(v) for v in geometry.anchor),
        tuple(diagnostics),diagnostics[0].name if diagnostics else None,perf_counter()-start,_token=_RESULT_TOKEN)


def search_with_policy(domain: StressDomain, *, source: StressPolicySource,
                       evaluate: Callable[[StressPolicyRequest],StressPolicyValuation],
                       objective: StressObjective=StressObjective(),
                       policy: StressSearchPolicy=StressSearchPolicy()) -> StressPolicyResult:
    """Optional caller-attested exact repricer; no pricing at predicted P&L.

    A compiled INGOT market must instead enter through its authenticated
    bridge. An arbitrary external callback remains responsible for all
    unchanged dependencies and the declared fidelity/source, per request.
    """
    function=evaluate
    while isinstance(function,partial):
        function=function.func
    if type(domain) is not StressDomain:
        raise TypeError("typed stress domain required")
    if domain.market.pricing_plan_identity is not None or getattr(
            function,"_ingot_requires_typed_market_risk_bridge",False):
        raise ValueError("compiled native stress market requires authenticated typed bridge")
    return _run(domain,source,evaluate,objective,policy,"caller_declared_exact_repricing")


def _search_native_policy(domain, *, market, plan, objective, policy,
                          fidelity_id, evaluation_mode, evaluate_absolute=None):
    """Internal bridge shared only by source-authenticated typed preparers."""
    if (type(domain) is not StressDomain or domain.market.identity!=market.identity
            or market.pricing_plan_identity!=plan.identity or market.risk_axis!=plan.risk_axis
            or market.trade_ids!=plan.trade_ids or market.reporting_currency!=plan.reporting_currency
            or tuple(float(v).hex() for v in market.base_values.values())!=
               tuple(float(v).hex() for v in plan.base_values)):
        raise ValueError("stress domain and native exact plan are different pricing sources")
    source=StressPolicySource(market.identity,plan.identity,fidelity_id,market.reporting_currency)
    def evaluate(request):
        price=plan.evaluate_absolute if evaluate_absolute is None else evaluate_absolute
        return StressPolicyValuation.for_request(request,price(request.physical_values))
    return _run(domain,source,evaluate,objective,policy,evaluation_mode)


def search_batched_with_policy(domain: StressDomain, *, prepared,
                               objective: StressObjective=StressObjective(),
                               policy: StressSearchPolicy=StressSearchPolicy()) -> StressPolicyResult:
    from .native_bridge import BatchedStressMarket
    if type(prepared) is not BatchedStressMarket:
        raise TypeError("authenticated BatchedStressMarket required")
    return _search_native_policy(domain,market=prepared.market,plan=prepared.plan,objective=objective,
                                 policy=policy,fidelity_id="native_batched_exact_float64",
                                 evaluation_mode="native_compiled_exact_plan")


def search_nonlinear_with_policy(domain: StressDomain, *, prepared,
                                objective: StressObjective=StressObjective(),
                                policy: StressSearchPolicy=StressSearchPolicy()) -> StressPolicyResult:
    """Search an authenticated nonlinear plan at its fixed lattice fidelity."""
    from .pricing_plan import NonlinearStressMarket, NonlinearStressValuation
    if type(prepared) is not NonlinearStressMarket:
        raise TypeError("authenticated NonlinearStressMarket required")
    plan=prepared.plan

    def evaluate_absolute(values):
        priced=plan.evaluate_trades(values)
        if (type(priced) is not NonlinearStressValuation
                or priced.fidelity_id!=plan.fidelity_id
                or priced.reporting_currency!=plan.reporting_currency
                or tuple(row.trade_id for row in priced.trades)!=plan.trade_ids):
            raise ValueError("nonlinear valuation receipt changed source, fidelity or reporting mapping")
        return priced.valuation

    return _search_native_policy(domain,market=prepared.market,plan=plan,objective=objective,
        policy=policy,fidelity_id=plan.fidelity_id,
        evaluation_mode="native_fixed_coefficient_same_asof_nonlinear_repricing",
        evaluate_absolute=evaluate_absolute)


__all__=["StressSearchPolicy","StressPolicySource","StressPolicyRequest","StressPolicyValuation",
         "StressPolicyAttempt","StressProxyDiagnostic","StressPolicyResult","search_with_policy",
         "search_batched_with_policy","search_nonlinear_with_policy"]
