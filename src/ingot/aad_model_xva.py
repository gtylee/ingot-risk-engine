"""Opt-in CPU model-parameter AAD for native local swaps and FX forwards.

Source market curves/credit and native Sobol coordinates are fixed; alpha,
kappa, sigma and interior correlation directions re-generate model paths,
conditional bonds and numeraires in the product graph. This lane excludes
CSA, MPOR, exercise, PFE derivatives and active-set calibration mechanics.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from datetime import date
from hashlib import sha256
from math import isfinite

import numpy as np

from ingot.domain.risk_objective import RiskObjective
from ingot.domain.trades import FXForward
from ingot.exposure.kernels import CreditInputs,NettingAssignments
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_cross_currency import CrossCurrencyLgmRequest,resolve_cross_currency_source
from ingot.native_scenarios import _netting,native_credit_inputs
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.cross_asset_model_graph import CrossAssetModelGraph,CrossAssetParameterKey
from ingot.numerical.cross_asset_model_mark_graph import (
    DynamicModelGraphMarket,ModelBondGeometry,ModelBondGeometryCollector,pricing_role_receipt,verify_bond_geometry,
)
from ingot.numerical.cross_asset_path_aad import PreparedCrossAssetModelPaths
from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from ingot.scenario_pricing.lgm_fx import iter_lgm_fx_forward_marks
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings,iter_swap_path_contributions
from ingot.simulation.cross_asset_time_segments import cross_asset_time_segments
from ingot.simulation.sobol_bridge import SobolBridgeStream


@dataclass(frozen=True,slots=True)
class PreparedCrossAssetModelXva:
    """Resolved contract and curve geometry plus immutable native CRN source."""
    request: CrossCurrencyLgmRequest
    source: LgmScenarioMarket=field(init=False,repr=False)
    model_paths: PreparedCrossAssetModelPaths=field(init=False,repr=False)
    dates: tuple[date,...]=field(init=False)
    path_ids: tuple[int,...]=field(init=False,repr=False)
    scenario_identity: ScenarioIdentity=field(init=False)
    assignments: NettingAssignments=field(init=False)
    credits: tuple[tuple[str,CreditInputs],...]=field(init=False)
    bindings: LgmSwapPathBindings|None=field(init=False,repr=False)
    forwards: tuple[FXForward,...]=field(init=False,repr=False)
    bond_geometry: tuple[ModelBondGeometry,...]=field(init=False,repr=False)
    pricing_roles: tuple=field(init=False,repr=False)
    domestic_discounts: tuple[float,...]=field(init=False,repr=False)
    active_credit_rows: tuple[tuple[str,tuple[int,...]],...]=field(init=False,repr=False)
    static_graph_bytes: int=field(init=False)
    graph_bytes_per_path: int=field(init=False)
    identity: str=field(init=False)

    def __post_init__(self):
        req=self.request
        if not isinstance(req,CrossCurrencyLgmRequest):
            raise TypeError("typed native cross-currency model-risk request required")
        source,_,bindings,forwards=resolve_cross_currency_source(req)
        grid=source.paths.grid
        spec=source.spec
        ids=source.paths.path_ids
        stream=SobolBridgeStream(req.scenario.seed,grid.model_times,spec.factor_order,ids,"lgm")
        model_paths=PreparedCrossAssetModelPaths(CrossAssetModelGraph(spec),grid,stream,len(ids),
            tuple((ccy,0.) for ccy in spec.currencies),tuple((factor.pair,spot.rate)
            for factor,spot in zip(spec.fx_factors,req.spots,strict=True)))
        dates=grid.calendar_dates
        assignments=_netting(req)
        nets=tuple(dict.fromkeys(assignments.netting_sets))
        credits=native_credit_inputs(req,dates,grid.model_clock,nets)
        collector=ModelBondGeometryCollector(source)
        contributions=0
        if bindings is not None:
            for _ in iter_swap_path_contributions(bindings.cashflows,dates,collector,
                    bindings.observed_fixings,bindings.index_periods,bindings.index_backfills,
                    bindings.asof_fixing_treatment):
                contributions+=1
        for trade in forwards:
            for _ in iter_lgm_fx_forward_marks(trade,trade.maturity,collector,dates):
                contributions+=2
        geometry=tuple(collector.geometry.values())
        roles=pricing_role_receipt(source)
        verify_bond_geometry(source,geometry)
        domestic=dict(spec.rate_curves)[spec.domestic_currency]
        discounts=tuple(float(domestic.discount(t)) for t in grid.model_times)
        # Use the same scope as the sparse value graph: a live, credit-bearing
        # exact zero is non-smooth; structurally expired nets need no sign gate.
        net_by_trade=dict(zip(assignments.trade_ids,assignments.netting_sets,strict=True))
        payments={net:[] for net in nets}
        if bindings is not None:
            for flow in bindings.cashflows:
                payments[net_by_trade[flow.trade_id]].append(flow.pay_date)
        for trade in forwards:
            payments[net_by_trade[trade.trade_id]].append(trade.maturity)
        active=tuple((net,tuple(i for i,d in enumerate(dates) if i>0 and any(p>d for p in payments[net])
            and (credits[net].counterparty_survival[i-1]>credits[net].counterparty_survival[i]
                 or credits[net].own_survival[i-1]>credits[net].own_survival[i]))) for net in nets)
        # A conservative retained-tensor shape estimate, not allocator RSS.
        # Account separately for the transition/geometry graph independent of
        # path count and the date/factor/trade/net slab arrays and coupon graph.
        dimension=len(spec.factor_order)
        segments=sum(len(cross_asset_time_segments(spec,a,b))-1 for a,b in zip(grid.model_times,grid.model_times[1:]))
        static=8*(64*segments*(20*dimension**2+20*len(spec.currencies)**2+10*dimension)
                   +80*len(geometry)+64*len(dates)*dimension)
        per_path=8*(20*dimension*len(dates)+18*len(geometry)+12*contributions
                    +16*len(assignments.trade_ids)*len(dates)+16*len(nets)*len(dates))
        payload=(req,source.paths.identity,model_paths.identity,roles,geometry,assignments,tuple(credits.items()),discounts)
        for name,value in dict(source=source,model_paths=model_paths,dates=dates,path_ids=ids,
                scenario_identity=source.paths.identity,assignments=assignments,credits=tuple(credits.items()),
                bindings=bindings,forwards=forwards,bond_geometry=geometry,pricing_roles=roles,domestic_discounts=discounts,
                active_credit_rows=active,static_graph_bytes=static,graph_bytes_per_path=per_path,
                identity=sha256(repr(payload).encode()).hexdigest()).items():
            object.__setattr__(self,name,value)

    @property
    def parameter_keys(self):
        return self.model_paths.graph.keys

    def validate_source(self):
        self.model_paths.validate_source()
        if pricing_role_receipt(self.source)!=self.pricing_roles:
            raise ValueError("bound model-risk pricing curve role/metadata changed after preparation")
        verify_bond_geometry(self.source,self.bond_geometry)

    def path_cap(self,requested,workspace_bytes):
        if (type(requested) is not int or requested<=0 or type(workspace_bytes) is not int
                or workspace_bytes<1024**2):
            raise ValueError("positive model graph slab and workspace of at least 1 MiB required")
        capacity=(workspace_bytes-self.static_graph_bytes)//self.graph_bytes_per_path
        if capacity<1:
            raise ValueError("one model path graph exceeds the estimated workspace; reduce model/date/product scope")
        return min(len(self.path_ids),requested,capacity)


def evaluate_model_xva_slab(plan: PreparedCrossAssetModelXva, parameters, *, start=0,stop=None,
                             workspace_bytes=128*1024**2):
    """Graph-bearing marks/profiles/XVA on a contiguous global-weight slab."""
    import torch
    if not isinstance(plan,PreparedCrossAssetModelXva):
        raise TypeError("prepared native model-XVA plan required")
    plan.validate_source()
    n=len(plan.path_ids)
    stop=n if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0<=start<stop<=n:
        raise ValueError("nonempty contiguous model-XVA path range required")
    if stop-start>plan.path_cap(stop-start,workspace_bytes):
        raise ValueError("model-XVA slab exceeds graph workspace budget")
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled() or torch.is_inference(parameters):
        raise ValueError("model-XVA graph requires enabled autograd and normal tensors")
    ops=NumericalBackend.torch()
    ops.validate(parameters,requires_grad=True)
    paths=plan.model_paths.evaluate(parameters,start=start,stop=stop)
    # Authenticate original base coordinates independently against the source
    # NumPy path builder, without another full cube or claim of bumped identity.
    if np.array_equal(parameters.detach().numpy(),plan.model_paths.graph.values):
        spec=plan.model_paths.graph.spec
        for i,ccy in enumerate(spec.currencies):
            if not np.allclose(paths[:,i].detach().numpy(),plan.source.paths.rate_states[ccy][:,start:stop],rtol=1e-10,atol=1e-12):
                raise ArithmeticError("dynamic risk state differs from the native CRN source")
        for j,factor in enumerate(spec.fx_factors):
            if not np.allclose(torch.exp(paths[:,len(spec.currencies)+j]).detach().numpy(),
                    plan.source.paths.fx_spots[factor.pair][:,start:stop],rtol=1e-10,atol=1e-12):
                raise ArithmeticError("dynamic risk FX paths differ from the native CRN source")
    market=DynamicModelGraphMarket(plan,parameters,paths,ops)
    zero=parameters.sum().mul(0.).expand(stop-start)
    rows={trade:[zero for _ in plan.dates] for trade in plan.assignments.trade_ids}
    if plan.bindings is not None:
        binding=plan.bindings
        for trade,row,value in iter_swap_path_contributions(binding.cashflows,plan.dates,market,
                binding.observed_fixings,binding.index_periods,binding.index_backfills,binding.asof_fixing_treatment):
            rows[trade][row]=rows[trade][row]+value
    for trade in plan.forwards:
        for row,value in iter_lgm_fx_forward_marks(trade,trade.maturity,market,plan.dates):
            rows[trade.trade_id][row]=value
    raw=ops.stack(tuple(ops.stack(rows[trade]).T for trade in plan.assignments.trade_ids))
    result=complete_lgm_graph(plan,ops,raw,market.numeraires(),start,stop)
    plan.validate_source()
    return result


@dataclass(frozen=True,slots=True)
class ModelXvaGradient:
    """Physical model parameter cotangent, not a market-volatility quote axis."""
    objective: RiskObjective
    parameter_keys: tuple[CrossAssetParameterKey,...]
    model_identity: str
    values: tuple[float,...]

    def __post_init__(self):
        if (not isinstance(self.objective,RiskObjective) or self.objective.derivative_method!="pathwise"
                or self.objective.market_treatment!="frozen_market" or self.objective.measure!="LGM"
                or any(not isinstance(key,CrossAssetParameterKey) for key in self.parameter_keys)
                or len(self.parameter_keys)!=len(self.values) or len(set(self.parameter_keys))!=len(self.values)
                or not self.values or not all(isfinite(x) for x in self.values)):
            raise ValueError("model gradient requires a finite ordered physical parameter axis")


@dataclass(frozen=True,slots=True)
class CrossAssetModelXvaAadResult:
    """Global path means and full model cotangents for fixed-curve/credit XVA."""
    plan_identity: str
    scenario_identity: ScenarioIdentity
    model_identity: str
    crn_identity: str
    parameter_values: tuple[float,...]
    dates: tuple[date,...]
    path_ids: tuple[int,...]
    netting_sets: tuple[str,...]
    npv: float
    cva_by_netting: tuple[float,...]
    dva_by_netting: tuple[float,...]
    raw_epe: tuple[tuple[float,...],...]
    raw_ene: tuple[tuple[float,...],...]
    deflated_epe: tuple[tuple[float,...],...]
    deflated_ene: tuple[tuple[float,...],...]
    npv_gradient: ModelXvaGradient
    cva_gradient: ModelXvaGradient
    dva_gradient: ModelXvaGradient
    path_ranges: tuple[tuple[int,int],...]
    estimated_peak_bytes: int
    graph_workspace_bytes: int

    def __post_init__(self):
        n=len(self.path_ids)
        grids=(self.raw_epe,self.raw_ene,self.deflated_epe,self.deflated_ene)
        gradients=(self.npv_gradient,self.cva_gradient,self.dva_gradient)
        if (not isinstance(self.scenario_identity,ScenarioIdentity) or self.scenario_identity.measure!="LGM"
                or self.path_ids!=self.scenario_identity.path_ids
                or not self.dates or self.dates[0]!=self.scenario_identity.clock_reference_date
                or any(b<=a for a,b in zip(self.dates,self.dates[1:]))
                or len(self.parameter_values)!=len(gradients[0].parameter_keys)
                or not all(isfinite(x) for x in self.parameter_values)
                or tuple(g.objective.name for g in gradients)!=("lgm_model_initial_npv","lgm_model_cva","lgm_model_dva")
                or not n or not self.path_ranges or self.path_ranges[0][0]!=0
                or self.path_ranges[-1][1]!=n or any(a[1]!=b[0] for a,b in zip(self.path_ranges,self.path_ranges[1:]))
                or any(a>=b for a,b in self.path_ranges) or not 0<self.estimated_peak_bytes<=self.graph_workspace_bytes
                or not isfinite(self.npv) or len(self.cva_by_netting)!=len(self.netting_sets)
                or len(self.dva_by_netting)!=len(self.netting_sets)
                or any(not isfinite(x) or x<0 for x in (*self.cva_by_netting,*self.dva_by_netting))
                or any(g.model_identity!=self.model_identity or g.parameter_keys!=gradients[0].parameter_keys for g in gradients)
                or any(len(matrix)!=len(self.netting_sets) or any(len(row)!=len(self.dates)
                    or any(not isfinite(x) or x<0 for x in row) for row in matrix) for matrix in grids)):
            raise ValueError("invalid global model-XVA profile, parameter, or workspace receipt")

    @property
    def cva(self): return sum(self.cva_by_netting)

    @property
    def dva(self): return sum(self.dva_by_netting)

    @property
    def path_count(self): return len(self.path_ids)


def differentiate_cross_asset_model_xva(plan: PreparedCrossAssetModelXva, *, path_batch_size=128,
                                         graph_workspace_bytes=128*1024**2):
    """Exact global NPV/CVA/DVA adjoints through regenerated model path slabs.

    No full graph/cube survives a slab. The original full native path arrays
    and immutable source CRN coordinates remain the reference plan. Gradients
    are summed with the same GLOBAL path denominator as the exposures.
    """
    import torch
    if not isinstance(plan,PreparedCrossAssetModelXva):
        raise TypeError("prepared native model-XVA plan required")
    if torch.is_inference_mode_enabled():
        raise ValueError("model-XVA adjoint does not support torch.inference_mode")
    plan.validate_source()
    n=len(plan.path_ids)
    cap=plan.path_cap(path_batch_size,graph_workspace_bytes)
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    active=dict(plan.active_credit_rows)
    npv=0.
    cvas,dvas=np.zeros(len(nets)),np.zeros(len(nets))
    profiles=[np.zeros((len(nets),len(plan.dates))) for _ in range(4)]
    derivatives=[np.zeros(len(plan.parameter_keys)) for _ in range(3)]
    ops=NumericalBackend.torch()
    ranges=tuple((start,min(start+cap,n)) for start in range(0,n,cap))
    with torch.enable_grad():
        for start,stop in ranges:
            leaf=plan.model_paths.graph.torch_vector()
            values=evaluate_model_xva_slab(plan,leaf,start=start,stop=stop,workspace_bytes=graph_workspace_bytes)
            for net,marks in zip(values.netting_sets,values.deflated_net_marks,strict=True):
                if active[net] and bool((marks[:,active[net]]==0.).any()):
                    raise UnsupportedAnalyticsError("live zero-net exposure at a credit-bearing date is a non-smooth sign kink")
            outputs=(values.npv,ops.sum(values.cva),ops.sum(values.dva))
            for i,output in enumerate(outputs):
                gradient,=torch.autograd.grad(output,leaf,retain_graph=i<2)
                derivatives[i]+=np.asarray(ops.materialize(gradient))
            npv+=ops.materialize(values.npv)[0]
            cvas+=np.asarray(ops.materialize(values.cva)); dvas+=np.asarray(ops.materialize(values.dva))
            for accumulator,profile in zip(profiles,(values.raw_epe,values.raw_ene,
                    values.deflated_epe,values.deflated_ene),strict=True):
                accumulator+=np.asarray(ops.materialize(profile)).reshape(accumulator.shape)
            del values,outputs,leaf,gradient,output,profile,marks
    identity=plan.model_paths.graph.identity
    gradients=tuple(ModelXvaGradient(RiskObjective(name,"currency_amount","LGM","frozen_market","pathwise",
            plan.request.context.base_currency),plan.parameter_keys,identity,tuple(float(x) for x in derivative))
            for name,derivative in zip(("lgm_model_initial_npv","lgm_model_cva","lgm_model_dva"),derivatives,strict=True))
    immutable_profiles=tuple(tuple(tuple(float(x) for x in row) for row in matrix) for matrix in profiles)
    plan.validate_source()
    return CrossAssetModelXvaAadResult(plan.identity,plan.scenario_identity,identity,plan.model_paths.crn_identity,
        plan.model_paths.graph.values,plan.dates,plan.path_ids,nets,float(npv),tuple(cvas),tuple(dvas),*immutable_profiles,*gradients,ranges,
        plan.static_graph_bytes+plan.graph_bytes_per_path*cap,graph_workspace_bytes)


__all__=["CrossAssetModelXvaAadResult","ModelXvaGradient","PreparedCrossAssetModelXva",
         "differentiate_cross_asset_model_xva","evaluate_model_xva_slab"]
