"""One exact native LGM valuation experiment, shared by exposure/credit measures."""
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from statistics import NormalDist
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.cashflows.native_path_book import compile_native_swap_path_book
from ingot.domain.exposure_request import (
    CVA, DVA, EPE, ENE, PFE, ExposureRequest, DefensiveImportanceSampling,
)
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.kernels import TradeMarkCube, NettingAssignments, cva_dva_endpoint_values
from ingot.exposure.native import raw_mark_cube
from ingot.exposure.weighted_estimation import (
    PFEDiagnostic, defensive_draws, estimate_pfe, fit_direction,
)
from ingot.market.native_recipes import resolve_native_curves
from ingot.native_scenarios import (
    prepare_native_lgm_market, _bindings, _netting, native_credit_inputs,
)
from ingot.products.swap_capability import SWAP
from ingot.simulation.explicit_gaussian_stream import ExplicitGaussianStream
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class ExposureSamplingReceipt:
    requested_paths: int
    pilot_paths: int
    production_paths: int
    status: str
    path_ids: tuple[int, ...]
    likelihood_weights: tuple[float, ...]
    effective_sample_size: float
    mean_likelihood_weight: float
    anchor_date: date | None
    anchor_netting_set: str | None
    proposal_shift: tuple[float, ...]
    nominal_weight: float
    seed: int

    def __post_init__(self):
        w=np.asarray(self.likelihood_weights,dtype=float)
        if (self.total_valued_paths!=self.requested_paths or self.production_paths!=len(w)
                or self.path_ids!=tuple(range(self.pilot_paths,self.requested_paths))
                or np.any(~np.isfinite(w)) or np.any(w<=0) or not 0<self.nominal_weight<=1
                or np.any(w>1/self.nominal_weight+1e-12)
                or not np.isfinite(self.proposal_shift).all()):
            raise ValueError("invalid exposure sampling identity or likelihood weights")
        if (not np.isclose(self.effective_sample_size,w.sum()**2/(w@w),rtol=1e-13)
                or not np.isclose(self.mean_likelihood_weight,w.mean(),rtol=1e-13)):
            raise ValueError("exposure sampling diagnostics do not match likelihood weights")

    @property
    def total_valued_paths(self):
        return self.pilot_paths + self.production_paths


@dataclass(frozen=True, slots=True)
class PFEResult:
    request: PFE
    values: tuple[float, ...]
    diagnostics: tuple[PFEDiagnostic, ...]


@dataclass(frozen=True, slots=True)
class ExposureMeasureResult:
    epe: tuple[float, ...] | None
    ene: tuple[float, ...] | None
    pfe: tuple[PFEResult, ...]
    cva: float | None
    dva: float | None


@dataclass(frozen=True, slots=True)
class ExposureResult:
    """Raw production cube and measures with one likelihood weight per path.

    EPE/ENE/PFE dates are the caller's requested observations. CVA/DVA use
    every exact fixing/payment event date and the LGM numeraire once.
    """

    observation_dates: tuple[date, ...]
    simulation: ScenarioPaths
    raw_cube: TradeMarkCube
    assignments: NettingAssignments
    sampling: ExposureSamplingReceipt
    by_netting_set: Mapping[str, ExposureMeasureResult]
    measure_description: str = "existing domestic LGM simulation measure; uncollateralized raw net marks"

    def __post_init__(self):
        if (self.raw_cube.identity != self.simulation.identity
                or self.raw_cube.path_ids != self.sampling.path_ids
                or self.sampling.total_valued_paths != self.sampling.requested_paths
                or len(self.sampling.likelihood_weights) != len(self.raw_cube.path_ids)
                or self.raw_cube.trade_ids != self.assignments.trade_ids
                or set(self.by_netting_set)!=set(self.assignments.netting_sets)
                or not set(self.observation_dates)<=set(self.raw_cube.dates)):
            raise ValueError("exposure result identities and valuation budget must match")
        object.__setattr__(self,"by_netting_set",MappingProxyType(dict(self.by_netting_set)))


def _exact_marks(prepared, native, flows, normals, *, start, algorithm):
    """Inject independent innovations into the ordinary source-bound exact pricer."""
    count=len(normals)
    ids=tuple(range(start,start+count))
    stream=ExplicitGaussianStream(native.scenario.seed,prepared.grid.model_times,
        prepared.spec.factor_order,ids,algorithm,normals)
    fingerprint=sha256(
        prepared.model_spec_fingerprint.encode() + algorithm.encode()
        + repr(ids).encode() + stream.normals.tobytes()).hexdigest()
    identity=replace(prepared.paths_identity,run_id=f"native-lgm:{fingerprint}",path_ids=ids)
    plan=replace(prepared,stream=stream,paths_identity=identity,model_spec_fingerprint=fingerprint)
    market,_=plan.generate()
    # Use the same product capability and resolved bindings as the public
    # staged API, without making the sampling kernel depend on its façade.
    marks=SWAP.invoke("value_on_states", _bindings(native, flows, market)).marks
    return market.paths, marks


def _net_marks(marks, assignments, netting):
    ids=tuple(trade for trade,ns in zip(assignments.trade_ids,assignments.netting_sets) if ns==netting)
    if len(ids)==1:
        return np.asarray(marks[ids[0]])
    # Sum signed trade marks before positive/negative parts. No per-trade PFE
    # approximation or collateral netting is permitted.
    return np.add.reduce([marks[trade] for trade in ids], dtype=np.float64)


def _anchor(request, prepared, pilot_marks, assignments, normals):
    policy=request.sampling
    dates=prepared.grid.calendar_dates
    selections=(request.observation_dates[1:] if policy.anchor_date is None else (policy.anchor_date,))
    if any(day not in request.observation_dates[1:] for day in selections):
        raise ValueError("importance anchor must be a future requested observation date")
    nets=tuple(dict.fromkeys(assignments.netting_sets)) if policy.anchor_netting_set is None else (policy.anchor_netting_set,)
    if any(net not in assignments.netting_sets for net in nets):
        raise ValueError("importance anchor must name a legal netting set")
    candidates=[]
    for net in nets:
        netted=_net_marks(pilot_marks,assignments,net)
        for day in selections:
            offset=dates.index(day)
            x=netted[offset]
            candidates.append((float(np.quantile(np.maximum(x,0.),policy.tail_quantile)),net,day,offset,x))
    # The anchor is a frozen pilot choice, independent of production and
    # independent of the measures selected in the request.
    _,net,day,offset,marks=max(candidates,key=lambda row:row[0])
    causal=normals[:,:offset]
    direction=fit_direction(causal,marks,np.ones(len(normals)))
    shift=np.zeros(normals.shape[1])
    if direction is not None:
        shift[:offset]=NormalDist().inv_cdf(policy.tail_quantile)*direction
    return shift,net,day


def run_exposure(request: ExposureRequest) -> ExposureResult:
    if not isinstance(request,ExposureRequest):
        raise TypeError("ExposureRequest required")
    native=request.analytics_request(path_count=request.paths)
    if (native.model.currencies!=(native.context.base_currency,) or native.model.fx_factors
            or any(not isinstance(t,Swap) for t in native.portfolio.trades)):
        raise UnsupportedAnalyticsError("exposure sampling requires a single-currency native LGM swap portfolio")
    # Explicitly restrict this first sampling route to term/fixed swaps. The
    # exact ordinary route remains available for other product/collateral APIs.
    book=compile_native_swap_path_book(native.portfolio.trades,native.settings,
        native.market.index_conventions,allow_overnight=False)
    flows=book.term_cashflows
    built,_=resolve_native_curves(native.market)
    curves={key:curve.resolve(native.context.asof) for key,curve in built.items()}
    prepared=prepare_native_lgm_market(native,flows,curves,initial_fx_spots={})
    assignments=_netting(native)
    dates=prepared.grid.calendar_dates
    # Validate credit before expending the path budget.
    credits=(native_credit_inputs(native,dates,prepared.grid.model_clock,assignments.netting_sets)
             if request.credit is not None else {})
    dimension=len(prepared.grid.model_times)-1
    # Disjoint, reproducible RNG streams; pilot decisions never use estimation data.
    streams=np.random.SeedSequence(request.seed).spawn(2)
    policy=request.sampling
    pilot_count=0
    shift=np.zeros(dimension)
    anchor_net=None
    anchor_day=None
    nominal_weight=1.
    status="nominal"
    rng=np.random.default_rng(streams[1])
    if isinstance(policy,DefensiveImportanceSampling):
        if policy.anchor_date is not None and policy.anchor_date not in request.observation_dates[1:]:
            raise ValueError("importance anchor must be a future requested observation date")
        if policy.anchor_netting_set is not None and policy.anchor_netting_set not in assignments.netting_sets:
            raise ValueError("importance anchor must name a legal netting set")
        pilot_count=policy.pilot_paths
        pilot=np.random.default_rng(streams[0]).standard_normal((pilot_count,dimension))
        _,pilot_marks=_exact_marks(prepared,native,flows,pilot,start=0,algorithm="iid-nominal-pilot-v1")
        shift,anchor_net,anchor_day=_anchor(request,prepared,pilot_marks,assignments,pilot)
        del pilot,pilot_marks
        if np.any(shift):
            nominal_weight=policy.nominal_weight
            status="defensive_importance"
        else:
            status="nominal_after_degenerate_pilot"
    n=request.paths-pilot_count
    if nominal_weight<1:
        normals,weights=defensive_draws(rng,n,shift,nominal_weight)
    else:
        normals=rng.standard_normal((n,dimension))
        weights=np.ones(n)
    ess=float(weights.sum()**2/(weights@weights))
    if isinstance(policy,DefensiveImportanceSampling) and ess/n<policy.minimum_ess_fraction:
        raise ArithmeticError("importance likelihood ESS below configured floor; budget not rerun")
    paths,marks=_exact_marks(prepared,native,flows,normals,start=pilot_count,
        algorithm=f"iid-{status}-production-v1")
    raw=raw_mark_cube(paths=paths,marks=marks,trade_ids=assignments.trade_ids)
    receipt=ExposureSamplingReceipt(request.paths,pilot_count,n,status,paths.path_ids,
        tuple(float(w) for w in weights),ess,float(weights.mean()),anchor_day,anchor_net,
        tuple(float(s) for s in shift),nominal_weight,request.seed)
    observations=tuple(dates.index(day) for day in request.observation_dates)
    wants_epe=any(isinstance(m,EPE) for m in request.measures)
    wants_ene=any(isinstance(m,ENE) for m in request.measures)
    wants_cva=any(isinstance(m,CVA) for m in request.measures)
    wants_dva=any(isinstance(m,DVA) for m in request.measures)
    measures=tuple(m for m in request.measures if isinstance(m,PFE))
    nums=paths.numeraires[paths.measure_currency]
    results={}
    for net in dict.fromkeys(assignments.netting_sets):
        netted=_net_marks(marks,assignments,net)
        positive=np.maximum(netted,0.)
        negative=np.maximum(-netted,0.)
        # Raw LR mean, not self-normalization; E_G[LX]=E_Q[X].
        # Valuation-time exposure is known exactly, not an uncertain Monte
        # Carlo expectation. Fixed t0 marks are never scaled by a noisy LR mass.
        if not np.allclose(netted[0],netted[0,0],atol=1e-8,rtol=1e-13):
            raise ValueError("valuation-time mark must be deterministic across paths")
        epe=tuple(float(positive[0,0] if i==0 else positive[i]@weights/n)
                  for i in observations) if wants_epe else None
        ene=tuple(float(negative[0,0] if i==0 else negative[i]@weights/n)
                  for i in observations) if wants_ene else None
        pfe=[]
        for measure in measures:
            estimates=tuple(estimate_pfe(netted[i],normals[:,:i],weights,measure.quantile,measure.method)
                            for i in observations)
            pfe.append(PFEResult(measure,tuple(row[0] for row in estimates),
                                 tuple(row[1] for row in estimates)))
        cva=dva=None
        if net in credits and (wants_cva or wants_dva):
            # The same signed net mark is divided by the existing LGM
            # numeraire exactly once; the static credit endpoint kernel
            # performs the survival/LGD integration, not another discount.
            deflated_epe=(positive/nums)@weights/n
            deflated_ene=(negative/nums)@weights/n
            cv,dv=cva_dva_endpoint_values(deflated_epe,deflated_ene,credits[net])
            cva=float(cv) if wants_cva else None
            dva=float(dv) if wants_dva else None
        results[net]=ExposureMeasureResult(epe,ene,tuple(pfe),cva,dva)
    return ExposureResult(request.observation_dates,paths,raw,assignments,receipt,results)
