"""Fixed native Sobol-coordinate cross-asset LGM graph and model sensitivities."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import log

import numpy as np

from ingot.numerical.cross_asset_model_graph import CrossAssetModelGraph, CrossAssetParameterKey
from ingot.exposure.array_storage import Float64Array
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.sobol_bridge import SobolBridgeStream


def model_curve_metadata(curve):
    """Snapshot even mutable metadata without retaining its mutable references."""
    return tuple(repr(getattr(curve,name,None)) for name in (
        "reference_date","day_counter","process_clock","horizon","interpolation","provenance",
        "interpolation_knots","extrapolation_policy","forward_discontinuity_dates"))


@dataclass(frozen=True, slots=True)
class PreparedCrossAssetModelPaths:
    """Matched grid, source stream, model and initial states in native order."""
    graph: CrossAssetModelGraph
    grid: SimulationGrid
    stream: SobolBridgeStream
    path_count: int
    initial_rates: tuple[tuple[str,float],...]
    initial_fx_spots: tuple[tuple[str,float],...]
    _draws: Float64Array = field(init=False,repr=False)
    _curve_receipt: tuple = field(init=False,repr=False)
    crn_identity: str = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if (not isinstance(self.graph,CrossAssetModelGraph) or not isinstance(self.grid,SimulationGrid)
                or not isinstance(self.stream,SobolBridgeStream) or type(self.path_count) is not int
                or not 0<self.path_count<=len(self.stream.path_ids)):
            raise ValueError("ordered native model, grid and stream required")
        spec=self.graph.spec
        if (self.grid.model_clock!=spec.process_clock or self.stream.model_times!=self.grid.model_times
                or self.stream.factor_order!=spec.factor_order or not spec.rate_curves and spec.fx_factors):
            raise ValueError("cross-asset graph, grid, curves and stream identity differ")
        initial_rates=tuple((code,float(value)) for code,value in self.initial_rates)
        initial_fx_spots=tuple((pair,float(value)) for pair,value in self.initial_fx_spots)
        if (tuple(code for code,_ in initial_rates)!=spec.currencies or
                tuple(pair for pair,_ in initial_fx_spots)!=tuple(f.pair for f in spec.fx_factors)
                or any(not np.isfinite(value) for _,value in (*initial_rates,*initial_fx_spots))
                or any(value<=0 for _,value in initial_fx_spots)):
            raise ValueError("ordered explicit initial rates and oriented FX spots required")
        object.__setattr__(self,"initial_rates",initial_rates)
        object.__setattr__(self,"initial_fx_spots",initial_fx_spots)
        draws=self.stream.draws(path_count=self.path_count)
        object.__setattr__(self,"_draws",Float64Array.from_values(draws,draws.shape,name="ordered native Brownian draws"))
        payload=repr((self.grid.model_times,self.stream.algorithm,self.stream.seed,self.stream.factor_order,
                      self.stream.full_factor_order,self.stream.path_ids[:self.path_count])).encode()
        object.__setattr__(self,"crn_identity",sha256(payload+draws.tobytes()).hexdigest())
        # The CRN identity intentionally remains stable under market/model bumps.
        # Bind the separate path-plan identity to actual carry evaluations and
        # initial levels, rather than claiming these belong to the random stream.
        curve_coordinates=self._current_curve_receipt()
        object.__setattr__(self,"_curve_receipt",curve_coordinates)
        identity=(self.graph.identity,self.crn_identity,self.grid,initial_rates,initial_fx_spots,curve_coordinates)
        object.__setattr__(self,"identity",sha256(repr(identity).encode()).hexdigest())

    def _current_curve_receipt(self):
        receipt=tuple((ccy,model_curve_metadata(curve),
            tuple(float(curve.discount(t)) for t in self.grid.model_times))
            for ccy,curve in self.graph.spec.rate_curves)
        if any(not np.isfinite(value) or value<=0 for _,_,row in receipt for value in row):
            raise ValueError("path-plan curve discounts must be finite and positive")
        return receipt

    def validate_source(self):
        """Fail closed if even a mutable closure changes the frozen curve receipt."""
        if self._current_curve_receipt()!=self._curve_receipt:
            raise ValueError("source curve receipt changed after model-path preparation")

    @property
    def draws(self):
        """Fresh read-only metadata view over the exact immutable CRNs."""
        return self._draws.array

    @property
    def factor_order(self):
        return self.graph.spec.factor_order

    @property
    def path_ids(self):
        return self.stream.path_ids[:self.path_count]

    def evaluate(self, parameters=None, *, start=0, stop=None):
        """Return [date,factor,path] graph on one exact contiguous native slab."""
        import torch
        self.validate_source()
        stop=self.path_count if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0<=start<stop<=self.path_count:
            raise ValueError("model graph requires a nonempty contiguous path range")
        count=stop-start
        p=self.graph.torch_vector(requires_grad=False) if parameters is None else parameters
        if p.device.type!="cpu" or p.dtype!=torch.float64 or p.shape!=(len(self.graph.keys),):
            raise ValueError("cross-asset model path graph requires ordered CPU float64 parameters")
        initial=torch.tensor([v for _,v in self.initial_rates]+[log(v) for _,v in self.initial_fx_spots],dtype=p.dtype)
        state=initial[:,None].expand(-1,count)
        rows=[state]
        draws=torch.tensor(np.array(self.draws[:,:,start:stop],copy=True),dtype=p.dtype)
        n_rates=len(self.graph.spec.currencies)
        for step,(left,right) in enumerate(zip(self.grid.model_times,self.grid.model_times[1:])):
            mean,covariance=self.graph.transition(left,right,p)
            factor=self.graph.factor(covariance)
            innovation=factor@draws[step]
            changes=self.graph.loading_batch(right,p)-self.graph.loading_batch(left,p)
            fx=[]
            for i,fx_factor in enumerate(self.graph.spec.fx_factors):
                foreign=self.graph.spec.currencies.index(fx_factor.base_currency)
                quote=self.graph.spec.currencies.index(fx_factor.quote_currency)
                fx.append(changes[quote]*state[quote]-changes[foreign]*state[foreign])
            drift=torch.cat((torch.zeros((n_rates,count),dtype=p.dtype), torch.stack(fx))) if fx else torch.zeros_like(state)
            state=state+mean[:,None]+innovation+drift
            rows.append(state)
        self.validate_source()
        return torch.stack(rows)

    def native_values(self):
        """Independent existing NumPy simulation, not a second AAD implementation."""
        self.validate_source()
        native=simulate_cross_asset_paths(self.graph.spec,self.grid,self.stream,self.path_count,
            initial_rate_states=dict(self.initial_rates),initial_fx_spots=dict(self.initial_fx_spots))
        self.validate_source()
        return np.stack([
            native.rate(code) for code in self.graph.spec.currencies]+[
            native.fx_log_spot(f.pair) for f in self.graph.spec.fx_factors],axis=1)


@dataclass(frozen=True, slots=True)
class CrossAssetModelRiskResult:
    """First derivatives of an explicitly specified smooth native state functional."""
    objective: float
    parameter_keys: tuple[CrossAssetParameterKey,...]
    gradient: tuple[float,...]
    model_identity: str
    crn_identity: str
    path_plan_identity: str
    objective_identity: str
    factor_order: tuple[str,...]
    path_ids: tuple[int,...]


def differentiate_cross_asset_state_risk(plan: PreparedCrossAssetModelPaths, weights) -> CrossAssetModelRiskResult:
    """AAD weighted state functional, with independent native forward gate.

    ``weights`` is an explicit [date,factor,path] linear cotangent; no source
    quote is silently treated as a calibrated parameter. A product graph may
    instead call plan.evaluate(parameters) directly and place its own smooth
    conditional cash-flow/payoff computation above that graph.
    """
    import torch
    if not isinstance(plan,PreparedCrossAssetModelPaths):
        raise TypeError("prepared cross-asset model paths required")
    leaf=plan.graph.torch_vector()
    values=plan.evaluate(leaf)
    weights=np.asarray(weights,dtype=np.float64)
    if weights.shape!=tuple(values.shape) or not np.isfinite(weights).all():
        raise ValueError("state objective weights must match exact date/factor/path axes")
    native=plan.native_values()
    actual=values.detach().numpy()
    if not np.allclose(actual,native,rtol=1e-10,atol=1e-12):
        raise ArithmeticError("model path graph differs from the independent native CRN forward")
    objective=torch.sum(values*torch.tensor(weights,dtype=leaf.dtype))
    gradient,=torch.autograd.grad(objective,leaf)
    if not bool(torch.isfinite(gradient).all()):
        raise ArithmeticError("nonfinite model parameter gradient")
    objective_identity=sha256(plan.identity.encode()+np.ascontiguousarray(weights).tobytes()).hexdigest()
    return CrossAssetModelRiskResult(float(objective.detach()),plan.graph.keys,
        tuple(float(value) for value in gradient.detach().numpy()),plan.graph.identity,
        plan.crn_identity,plan.identity,objective_identity,plan.factor_order,plan.path_ids)
