"""Two-factor Gaussian LGM in martingale coordinates, with piecewise OU vols.

The short-rate volatility sigma_i is piecewise constant; the LGM state
diffusion alpha_i(t)=sigma_i(t) exp(a_i t). This keeps the covariance
clock analytic and exactly nests constant-volatility G2++ prices, while
the simulated measure and numeraire are LGM, not money-market OU.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from hashlib import sha256
from math import exp, expm1, isfinite

import numpy as np

from ingot.conventions.daycounts import day_counter
from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter
from ingot.simulation.gaussian_integrals import integrated_decay
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream


@dataclass(frozen=True, slots=True)
class GaussianVolatility:
    """Separate explicit per-factor short-rate volatility schedules."""
    knots: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self):
        knots,values=tuple(map(float,self.knots)),tuple(map(float,self.values))
        if (len(values)!=len(knots)+1 or any(not isfinite(x) for x in (*knots,*values))
            or any(t<=0 for t in knots) or any(b<=a for a,b in zip(knots,knots[1:]))
            or any(v<0 for v in values)):
            raise ValueError("volatility requires ordered positive knots and nonnegative values")
        object.__setattr__(self,"knots",knots)
        object.__setattr__(self,"values",values)

    def at(self,t):
        return self.values[bisect_right(self.knots,t)]


@dataclass(frozen=True, slots=True)
class GaussianLgm2Parameters:
    """Fixed mean reversions/correlation, independently adaptable sigma buckets."""
    asof: date
    clock: str
    mean_reversion_a: float
    mean_reversion_b: float
    correlation: float
    volatility_a: GaussianVolatility
    volatility_b: GaussianVolatility
    provenance: str = "manual-two-factor"

    def __post_init__(self):
        if type(self.asof) is not date:
            raise ValueError("model reference date must be a calendar date")
        clock=canonical_day_counter(self.clock)
        day_counter(clock)
        if (not all(isfinite(v) for v in (self.mean_reversion_a,self.mean_reversion_b,self.correlation))
            or not 0<=self.mean_reversion_a<self.mean_reversion_b
            or not -1<self.correlation<1):
            raise ValueError("require distinct ordered nonnegative mean reversions and interior correlation")
        if any(not isinstance(v,GaussianVolatility) for v in (self.volatility_a,self.volatility_b)):
            raise TypeError("both factors require explicit volatility schedules")
        if not self.provenance:
            raise ValueError("model provenance required")
        object.__setattr__(self,"clock",clock)

    @property
    def factor_count(self):
        return 1 if all(v==0 for v in self.volatility_b.values) else 2

    @property
    def fingerprint(self):
        return sha256(repr(self).encode()).hexdigest()


@dataclass(frozen=True,slots=True,eq=False)
class GaussianLgm2:
    """Exact piecewise Gaussian state covariance and normalized LGM numeraire."""
    parameters: GaussianLgm2Parameters
    _a_buffer: bytes=field(init=False,repr=False)

    def __post_init__(self):
        if not isinstance(self.parameters,GaussianLgm2Parameters):
            raise TypeError("typed Gaussian model parameters required")
        p=self.parameters
        object.__setattr__(self,"_a_buffer",np.asarray(
            (p.mean_reversion_a,p.mean_reversion_b),dtype=np.float64).tobytes())

    @property
    def a(self):
        # Fresh array header; immutable bytes rather than an owned writable
        # array that can be flipped back to writable by the caller.
        return np.frombuffer(self._a_buffer,dtype=np.float64)

    @lru_cache(maxsize=4096)
    def _covariance(self,start:float,end:float):
        if not all(isfinite(t) for t in (start,end)) or start<0 or end<start:
            raise ValueError("invalid Gaussian covariance interval")
        p=self.parameters
        a=self.a
        edges=sorted({start,end,*(t for v in (p.volatility_a,p.volatility_b)
                                  for t in v.knots if start<t<end)})
        matrix=np.zeros((2,2))
        for left,right in zip(edges,edges[1:]):
            sigma=(p.volatility_a.at(left),p.volatility_b.at(left))
            for i in range(2):
                for j in range(i+1):
                    k=float(a[i]+a[j])
                    # exp(k*l) integral_0^(r-l) exp(k*s)ds; analytic zero
                    # reversion limit via existing stable exponential primitive.
                    value=sigma[i]*sigma[j]*exp(k*left)*integrated_decay(-k,right-left)
                    if i!=j: value*=p.correlation
                    matrix[i,j]+=value
                    if i!=j: matrix[j,i]+=value
        if not np.isfinite(matrix).all():
            raise ValueError("nonfinite Gaussian state covariance")
        return matrix.tobytes()

    def covariance(self,start:float,end:float):
        return np.frombuffer(self._covariance(float(start),float(end)),dtype=np.float64).reshape(2,2)

    @lru_cache(maxsize=4096)
    def _loading(self,time:float):
        if not isfinite(time) or time<0:
            raise ValueError("invalid Gaussian loading time")
        return np.asarray(tuple(integrated_decay(float(a),time) for a in self.a),
                          dtype=np.float64).tobytes()

    def loading(self,time:float):
        return np.frombuffer(self._loading(float(time)),dtype=np.float64)

    def _quadratic(self,h,z):
        return float(h@z@h)

    def bond(self,time:float,maturity:float,state,curve):
        """P(t,T)=P(0,T)/P(0,t) exp[-(H(T)-H(t))X - .5(H(T)'ZH(T)-H(t)'ZH(t))]."""
        if maturity<time:
            raise ValueError("bond maturity precedes valuation")
        state=np.asarray(state,dtype=float)
        if state.shape[-1:]!=(2,) or not np.isfinite(state).all():
            raise ValueError("Gaussian state must have two finite coordinates")
        ht,hT=self.loading(time),self.loading(maturity)
        z=self.covariance(0.,time)
        exponent=-(state@(hT-ht))-.5*(self._quadratic(hT,z)-self._quadratic(ht,z))
        return curve.discount(maturity)/curve.discount(time)*np.exp(exponent)

    def numeraire(self,time:float,state,curve):
        """N(t)=exp(H(t)'X+.5 H(t)'Z(t)H(t))/P(0,t), N(0)=1."""
        h=self.loading(time);z=self.covariance(0.,time)
        state=np.asarray(state,dtype=float)
        discount=float(curve.discount(time))
        if (state.shape[-1:]!=(2,) or not np.isfinite(state).all()
                or not isfinite(discount) or discount<=0):
            raise ValueError("numeraire requires finite two-factor state and positive discount")
        with np.errstate(over="ignore",under="ignore",invalid="ignore",divide="ignore"):
            result=np.exp(state@h+.5*self._quadratic(h,z))/discount
        if not np.isfinite(result).all() or np.any(result<=0):
            raise ValueError("Gaussian numeraire must be finite and positive")
        return result

    def expiry_forward_distribution(self,time):
        """Under the expiry-forward measure X is Gaussian with mean -Z H."""
        z=self.covariance(0.,time)
        return -z@self.loading(time),z


def _ordered_factor(matrix):
    """Two-dimensional exact semidefinite Cholesky; never jitter."""
    x,y,c=float(matrix[0,0]),float(matrix[1,1]),float(matrix[0,1])
    if min(x,y)<0 or abs(c)>np.sqrt(x*y)+1e-14*max(x,y,1e-300):
        raise ValueError("Gaussian transition covariance is not PSD")
    if x==0:
        return np.array(((0.,0.),(0.,np.sqrt(y))))
    l11=np.sqrt(x); l21=c/l11
    residual=y-l21*l21
    if residual < -1e-13*max(x,y,1e-300):
        raise ValueError("Gaussian transition covariance is not PSD")
    return np.array(((l11,0.),(l21,np.sqrt(max(0.,residual)))))


@dataclass(frozen=True,slots=True,init=False)
class GaussianLgm2Paths:
    """Both factor coordinates plus the common scenario/numeraire receipt."""
    scenario: ScenarioPaths
    parameter_fingerprint: str
    _state_buffer: bytes=field(repr=False)
    _state_shape: tuple[int,int,int]=field(repr=False)

    def __init__(self,scenario:ScenarioPaths,factor_states:np.ndarray,parameter_fingerprint:str):
        if not isinstance(scenario,ScenarioPaths):
            raise TypeError("typed Gaussian scenario paths required")
        states=np.asarray(factor_states,dtype=np.float64)
        shape=(len(scenario.grid.calendar_dates),len(scenario.path_ids),2)
        if (states.shape!=shape or not np.isfinite(states).all()
            or parameter_fingerprint!=scenario.model_spec_fingerprint):
            raise ValueError("two-factor states must bind the exact scenario and parameter identity")
        object.__setattr__(self,"scenario",scenario)
        object.__setattr__(self,"parameter_fingerprint",parameter_fingerprint)
        object.__setattr__(self,"_state_shape",shape)
        object.__setattr__(self,"_state_buffer",states.tobytes(order="C"))

    @property
    def factor_states(self):
        return np.frombuffer(self._state_buffer,dtype=np.float64).reshape(self._state_shape)


def simulate_gaussian_lgm2(model,curve,grid:SimulationGrid,*,currency:str,path_count:int,
                           seed:int,index_convention_identity=None,curve_fingerprints=None):
    """Seeded native Sobol exact independent increments, no time discretization."""
    if not isinstance(model,GaussianLgm2) or not isinstance(grid,SimulationGrid):
        raise TypeError("typed Gaussian model and simulation grid required")
    if type(path_count) is not int or not 0<path_count<2**32:
        raise ValueError("path count must be a positive unsigned 32-bit integer")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    p=model.parameters
    if p.asof!=grid.calendar_dates[0] or p.asof!=curve.reference_date or p.clock!=grid.model_clock:
        raise ValueError("model, valuation curve and exact-grid clock must agree")
    if not isfinite(float(curve.discount(0.))) or abs(float(curve.discount(0.))-1.)>1e-12:
        raise ValueError("initial discount curve must be normalized")
    path_ids=tuple(range(path_count))
    stream=SobolBridgeStream(seed,grid.model_times,("LGM:factor-a","LGM:factor-b"),path_ids,"lgm")
    draws=stream.draws()
    x=np.zeros((len(grid.model_times),path_count,2))
    nums=np.ones((len(grid.model_times),path_count))
    diagnostic=np.zeros_like(nums)
    for i,(t,T) in enumerate(zip(grid.model_times,grid.model_times[1:]),1):
        L=_ordered_factor(model.covariance(t,T))
        x[i]=x[i-1]+draws[i-1].T@L.T
        nums[i]=model.numeraire(T,x[i],curve)
        # Compatibility diagnostic only: the stochastic short-rate projection.
        # Never treat this single array as a sufficient state for 2F pricing.
        diagnostic[i]=x[i]@np.exp(-model.a*T)
    fingerprint=p.fingerprint
    curves=dict(curve_fingerprints or {})
    curves[currency]=curve_fingerprint(curve,grid.calendar_dates,grid.model_times)
    run_id=sha256(repr((fingerprint,tuple(sorted(curves.items())),grid,seed,path_ids,
                        index_convention_identity,stream.algorithm)).encode()).hexdigest()
    identity=ScenarioIdentity("native-lgm2:"+run_id,currency,currency,"LGM",p.asof,p.clock,path_ids)
    scenario=ScenarioPaths({currency:diagnostic},{},{currency:nums},grid,path_ids,currency,currency,
        "LGM",identity,{currency:fingerprint},fingerprint,curves,_grid_fingerprint(grid),
        index_convention_identity)
    return GaussianLgm2Paths(scenario,x,fingerprint)
