"""Independent Gaussian LGM and cross-currency scenario kernels.

This module generates factor scenarios only. It does not calibrate models or
construct scenario discount/forward curves for valuation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import exp, isfinite, sqrt
from types import MappingProxyType
from typing import Mapping, Protocol

import numpy as np


class DiscountCurve(Protocol):
    """Continuous-time curve interface; implementations must not snap time to dates."""
    def discount(self, time: float) -> float: ...
    def instantaneous_forward(self, time: float) -> float: ...


def _piecewise(times: tuple[float, ...], values: tuple[float, ...], t: float) -> float:
    i = int(np.searchsorted(times, t, side="right"))
    return values[i]


@dataclass(frozen=True, slots=True)
class LGMParams:
    """Piecewise constant volatility and mean reversion in model time."""
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    kappa_times: tuple[float, ...]
    kappa_values: tuple[float, ...]
    shift: float = 0.0
    scaling: float = 1.0

    def __post_init__(self):
        for name in ("alpha_times", "alpha_values", "kappa_times", "kappa_values"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        for name, knots, values in (("alpha", self.alpha_times, self.alpha_values), ("kappa", self.kappa_times, self.kappa_values)):
            if len(values) != len(knots) + 1 or any(not isfinite(x) for x in (*knots, *values)):
                raise ValueError(f"{name} needs finite knots and one more value than knots")
            if any(x <= 0 for x in knots) or any(b <= a for a, b in zip(knots, knots[1:])):
                raise ValueError(f"{name} knots must be strictly increasing and positive")
        if any(x < 0 for x in self.alpha_values) or not isfinite(self.shift) or not isfinite(self.scaling) or self.scaling <= 0:
            raise ValueError("alpha must be non-negative; shift finite and scaling positive")

    @classmethod
    def constant(cls, alpha: float, kappa: float, shift: float = 0, scaling: float = 1):
        return cls((), (float(alpha),), (), (float(kappa),), float(shift), float(scaling))


class LGM1F:
    """One-factor LGM with exact piecewise Gaussian variance and bond formulas."""
    def __init__(self, params: LGMParams):
        self.params = params

    def zeta(self, t: float) -> float:
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.alpha_times, self.params.alpha_values
        edges = sorted({0.0, t, *(k for k in knots if 0 < k < t)})
        total = 0.0
        for a, b in zip(edges, edges[1:]):
            if b <= a: continue
            total += self.params.alpha_values[int(np.searchsorted(knots, a, side="right"))]**2 * (b-a)
        return total / self.params.scaling**2

    def H(self, t: float) -> float:
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.kappa_times, self.params.kappa_values
        edges = sorted({0.0, t, *(k for k in knots if 0 < k < t)})
        acc = 0.0
        for a, b in zip(edges, edges[1:]):
            k = vals[int(np.searchsorted(knots, a, side="right"))]
            acc += exp(-sum(vals[j] * (min(b, knots[j]) - (0 if j == 0 else knots[j-1])) for j in range(int(np.searchsorted(knots, a, side="left")))) ) * 0 if False else 0
        # H = shift + integral_0^t exp(-integral_0^u kappa(s) ds) du.
        integral_k = 0.0
        result = 0.0
        for a, b in zip(edges, edges[1:]):
            k = vals[int(np.searchsorted(knots, a, side="right"))]
            base = exp(-integral_k)
            result += base * (b-a if abs(k) < 1e-12 else -np.expm1(-k*(b-a))/k)
            integral_k += k*(b-a)
        return self.params.shift + self.params.scaling * result

    def conditional_bond(self, t: float, maturity: float, x_t, curve: DiscountCurve):
        if maturity < t: raise ValueError("bond maturity must be at or after valuation time")
        if maturity == t: return np.ones_like(np.asarray(x_t, dtype=float))
        p0t, p0T = curve.discount(t), curve.discount(maturity)
        if p0t <= 0 or p0T <= 0: raise ValueError("discount curve must be positive")
        ht, hT, zt = self.H(t), self.H(maturity), self.zeta(t)
        return (p0T/p0t) * np.exp(-(hT-ht)*np.asarray(x_t) - 0.5*(hT*hT-ht*ht)*zt)

    def numeraire(self, t: float, x_t, curve: DiscountCurve):
        p = curve.discount(t)
        if p <= 0: raise ValueError("discount curve must be positive")
        h = self.H(t)
        return np.exp(h*np.asarray(x_t) + 0.5*h*h*self.zeta(t))/p


@dataclass(frozen=True, slots=True)
class SimulationGrid:
    """Calendar observation dates and independent year-fraction model times."""
    calendar_dates: tuple[date, ...]
    model_times: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "calendar_dates", tuple(self.calendar_dates))
        object.__setattr__(self, "model_times", tuple(float(t) for t in self.model_times))
        if not self.calendar_dates or len(self.calendar_dates) != len(self.model_times): raise ValueError("calendar_dates and model_times must be non-empty and equal length")
        if any(isinstance(d, datetime) or not isinstance(d, date) for d in self.calendar_dates): raise ValueError("grid calendar entries must be dates")
        if any(b <= a for a,b in zip(self.calendar_dates, self.calendar_dates[1:])): raise ValueError("calendar dates must strictly increase")
        if any(not isfinite(t) or t < 0 for t in self.model_times) or any(b <= a for a,b in zip(self.model_times, self.model_times[1:])): raise ValueError("model times must be finite, non-negative and strictly increasing")
        if self.model_times[0] != 0: raise ValueError("first model time must be zero")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    paths: int
    seed: int
    rng: str = "PCG64"
    antithetic: bool = False

    def __post_init__(self):
        if not isinstance(self.paths, int) or self.paths <= 0: raise ValueError("paths must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0: raise ValueError("seed must be a non-negative integer")
        if self.rng.upper() not in {"PCG64", "MT19937"}: raise ValueError("supported RNGs are PCG64 and MT19937")

    def generator(self):
        bitgen = np.random.PCG64(self.seed) if self.rng.upper() == "PCG64" else np.random.MT19937(self.seed)
        return np.random.Generator(bitgen)


@dataclass(frozen=True, slots=True)
class MultiCcyLgmParams:
    ir_params: Mapping[str, LGMParams]
    fx_vols: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    correlation: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        ir = {k.upper(): v for k,v in self.ir_params.items()}
        fx = {k.upper().replace("-", "/"): (tuple(float(t) for t in v[0]), tuple(float(x) for x in v[1])) for k,v in self.fx_vols.items()}
        if not ir: raise ValueError("at least one IR currency is required")
        for pair,(knots, vols) in fx.items():
            parts=pair.split("/")
            if len(parts)!=2 or any(len(x)!=3 for x in parts) or len(vols)!=len(knots)+1 or any(x<0 or not isfinite(x) for x in (*knots,*vols)) or any(b<=a for a,b in zip(knots,knots[1:])): raise ValueError(f"invalid FX volatility specification {pair}")
        labels=tuple([f"IR:{c}" for c in sorted(ir)]+[f"FX:{p}" for p in sorted(fx)])
        corr=np.asarray(self.correlation,dtype=float)
        if corr.shape!=(len(labels),len(labels)) or not np.isfinite(corr).all() or not np.allclose(corr,corr.T,atol=1e-12,rtol=0) or not np.allclose(np.diag(corr),1,atol=1e-12,rtol=0): raise ValueError("correlation must be finite, symmetric and unit diagonal")
        if np.linalg.eigvalsh(corr)[0] < -1e-12: raise ValueError("correlation must be positive semidefinite")
        for knots, _ in fx.values():
            if any(t <= 0 for t in knots): raise ValueError("FX volatility knots must be positive")
        object.__setattr__(self,"ir_params",MappingProxyType(ir)); object.__setattr__(self,"fx_vols",MappingProxyType(fx)); object.__setattr__(self,"correlation",tuple(map(tuple,corr)))


@dataclass(frozen=True, slots=True)
class ScenarioPaths:
    rate_states: Mapping[str, np.ndarray]
    fx_spots: Mapping[str, np.ndarray]
    numeraires: Mapping[str, np.ndarray]
    grid: SimulationGrid


def build_process_time_grid(mandatory_times, steps_per_year: int = 0) -> np.ndarray:
    """Refine model times using the mandatory-boundary convention of ORE TimeGrid."""
    steps_per_year = int(steps_per_year)
    mandatory = np.asarray(tuple(float(x) for x in mandatory_times), dtype=float)
    if steps_per_year < 0: raise ValueError("steps_per_year must be non-negative")
    if mandatory.ndim != 1 or mandatory.size == 0 or not np.isfinite(mandatory).all() or np.any(mandatory < 0) or np.any(np.diff(mandatory) <= 0):
        raise ValueError("mandatory_times must be finite, non-negative, non-empty and strictly increasing")
    if mandatory[0] > 0: mandatory = np.concatenate(([0.], mandatory))
    if mandatory.size == 1: return mandatory
    n = max(int(np.floor(steps_per_year*mandatory[-1]+1)), 1)
    dt_max = mandatory[-1]/n
    result, period_begin = [0.], 0.
    for end in mandatory:
        end = float(end)
        if end <= 0: continue
        count = max(int(np.floor((end-period_begin)/dt_max+.5)), 1)
        dt = (end-period_begin)/count
        result.extend(period_begin+j*dt for j in range(1,count+1))
        period_begin=end
    return np.asarray(result)


def simulate(params: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve], spots: Mapping[str,float], grid: SimulationGrid, config: SimulationConfig, initial_rate_states: Mapping[str,float] | None = None) -> ScenarioPaths:
    """Simulate correlated LGM states and lognormal FX spots under the stated base-numeraire convention."""
    ir=tuple(sorted(params.ir_params)); fx=tuple(sorted(params.fx_vols)); labels=tuple([f"IR:{c}" for c in ir]+[f"FX:{p}" for p in fx]); corr=np.asarray(params.correlation)
    if set(curves.keys()) < set(ir): raise ValueError("explicit discount and instantaneous-forward curves are required for every IR currency")
    fx_ccys = {ccy for pair in fx for ccy in pair.split("/")}
    if not fx_ccys.issubset(curves): raise ValueError("explicit curves are required for both currencies of every FX pair")
    spotmap={k.upper().replace("-","/"):float(v) for k,v in spots.items()}
    if any(p not in spotmap or spotmap[p]<=0 for p in fx): raise ValueError("positive initial spot required for every configured FX pair")
    rng=config.generator(); n=len(grid.model_times); m=config.paths; d=len(labels)
    rate={c:np.zeros((n,m)) for c in ir}; logfx={p:np.zeros((n,m)) for p in fx}
    for c in ir: rate[c][0]=float((initial_rate_states or {}).get(c,0.0))
    for p in fx: logfx[p][0]=np.log(spotmap[p])
    half=(m+1)//2 if config.antithetic else m
    root=np.linalg.eigh(corr); chol=root[1]@np.diag(np.sqrt(np.maximum(root[0],0)))
    models={c:LGM1F(params.ir_params[c]) for c in ir}
    for i,(t0,t1) in enumerate(zip(grid.model_times,grid.model_times[1:])):
        z=rng.standard_normal((d,half)); z=chol@z
        if config.antithetic: z=np.concatenate((z,-z),axis=1)[:,:m]
        for j,c in enumerate(ir):
            dz=models[c].zeta(t1)-models[c].zeta(t0)
            if dz < -1e-13: raise ValueError("non-monotone LGM variance clock")
            rate[c][i+1]=rate[c][i]+sqrt(max(dz,0))*z[j]
        for j,p in enumerate(fx,start=len(ir)):
            base,quote=p.split("/"); knots,vols=params.fx_vols[p]; sigma=_piecewise(knots,vols,(t0+t1)/2)
            carry=curves[quote].instantaneous_forward((t0+t1)/2)-curves[base].instantaneous_forward((t0+t1)/2)
            logfx[p][i+1]=logfx[p][i]+(carry-0.5*sigma*sigma)*(t1-t0)+sigma*sqrt(t1-t0)*z[j]
    fxout={p:np.exp(v) for p,v in logfx.items()}; nums={c:models[c].numeraire(t,rate[c][i],curves[c]) for c in ir for i,t in []}
    nums={c:np.vstack([models[c].numeraire(t,rate[c][i],curves[c]) for i,t in enumerate(grid.model_times)]) for c in ir}
    for arr in (*rate.values(),*fxout.values(),*nums.values()): arr.setflags(write=False)
    return ScenarioPaths(MappingProxyType(rate),MappingProxyType(fxout),MappingProxyType(nums),grid)


__all__=["DiscountCurve","LGMParams","LGM1F","MultiCcyLgmParams","SimulationGrid","SimulationConfig","ScenarioPaths","build_process_time_grid","simulate"]
