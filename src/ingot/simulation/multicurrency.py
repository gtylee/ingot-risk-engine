"""Joint IR/FX model specification and exact covariance helpers."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .lgm import LGMParams


def _piecewise(times: tuple[float, ...], values: tuple[float, ...], t: float) -> float:
    i = int(np.searchsorted(times, t, side="right"))
    return values[i]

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

def model_spec_fingerprint(params: MultiCcyLgmParams) -> str:
    """Fingerprint the complete IR/FX volatility and correlation specification."""
    if not isinstance(params, MultiCcyLgmParams):
        raise ValueError("expected immutable MultiCcyLgmParams")
    return sha256(repr(params).encode("utf-8")).hexdigest()

def _integrated_covariance(a: LGMParams, b: LGMParams, t0: float, t1: float, rho: float) -> float:
    """Exact rho integral(alpha_a alpha_b) over the union of volatility knots."""
    edges = sorted({t0, t1, *(t for t in a.alpha_times if t0 < t < t1), *(t for t in b.alpha_times if t0 < t < t1)})
    total = 0.0
    for left, right in zip(edges, edges[1:]):
        aa = _piecewise(a.alpha_times, a.alpha_values, left) / a.scaling
        ab = _piecewise(b.alpha_times, b.alpha_values, left) / b.scaling
        total += rho * aa * ab * (right-left)
    return total
