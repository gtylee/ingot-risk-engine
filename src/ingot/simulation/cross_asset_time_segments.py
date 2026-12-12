"""Common rate and FX parameter breakpoints of the cross-asset integrator."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cross_asset_lgm import CrossAssetLgmSpec


def cross_asset_time_segments(spec: CrossAssetLgmSpec, start: float, end: float) -> tuple[float, ...]:
    edges = {start, end}
    for _, params in spec.rate_params:
        edges.update(t for t in (*params.alpha_times, *params.kappa_times) if start < t < end)
    for factor in spec.fx_factors:
        edges.update(t for t in factor.sigma_times if start < t < end)
    return tuple(sorted(edges))
