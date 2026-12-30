"""ORE-compatible PFE order statistics for NumPy and optional Torch.

PFE is an output statistic, not an AAD objective.  Keep its rank convention
in one place so an optional Torch path cannot silently inherit Torch's
``round``-half-to-even behaviour.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np


def native_pfe_rank(npaths: int, quantile: float) -> int:
    """Return ORE's zero-based nearest-rank index.

    ORE uses ``floor(q * (n - 1) + 0.5)``.  This is half-up at exact ties,
    unlike ``torch.quantile(..., interpolation='nearest')``, which delegates
    to half-to-even rounding.  The returned index is deliberately independent
    of the order in which path IDs were generated.
    """
    if type(npaths) is not int or npaths <= 0:
        raise ValueError("npaths must be a positive integer")
    if not math.isfinite(float(quantile)) or not 0.0 <= float(quantile) <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    return int(math.floor(float(quantile) * (npaths - 1) + 0.5))


def native_pfe_order_statistic(
    values: Any, quantile: float, *, path_axis: int = 0,
) -> Any:
    """Select the non-negative ORE PFE order statistic along ``path_axis``.

    NumPy arrays use ``partition`` and Torch tensors use ``kthvalue`` (with a
    one-based ``k``).  Torch is imported lazily, keeping the ordinary INGOT
    installation free of that optional dependency.  The result is intended
    for PFE publication only; it is not part of the differentiable AAD graph.
    """
    if getattr(values, "ndim", 0) < 1:
        raise ValueError("PFE values must have at least one dimension")
    ndim = int(values.ndim)
    if type(path_axis) is not int:
        raise ValueError("path_axis must be an integer")
    axis = path_axis
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError("path_axis is outside the values dimensions")
    npaths = int(values.shape[axis])
    rank = native_pfe_rank(npaths, quantile)
    if isinstance(values, np.ndarray):
        if np.iscomplexobj(values):
            raise TypeError("PFE values must be real")
        selected = np.take(np.partition(values, rank, axis=axis), rank, axis=axis)
        return np.where(selected > 0.0, selected, 0.0)
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - only non-NumPy input
        raise TypeError("values must be a NumPy array or an installed Torch tensor") from exc
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a NumPy array or a Torch tensor")
    if values.is_complex():
        raise TypeError("PFE values must be real")
    selected = torch.kthvalue(values.detach(), rank + 1, dim=axis).values
    return torch.where(selected > 0.0, selected, torch.zeros_like(selected))


def native_pfe_from_path_slabs(
    slabs: Iterable[np.ndarray], npaths: int, quantile: float,
) -> np.ndarray:
    """Exact global PFE across a stream of finite [date, path] slabs.

    Keep the smaller of the bottom k+1 or top N-k values at each date. Every
    previously discarded value lies beyond the selected tail, so no
    discarded value can affect the final global nearest rank. The temporary
    partition workspace is bounded by one incoming slab plus that tail,
    independent of the number of slabs. This is not a mean of slab PFEs.
    """
    rank = native_pfe_rank(npaths, quantile)
    lower = rank + 1 <= npaths - rank
    keep = rank + 1 if lower else npaths - rank
    tail = None
    seen = 0
    for slab in slabs:
        if (not isinstance(slab, np.ndarray) or slab.ndim != 2
                or min(slab.shape) <= 0 or slab.dtype.kind not in "fiu"
                or not np.isfinite(slab).all()):
            raise ValueError("PFE slabs must be finite, real, nonempty date/path arrays")
        if tail is not None and (slab.shape[0] != tail.shape[0] or slab.dtype != tail.dtype):
            raise ValueError("PFE slabs must share date and precision axes")
        seen += slab.shape[1]
        if seen > npaths:
            raise ValueError("PFE slabs contain more paths than declared")
        scratch = slab.copy() if tail is None else np.concatenate((tail, slab), axis=1)
        width = scratch.shape[1]
        if width <= keep:
            tail = scratch
            continue
        boundary = keep - 1 if lower else width - keep
        scratch.partition(boundary, axis=1)
        # A narrow view would retain the full partition workspace.
        tail = (scratch[:, :keep] if lower else scratch[:, -keep:]).copy()
    if seen != npaths or tail is None:
        raise ValueError("PFE slab path count must exactly match the declared total")
    selected = tail.max(axis=1) if lower else tail.min(axis=1)
    return np.where(selected > 0.0, selected, 0.0)


__all__ = ["native_pfe_rank", "native_pfe_order_statistic", "native_pfe_from_path_slabs"]
