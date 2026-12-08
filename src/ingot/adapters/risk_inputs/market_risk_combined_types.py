"""Typed source-bound risk contributions, semantic axes and par matrices."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class CombinedRiskAxis:
    """One actual semantic market axis and its native display conventions."""
    shift: ResolvedShift
    base_value: float
    actual_shift: float
    reported_base: float
    reported_shift: float
    scopes: tuple[str, ...]

    def __post_init__(self):
        if (any(not isfinite(v) for v in (self.base_value, self.actual_shift, self.reported_base,
                                           self.reported_shift))
                or self.actual_shift <= 0 or self.reported_shift < 0 or not self.scopes):
            raise UnsupportedSensitivityError("invalid combined risk factor state")


@dataclass(frozen=True, slots=True)
class CombinedParBlockEvidence:
    scope: str
    keys: tuple[RiskFactorKey, ...]
    dependency_proof: str


@dataclass(frozen=True, slots=True)
class CombinedParMatrix:
    """Computed dependency-closed block matrix, not a fabricated mixed solve."""
    raw_keys: tuple[RiskFactorKey, ...]
    par_keys: tuple[RiskFactorKey, ...]
    values: tuple[tuple[float, ...], ...]
    par_rates: Mapping[RiskFactorKey, float]
    shifts: tuple[ResolvedShift, ...]
    blocks: tuple[CombinedParBlockEvidence, ...]

    def __post_init__(self):
        raw, par = self.raw_keys, self.par_keys
        if (not raw or len(raw) != len(set(raw)) or set(raw) != set(par) or len(raw) != len(par)
                or len(set(par)) != len(par) or set(self.par_rates) != set(par)
                or tuple(s.key for s in self.shifts) != raw
                or any(not isfinite(v) for v in self.par_rates.values())):
            raise UnsupportedSensitivityError("combined par matrix axes must match explicit source quotes")
        matrix = np.asarray(self.values, dtype=float)
        if matrix.shape != (len(raw), len(par)) or not np.isfinite(matrix).all():
            raise UnsupportedSensitivityError("combined par matrix shape or values invalid")
        covered = tuple(k for block in self.blocks for k in block.keys)
        if len(covered) != len(set(covered)) or set(covered) != set(raw):
            raise UnsupportedSensitivityError("combined par block evidence must cover axes exactly once")
        row_index = {key: i for i, key in enumerate(raw)}
        col_index = {key: i for i, key in enumerate(par)}
        for block in self.blocks:
            own = set(block.keys)
            outside = set(raw) - own
            if outside:
                rows = [row_index[k] for k in own]
                cols = [col_index[k] for k in outside]
                if np.any(matrix[np.ix_(rows, cols)] != 0.):
                    raise UnsupportedSensitivityError("par blocks contain unproved cross dependencies")
        condition = np.linalg.cond(matrix)
        if not isfinite(condition) or condition > 1e10:
            raise UnsupportedSensitivityError("combined source par matrix is ill-conditioned")
        object.__setattr__(self, "par_rates", MappingProxyType(dict(self.par_rates)))


@dataclass(frozen=True, slots=True)
class CombinedRiskTrade:
    scope: str
    trade_id: str
    currency: str
    base_to_trade: float
    repricing: RepricingResult
    par_deltas: Mapping[RiskFactorKey, float]
    par_shifts: tuple[ResolvedShift, ...]
    computed_raw_keys: tuple[RiskFactorKey, ...]
    source_invariant_keys: tuple[RiskFactorKey, ...] = ()
    deferred_dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        raw = {f.shift.key for f in self.repricing.factors}
        computed = set(self.computed_raw_keys)
        invariant = set(self.source_invariant_keys)
        if (computed & invariant or raw != computed | invariant or not self.trade_id or not self.scope
                or not isfinite(self.base_to_trade) or self.base_to_trade <= 0
                or set(self.par_deltas) != {s.key for s in self.par_shifts}
                or any(not isfinite(v) for v in self.par_deltas.values())):
            raise UnsupportedSensitivityError("combined trade risk coverage or axes inconsistent")
        object.__setattr__(self, "par_deltas", MappingProxyType(dict(self.par_deltas)))
