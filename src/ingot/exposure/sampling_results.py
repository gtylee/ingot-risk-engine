"""Immutable path-budget receipts and exposure measure results."""
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.domain.exposure_request import PFE
from ingot.exposure.kernels import TradeMarkCube, NettingAssignments
from ingot.exposure.weighted_estimation import PFEDiagnostic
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
