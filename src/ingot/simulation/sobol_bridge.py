"""ORE SobolBrownianBridge Gaussian increments via matching QuantLib machinery.

This is a random-stream adapter only. It does not evolve an LGM or cross-asset
process, and it does not equate their measures or factor coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import QuantLib as ql

from ingot.ore_definitions.types import Parameters


SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1 = "ql-sobol-bridge-steps-joekuo-d7-v1"


@dataclass(frozen=True, slots=True)
class SobolBridgeStream:
    """Path-major QL stream, exposed as (step, factor, path) normals.

    ``factor_order`` is an explicit process order supplied by the caller. It
    must match the bound model's state-process factor order; labels do not
    silently infer coordinates from market currencies or output rows.
    """

    seed: int
    model_times: tuple[float, ...]
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    process_role: str
    algorithm: str = SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1

    def __post_init__(self) -> None:
        if self.algorithm != SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1:
            raise ValueError("unsupported Sobol bridge algorithm")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Sobol seed must be an unsigned 32-bit integer")
        times = tuple(self.model_times)
        if len(times) < 2 or times[0] != 0 or any(
            not isinstance(t, (int, float)) or isinstance(t, bool) or not np.isfinite(t)
            for t in times
        ) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Sobol process grid must strictly increase from zero")
        factors = tuple(self.factor_order)
        if not factors or any(not isinstance(f, str) or not f.strip() for f in factors) or len(set(factors)) != len(factors):
            raise ValueError("factor order must contain unique named process factors")
        paths = tuple(self.path_ids)
        if not paths or paths != tuple(range(len(paths))):
            raise ValueError("path IDs must be contiguous source sample indices from zero")
        if self.process_role not in {"domestic_cross_asset", "lgm"}:
            raise ValueError("process role must distinguish domestic cross-asset and LGM streams")
        object.__setattr__(self, "model_times", tuple(float(t) for t in times))
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "path_ids", paths)

    @classmethod
    def from_ore_parameters(cls, parameters: Parameters, *, factor_order: tuple[str, ...],
                            process_role: str) -> SobolBridgeStream:
        if not isinstance(parameters, Parameters) or parameters.date_grid is None:
            raise ValueError("resolved ORE Parameters date grid is required")
        if parameters.sequence != "SobolBrownianBridge":
            raise ValueError("only ORE SobolBrownianBridge sequence is supported")
        if parameters.ordering != "Steps" or parameters.direction_integers != "JoeKuoD7":
            raise ValueError("unsupported ORE Sobol ordering or direction integers")
        if (parameters.close_out_lag is not None or parameters.mpor_mode != "ActualDate" or
                parameters.time_steps_per_year not in {None, 0}):
            raise ValueError("closeout or extra process time steps require a separate stream grid")
        if parameters.discretization not in {None, "Exact"}:
            raise ValueError("only the Exact process-grid stream contract is supported")
        grid = parameters.date_grid
        if grid.close_out_grid is not None:
            raise ValueError("closeout event grid is not a supported process grid")
        return cls(parameters.seed, grid.model_times, tuple(factor_order),
                   tuple(range(parameters.samples)), process_role)

    def draws(self, path_start: int = 0, path_count: int | None = None) -> np.ndarray:
        """Replay QL paths from seed and return a read-only requested slice."""
        total = len(self.path_ids)
        if path_count is None:
            path_count = total - path_start
        if (isinstance(path_start, bool) or not isinstance(path_start, int) or
                isinstance(path_count, bool) or not isinstance(path_count, int) or
                path_start < 0 or path_count <= 0 or path_start + path_count > total):
            raise ValueError("requested Sobol path chunk is outside the stream")
        steps, factors = len(self.model_times) - 1, len(self.factor_order)
        generator = ql.SobolBrownianGenerator(
            factors, steps, ql.SobolBrownianGenerator.Steps,
            self.seed, ql.SobolRsg.JoeKuoD7,
        )
        vector = ql.DoubleVector(factors)
        result = np.empty((steps, factors, path_count), dtype=np.float64)
        for path in range(path_start + path_count):
            generator.nextPath()
            for step in range(steps):
                generator.nextStep(vector)
                if path >= path_start:
                    result[step, :, path - path_start] = list(vector)
        result.setflags(write=False)
        return result
