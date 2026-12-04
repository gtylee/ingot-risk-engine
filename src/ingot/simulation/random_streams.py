"""Versioned, replayable Gaussian driver independent of the simulator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PCG64_STEP_FACTOR_PATH_V1 = "numpy-pcg64-step-factor-path-v1"


@dataclass(frozen=True, slots=True)
class RandomStreamSpec:
    """Draw order is step, then factor, then path within a NumPy PCG64 row.

    Antithetic partners occupy paths ``half + i`` for base path ``i``.
    Requested chunks replay the full stream before slicing; they are invariant
    to chunk boundaries and call order, at the cost of replay work.
    """

    seed: int
    steps: int
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    algorithm: str = PCG64_STEP_FACTOR_PATH_V1
    antithetic: bool = False

    def __post_init__(self):
        if self.algorithm != PCG64_STEP_FACTOR_PATH_V1:
            raise ValueError(f"unsupported random stream algorithm: {self.algorithm}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        if isinstance(self.factor_order, (str, bytes)):
            raise ValueError("factor_order must be a sequence of factor names")
        factors = tuple(self.factor_order)
        paths = tuple(self.path_ids)
        if not factors or any(not isinstance(x, str) or not x.strip() for x in factors) or len(set(factors)) != len(factors):
            raise ValueError("factor_order must contain unique named factors")
        if (not paths or any(isinstance(x, bool) or not isinstance(x, int) for x in paths)
                or paths != tuple(range(len(paths)))):
            raise ValueError("path_ids must be explicit contiguous IDs starting at zero")
        if not isinstance(self.antithetic, bool):
            raise ValueError("antithetic must be boolean")
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "path_ids", paths)

    def draws(self, path_start: int = 0, path_count: int | None = None) -> np.ndarray:
        """Return read-only normals with shape ``(steps, factors, paths)``."""
        total = len(self.path_ids)
        if path_count is None:
            path_count = total - path_start
        if (isinstance(path_start, bool) or not isinstance(path_start, int)
                or isinstance(path_count, bool) or not isinstance(path_count, int)
                or path_start < 0 or path_count <= 0 or path_start + path_count > total):
            raise ValueError("requested path chunk is outside the declared stream")
        rng = np.random.Generator(np.random.PCG64(self.seed))
        base = (total + 1) // 2 if self.antithetic else total
        result = np.empty((self.steps, len(self.factor_order), path_count), dtype=np.float64)
        for step in range(self.steps):
            row = rng.standard_normal((len(self.factor_order), base))
            if self.antithetic:
                row = np.concatenate((row, -row), axis=1)[:, :total]
            result[step] = row[:, path_start:path_start + path_count]
        result.setflags(write=False)
        return result
