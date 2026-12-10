"""Explicit independent Brownian innovations consumed by the existing simulator."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ExplicitGaussianStream:
    seed: int
    model_times: tuple[float, ...]
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    algorithm: str
    normals: np.ndarray  # [path, independent step * factor]

    def __post_init__(self):
        values = np.array(self.normals, dtype=np.float64, copy=True)
        steps = len(self.model_times)-1
        factors = len(self.factor_order)
        if (values.shape != (len(self.path_ids), steps*factors)
                or not np.isfinite(values).all() or not self.path_ids
                or len(set(self.path_ids)) != len(self.path_ids)):
            raise ValueError("explicit independent draws do not match model/path axes")
        # bytes-backed ownership prevents mutable array aliases.
        immutable = np.frombuffer(values.tobytes(), dtype=np.float64).reshape(values.shape)
        object.__setattr__(self,"normals",immutable)

    def draws(self, path_start=0, path_count=None):
        if path_count is None:
            path_count = len(self.path_ids)-path_start
        if (type(path_start) is not int or type(path_count) is not int or path_start<0
                or path_count<=0 or path_start+path_count>len(self.path_ids)):
            raise ValueError("explicit draw slice outside resolved path axis")
        return self.normals[path_start:path_start+path_count].reshape(
            path_count,len(self.model_times)-1,len(self.factor_order)).transpose(1,2,0)
