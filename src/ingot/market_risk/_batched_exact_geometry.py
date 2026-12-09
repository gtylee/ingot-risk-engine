"""Vectorized application of already resolved dated log-DF geometry."""
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class _Points:
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray

    @classmethod
    def bind(cls, points):
        return cls(np.asarray([p.left for p in points], dtype=np.intp),
                   np.asarray([p.right for p in points], dtype=np.intp),
                   np.asarray([p.weight for p in points], dtype=np.float64))

    def discounts(self, logs):
        # Batched application of the existing resolved log-DF interpolation
        # coordinates; this is the same affine log-DF stencil as the scalar
        # NumericalBackend evaluator, not a new interpolation convention.
        left = np.take(logs, self.left, axis=1)
        delta = np.take(logs, self.right, axis=1)
        delta -= left
        delta *= self.weight
        delta += left
        np.exp(delta, out=delta)
        if not np.all(np.isfinite(delta)) or np.any(delta <= 0.0):
            raise ValueError("scenario produces invalid discount factors")
        return delta
