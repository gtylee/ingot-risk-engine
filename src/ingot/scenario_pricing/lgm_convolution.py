"""Vectorised ORE-style piecewise-linear Gaussian rollback on a shifted LGM."""
from __future__ import annotations

from dataclasses import dataclass
from math import erfc, isfinite, sqrt

import numpy as np

from ingot.simulation.lgm import LGM1F


@dataclass(frozen=True, slots=True)
class LgmConvolution:
    """Finite grid with native triangular integration weights and flat tails."""

    model: LGM1F
    sx: float
    nx: int
    sy: float
    ny: int

    def __post_init__(self):
        if (not all(isfinite(v) and v > 0 for v in (self.sx, self.sy))
                or any(type(n) is not int or n <= 0 for n in (self.nx, self.ny))
                or self.mx < 1 or self.my < 1):
            raise ValueError("positive LGM state and quadrature grids required")

    @property
    def mx(self):
        return int(self.sx * self.nx + .5)

    @property
    def my(self):
        return int(self.sy * self.ny + .5)

    @property
    def size(self):
        return 2 * self.mx + 1

    def state(self, time: float) -> np.ndarray:
        return np.arange(-self.mx, self.mx + 1) * sqrt(self.model.zeta(time)) / self.nx

    def weights(self):
        h = 1.0 / self.ny
        y = np.arange(-self.my, self.my + 1) * h
        def pdf(x):
            return np.exp(-.5*x*x) / sqrt(2*np.pi)
        def cdf(x):
            return np.array([.5*erfc(-float(v)/sqrt(2.)) for v in np.atleast_1d(x)])
        w = ((1+y/h)*cdf(y+h) - 2*y/h*cdf(y) - (1-y/h)*cdf(y-h)
             + (pdf(y+h)-2*pdf(y)+pdf(y-h))/h)
        endpoint = (1+y[0]/h)*cdf(y[0]+h)[0] - y[0]/h*cdf(y[0])[0] + (pdf(y[0]+h)-pdf(y[0]))/h
        w[0] = w[-1] = endpoint
        if np.min(w) < -1e-10:
            raise ValueError("negative LGM convolution integration weight")
        return y, np.maximum(w, 0)

    def rollback_matrix(self, future: float, present: float) -> np.ndarray:
        if not 0 <= present <= future:
            raise ValueError("ordered nonnegative LGM rollback times required")
        if future == present:
            return np.eye(self.size)
        z1, z0 = self.model.zeta(future), self.model.zeta(present)
        if z1 <= 0:
            return np.eye(self.size)
        y, w = self.weights()
        dx = sqrt(z1) / self.nx
        kp = (self.state(present)[:, None] + y[None, :] * sqrt(max(0., z1-z0))) / dx + self.mx
        kp = np.clip(kp, 0, self.size-1)
        lower = np.floor(kp).astype(int)
        upper = np.minimum(lower + 1, self.size-1)
        alpha = kp - lower
        mat = np.zeros((self.size, self.size))
        rows = np.broadcast_to(np.arange(self.size)[:, None], kp.shape)
        np.add.at(mat, (rows, lower), w * (1-alpha))
        np.add.at(mat, (rows, upper), w * alpha)
        return mat

    def rollback(self, values: np.ndarray, future: float, present: float) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.shape[-1] != self.size or not np.isfinite(values).all():
            raise ValueError("aligned finite LGM grid values required")
        return values @ self.rollback_matrix(future, present).T
