"""One-factor LGM finite-difference rollback matching the native Douglas grid."""
from __future__ import annotations

from collections import OrderedDict
from math import isfinite, sqrt

import numpy as np
import QuantLib as ql

from ingot.simulation.lgm import LGM1F


class LgmFDSolver:
    """Fixed quantile mesher and zero-boundary second-derivative operator.

    The LGM state is a driftless Gaussian martingale with variance increment
    zeta(t1) - zeta(t0). One spatial direction makes the native Douglas scheme
    with theta=1/2 exactly a Crank-Nicolson step. The moving term structure is
    not part of this state operator; the calling payoff owns its bond marks.
    """

    def __init__(self, model: LGM1F, max_time: float, state_grid_points: int,
                 time_steps_per_year: int, epsilon: float):
        if (not isinstance(model, LGM1F) or not isfinite(max_time) or max_time <= 0
                or type(state_grid_points) is not int or state_grid_points < 4
                or type(time_steps_per_year) is not int or time_steps_per_year <= 0
                or not isfinite(epsilon) or not 0 < epsilon < .5):
            raise ValueError("invalid native LGM finite-difference controls")
        self.model = model
        self.size = state_grid_points
        self.time_steps_per_year = time_steps_per_year
        inv = ql.InverseCumulativeNormal()
        # QuantLib FdmSimpleProcess1dMesher averages equal-probability state
        # quantiles across the configured temporal averaging intervals.
        probs = np.linspace(epsilon, 1.-epsilon, state_grid_points)
        z = np.array([inv(float(p)) for p in probs])
        self._state = z * np.mean([sqrt(model.zeta(max_time*n/time_steps_per_year))
                                    for n in range(1, time_steps_per_year+1)])
        h = np.diff(self._state)
        if np.any(h <= 0):
            raise ValueError("native LGM mesher requires strictly increasing states")
        self._state.setflags(write=False)
        lower, diag, upper = (np.zeros(self.size) for _ in range(3))
        # Native QuantLib SecondDerivativeOp sets all boundary coefficients
        # to zero. Reduced asset payoffs use this solver without boundary
        # conditions; those endpoint values are constant across a rollback.
        lower[1:-1] = 2 / (h[:-1] * (h[:-1]+h[1:]))
        diag[1:-1] = -2/(h[:-1]*h[1:])
        upper[1:-1] = 2/(h[1:] * (h[:-1]+h[1:]))
        self._lower, self._diag, self._upper = lower, diag, upper
        self._cache: OrderedDict[float, np.ndarray] = OrderedDict()

    def state(self, time: float) -> np.ndarray:
        if time < 0 or not isfinite(time):
            raise ValueError("FD state time must be nonnegative finite")
        return self._state

    def _step(self, variance: float) -> np.ndarray:
        # On each time interval the average instantaneous variance used by
        # QuantExt FdmLgmOp is exact; dt * average / 2 = variance / 2.
        if variance <= 0:
            return np.eye(self.size)
        if variance in self._cache:
            self._cache.move_to_end(variance)
            return self._cache[variance]
        v = variance*.25
        d = 1-v*self._diag
        l, u = -v*self._lower, -v*self._upper
        rhs = np.diag(1+v*self._diag) + np.diag(v*self._lower[1:],-1) + np.diag(v*self._upper[:-1],1)
        # Thomas elimination, all basis vectors at once, to reuse the
        # resulting linear transformation for each portfolio scenario path.
        for i in range(1,self.size):
            a = l[i]/d[i-1]
            d[i] -= a*u[i-1]
            rhs[i] -= a*rhs[i-1]
        rhs[-1] /= d[-1]
        for i in range(self.size-2,-1,-1):
            rhs[i] = (rhs[i]-u[i]*rhs[i+1])/d[i]
        rhs.setflags(write=False)
        self._cache[variance] = rhs
        if len(self._cache) > 128:
            self._cache.popitem(last=False)
        return rhs

    def rollback_matrix(self, future: float, present: float) -> np.ndarray:
        """Linear CN rollback, before native final zero-state interpolation."""
        if not 0 <= present <= future or not isfinite(future):
            raise ValueError("ordered nonnegative FD rollback times required")
        result = np.eye(self.size)
        if future == present:
            return result
        steps = max(1,int(self.time_steps_per_year*(future-present)+.5))
        times = np.linspace(future,present,steps+1)
        variances = [self.model.zeta(float(t)) for t in times]
        for a,b in zip(variances,variances[1:]):
            result = self._step(max(0.,a-b)) @ result
        return result

    def collapse(self, values: np.ndarray) -> np.ndarray:
        """Native monotonic cubic natural spline at initial Gaussian state 0."""
        initial = np.array([ql.MonotonicCubicNaturalSpline(self._state.tolist(), row.tolist())(0.)
                            for row in values])
        return np.broadcast_to(initial[:,None], values.shape).copy()

    def rollback(self, values: np.ndarray, future: float, present: float) -> np.ndarray:
        values = np.asarray(values,dtype=float)
        if values.ndim != 2 or values.shape[-1] != self.size or not np.isfinite(values).all():
            raise ValueError("finite path x state FD values required")
        result = values @ self.rollback_matrix(future,present).T
        return self.collapse(result) if future > present and present == 0.0 else result
