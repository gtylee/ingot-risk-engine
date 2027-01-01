"""One-factor LGM parameters, bond identities, and continuous curve protocol."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite
from typing import Protocol

import numpy as np

from ingot.scenario_identity import canonical_day_counter


class DiscountCurve(Protocol):
    """Continuous-time curve with explicit provenance; never snaps time to dates."""
    reference_date: date
    day_counter: str
    interpolation: str
    horizon: float
    provenance: str
    def discount(self, time: float) -> float: ...
    def instantaneous_forward(self, time: float) -> float: ...

@dataclass(frozen=True, slots=True)
class LGMParams:
    """Piecewise-constant LGM ``alpha``/``kappa`` parameters in model years.

    Knot arrays mark changes after time zero; each value array has one more
    entry than its knot array. ``scaling`` rescales both the variance clock
    and loading as used by the implemented reference parametrization. Calibrated
    parameters must also carry a reference date and canonical day counter, which
    simulation checks against the grid. Values and provenance are fingerprinted
    into paths; manually specified schedules use explicit ``manual-`` provenance.
    """
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    kappa_times: tuple[float, ...]
    kappa_values: tuple[float, ...]
    shift: float = 0.0
    scaling: float = 1.0
    model_reference_date: date | None = None
    model_day_counter: str | None = None
    provenance: str = "manual-explicit"

    def __post_init__(self):
        for name in ("alpha_times", "alpha_values", "kappa_times", "kappa_values"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        for name, knots, values in (("alpha", self.alpha_times, self.alpha_values), ("kappa", self.kappa_times, self.kappa_values)):
            if len(values) != len(knots) + 1 or any(not isfinite(x) for x in (*knots, *values)):
                raise ValueError(f"{name} needs finite knots and one more value than knots")
            if any(x <= 0 for x in knots) or any(b <= a for a, b in zip(knots, knots[1:])):
                raise ValueError(f"{name} knots must be strictly increasing and positive")
        if any(x < 0 for x in self.alpha_values) or not isfinite(self.shift) or not isfinite(self.scaling) or self.scaling <= 0:
            raise ValueError("alpha must be non-negative; shift finite and scaling positive")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("LGM parameter provenance must be non-empty")
        if self.model_reference_date is not None:
            if isinstance(self.model_reference_date, datetime) or not isinstance(self.model_reference_date, date):
                raise ValueError("model_reference_date must be a calendar date")
        if self.model_day_counter is not None:
            object.__setattr__(self, "model_day_counter", canonical_day_counter(self.model_day_counter))
        if (self.model_reference_date is None) != (self.model_day_counter is None):
            raise ValueError("model_reference_date and model_day_counter must be bound together")
        if not self.provenance.startswith("manual-") and self.model_reference_date is None:
            raise ValueError("calibrated LGM parameters require a reference date and day counter")

    @classmethod
    def constant(cls, alpha: float, kappa: float, shift: float = 0, scaling: float = 1, *,
                 model_reference_date: date | None = None,
                 model_day_counter: str | None = None,
                 provenance: str = "manual-explicit"):
        return cls((), (float(alpha),), (), (float(kappa),), float(shift), float(scaling),
                   model_reference_date, model_day_counter, provenance)


class LGM1F:
    """One-factor LGM identities with an exact piecewise variance clock.

    The simulated state is an integrated Gaussian factor with independent
    increments of variance ``zeta(t1)-zeta(t0)``; it is not an OU state whose
    transition mean is damped by ``kappa``. Mean reversion enters the loading
    ``H`` used by conditional bonds.
    """
    def __init__(self, params: LGMParams):
        self.params = params

    def zeta(self, t: float) -> float:
        """Compute exact ``integral alpha(u)^2/scaling^2 du`` through ``t``."""
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.alpha_times, self.params.alpha_values
        # LGMParams validates strictly increasing knots and one value
        # per interval. Accumulate in knot order without searching each edge.
        total = 0.0
        a = 0.0
        for i, alpha in enumerate(vals):
            if a >= t:
                break
            b = knots[i] if i < len(knots) and knots[i] < t else t
            total += alpha**2 * (b-a)
            a = b
        return total / self.params.scaling**2

    def H(self, t: float) -> float:
        """Compute the integrated mean-reversion loading ``H(t)``."""
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.kappa_times, self.params.kappa_values
        # H = shift + integral_0^t exp(-integral_0^u kappa(s) ds) du.
        integral_k = 0.0
        result = 0.0
        a = 0.0
        for i, k in enumerate(vals):
            if a >= t:
                break
            b = knots[i] if i < len(knots) and knots[i] < t else t
            base = exp(-integral_k)
            result += base * (b-a if abs(k) < 1e-12 else -np.expm1(-k*(b-a))/k)
            integral_k += k*(b-a)
            a = b
        return self.params.shift + self.params.scaling * result

    def conditional_bond(self, t: float, maturity: float, x_t, curve: DiscountCurve):
        """Return ``P(t,T)`` pathwise from the initial discount curve.

        The implemented identity is ``P(0,T)/P(0,t) * exp(-(H(T)-H(t))*x
        - 0.5*(H(T)^2-H(t)^2)*zeta(t))``. ``x_t`` may be scalar or a path
        vector; the returned shape follows NumPy broadcasting.
        """
        if maturity < t: raise ValueError("bond maturity must be at or after valuation time")
        if maturity == t: return np.ones_like(np.asarray(x_t, dtype=float))
        p0t, p0T = curve.discount(t), curve.discount(maturity)
        if p0t <= 0 or p0T <= 0: raise ValueError("discount curve must be positive")
        ht, hT, zt = self.H(t), self.H(maturity), self.zeta(t)
        return (p0T/p0t) * np.exp(-(hT-ht)*np.asarray(x_t) - 0.5*(hT*hT-ht*ht)*zt)

    def numeraire(self, t: float, x_t, curve: DiscountCurve):
        """Return the LGM numeraire ``exp(H*x + H^2*zeta/2) / P(0,t)``."""
        p = curve.discount(t)
        if p <= 0: raise ValueError("discount curve must be positive")
        h = self.H(t)
        return lgm_numeraire_value(p, h, self.zeta(t), np.asarray(x_t), exp_fn=np.exp)


def lgm_conditional_bond_value(p0_t, p0_maturity, h_t, h_maturity, zeta, state, *, exp_fn):
    """Common conditional bond arithmetic for NumPy and graph-bearing paths."""
    return ((p0_maturity / p0_t) * exp_fn(-(h_maturity - h_t) * state
            - 0.5 * (h_maturity**2 - h_t**2) * zeta))


def lgm_numeraire_value(p0_t, h, zeta, state, *, exp_fn):
    """Common un-deflated LGM numeraire arithmetic; divide marks only once."""
    return exp_fn(h * state + 0.5 * h * h * zeta) / p0_t

def parameter_fingerprint(params: LGMParams) -> str:
    """Stable fingerprint for the frozen LGM parameter schedule."""
    if not isinstance(params, LGMParams):
        raise ValueError("expected immutable LGMParams")
    return sha256(repr(params).encode("utf-8")).hexdigest()
