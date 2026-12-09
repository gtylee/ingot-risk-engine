"""Shared exact arithmetic for finite weighted empirical signed-loss tails."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Real

import numpy as np


def contains_masked_array(values) -> bool:
    """Reject masked-array semantics before NumPy can discard the mask.

    Even a currently unmasked MaskedArray is not the plain observation
    contract; callers must explicitly resolve missing-data policy first.
    """
    if np.ma.isMaskedArray(values):
        return True
    if isinstance(values, np.ndarray):
        return False
    return (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            and any(contains_masked_array(item) for item in values))


def _contains_bool(values) -> bool:
    if isinstance(values, (bool, np.bool_)):
        return True
    if isinstance(values, np.ndarray):
        return values.dtype.kind == "b"
    return (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            and any(_contains_bool(item) for item in values))


def finite_vector(values, name: str, *, size: int | None = None) -> np.ndarray:
    """Owned, finite real float64 vector; reject masks and Boolean input."""
    if contains_masked_array(values):
        raise ValueError(f"{name} must not contain masked arrays")
    if _contains_bool(values):
        raise ValueError(f"{name} must be real numeric values")
    try:
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be real numeric values")
        if raw.ndim != 1 or not raw.size:
            raise ValueError(f"{name} must be a nonempty one-dimensional vector")
        if size is not None and raw.shape != (size,):
            raise ValueError(f"{name} must have shape ({size},)")
        with np.errstate(over="ignore", invalid="ignore"):
            vector = np.asarray(raw, dtype=np.float64)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real numeric vector") from exc
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must be finite float64 values")
    return vector.copy()


def validate_confidence(value: float) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not 0 < value < 1 or not isfinite(value)):
        raise ValueError("confidence must be a finite number strictly between zero and one")
    level = float(value)
    if not 0 < level < 1:
        raise ValueError("confidence is not representable strictly between zero and one")
    return level


@dataclass(frozen=True, slots=True)
class EmpiricalTail:
    """A left VaR, fractional ES and lowest loss actually consumed by ES."""

    confidence: float
    var: float
    expected_shortfall: float
    tail_cutoff: float


@dataclass(frozen=True, slots=True)
class OrderedEmpiricalLosses:
    """One stable sorted positive-mass distribution, reused across levels."""

    losses: tuple[float, ...]
    masses: tuple[int, ...]
    total: int

    def tail(self, confidence: float) -> EmpiricalTail:
        """Integrate the worst (1-q) mass using exact represented floats."""
        level = validate_confidence(confidence)
        q = Fraction(str(level))
        n, d = q.numerator, q.denominator
        threshold = self.total * n
        cumulative = 0
        for loss, mass in zip(self.losses, self.masses, strict=True):
            cumulative += mass * d
            if cumulative >= threshold:
                var = loss
                break
        else:
            raise ArithmeticError("weighted quantile did not reach confidence")

        # The tail need not start at the left VaR atom when the CDF reaches
        # q exactly. Consume only the required fractional upper-tail mass.
        tail_mass = self.total * (d - n)
        remaining = tail_mass
        loss_numerator, loss_denominator = 0, 1
        for loss, mass in zip(reversed(self.losses), reversed(self.masses), strict=True):
            amount = min(remaining, mass * d)
            loss_num, loss_den = loss.as_integer_ratio()
            if loss_den > loss_denominator:
                loss_numerator *= loss_den // loss_denominator
                loss_denominator = loss_den
            loss_numerator += amount * loss_num * (loss_denominator // loss_den)
            remaining -= amount
            if not remaining:
                cutoff = loss
                break
        if remaining:
            raise ArithmeticError("weighted tail did not exhaust its exact mass")
        # Round once; exact integer summation handles ties, cancellation and
        # extreme finite scales without overflowing a weighted numerator.
        es = float(Fraction(loss_numerator, tail_mass * loss_denominator))
        return EmpiricalTail(level, var, es, cutoff)


@dataclass(frozen=True, slots=True)
class EmpiricalWeights:
    """Reusable source-order exact binary masses; zero-weight rows excluded."""

    size: int
    support: tuple[int, ...]
    masses: tuple[int, ...]
    total: int

    @classmethod
    def from_weights(cls, size: int, weights=None) -> EmpiricalWeights:
        if type(size) is not int or size <= 0:
            raise ValueError("empirical distribution requires positive scenario count")
        if weights is None:
            support = tuple(range(size))
            masses = (1,) * size
        else:
            raw = finite_vector(weights, "scenario weights", size=size)
            if np.any(raw < 0) or not np.any(raw > 0):
                raise ValueError("scenario weights must be nonnegative with positive total mass")
            support = tuple(int(i) for i in np.flatnonzero(raw > 0))
            ratios = [float(raw[i]).as_integer_ratio() for i in support]
            common = max(d for _, d in ratios)
            masses = tuple(n * (common // d) for n, d in ratios)
        return cls(size, support, masses, sum(masses))

    def ordered(self, losses) -> OrderedEmpiricalLosses:
        values = finite_vector(losses, "scenario losses", size=self.size)
        support = np.asarray(self.support, dtype=np.intp)
        order = np.argsort(values[support], kind="stable")
        return OrderedEmpiricalLosses(
            tuple(map(float, values[support[order]])),
            tuple(self.masses[int(i)] for i in order),
            self.total,
        )

    def tail_influence(self, confidence: float) -> np.ndarray:
        """Maximum possible ES mass fraction of one row in original order."""
        q = Fraction(str(validate_confidence(confidence)))
        tail = self.total * (q.denominator - q.numerator)
        influence = np.zeros(self.size, dtype=np.float64)
        for i, mass in zip(self.support, self.masses, strict=True):
            influence[i] = min(mass * q.denominator, tail) / tail
        return np.frombuffer(influence.tobytes(), dtype=np.float64)
