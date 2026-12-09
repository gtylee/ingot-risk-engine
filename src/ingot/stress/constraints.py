"""Auditable joint stress geometry, not an optimization policy."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import fsum, hypot, isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ingot.domain.risk_objective import RiskAxis
from ingot.exposure.array_storage import Float64Array
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey

from .limits import CoordinateUnit, finite_number, text


_UNITS = {"basis_points", "percent", "log_percent"}


def validate_coordinate_units(values, *, count: int) -> tuple[CoordinateUnit, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("one explicit movement coordinate unit per factor required")
    units = tuple(values)
    if len(units) != count or any(type(unit) is not str or unit not in _UNITS for unit in units):
        raise ValueError("one explicit basis_points/percent/log_percent unit per factor required")
    return units


def _invalid_numeric_members(values) -> bool:
    if np.ma.isMaskedArray(values) or isinstance(values, (bool, np.bool_)):
        return True
    if isinstance(values, np.ndarray):
        return values.dtype.kind not in "fiu"
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return any(_invalid_numeric_members(value) for value in values)
    return False


def numeric_array(values, *, shape: tuple[int | None, ...], label: str) -> np.ndarray:
    if _invalid_numeric_members(values):
        raise ValueError(f"{label} cannot contain masked, boolean or nonnumeric values")
    try:
        raw = np.asarray(values)
        if (raw.dtype.kind not in "fiu" or raw.ndim != len(shape)
                or any(expected is not None and expected != actual
                       for expected, actual in zip(shape, raw.shape, strict=True))):
            raise ValueError(f"{label} has incorrect dimensions or numeric type")
        with np.errstate(over="raise", invalid="raise"):
            result = np.asarray(raw, dtype=np.float64, order="C")
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError(f"{label} must be real finite numeric values of shape {shape}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class JointStressConstraint:
    """An explicit linear inequality in labelled authored movement units.

    For example, a 10Y-2Y steepener uses coefficients +1/-1 on two
    basis-point axes. Cross-unit coefficients are supplied by the caller;
    there is no implicit conversion to rates, prices or standardized z-scores.
    """
    name: str
    coefficients: Mapping[RiskFactorKey, float]
    units: Mapping[RiskFactorKey, CoordinateUnit]
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        name = text(self.name, "joint constraint name")
        if (not isinstance(self.coefficients, Mapping) or not self.coefficients
                or not isinstance(self.units, Mapping)
                or set(self.coefficients) != set(self.units)):
            raise ValueError("joint constraint requires explicit units for each labelled factor term")
        coefficients = {}
        units = {}
        for key, raw in self.coefficients.items():
            if type(key) is not RiskFactorKey:
                raise TypeError("joint constraint terms require exact RiskFactorKey identities")
            value = finite_number(raw, "joint coefficient")
            if value == 0.0:
                raise ValueError("zero joint coefficients must be omitted")
            coefficients[key] = value
            unit = self.units[key]
            if type(unit) is not str or unit not in _UNITS:
                raise ValueError("joint term has an unsupported movement coordinate unit")
            units[key] = unit
        lo = None if self.lower is None else finite_number(self.lower, "joint lower bound")
        hi = None if self.upper is None else finite_number(self.upper, "joint upper bound")
        if (lo is None and hi is None) or (lo is not None and hi is not None and lo > hi):
            raise ValueError("joint constraint requires consistent explicit bounds")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "coefficients", MappingProxyType(coefficients))
        object.__setattr__(self, "units", MappingProxyType(units))
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    def compile(self, keys: tuple[RiskFactorKey, ...],
                units: tuple[CoordinateUnit, ...]) -> CompiledJointStressConstraint:
        axis = dict(zip(keys, units, strict=True))
        if not set(self.coefficients) <= set(axis):
            raise ValueError(f"joint constraint {self.name!r} references an unknown active factor")
        if any(axis[key] != self.units[key] for key in self.coefficients):
            raise ValueError(f"joint constraint {self.name!r} coordinate units differ from effective limits")
        return CompiledJointStressConstraint(
            source=self, weights=tuple(self.coefficients.get(key, 0.0) for key in keys))


@dataclass(frozen=True, slots=True)
class CompiledJointStressConstraint:
    source: JointStressConstraint
    weights: tuple[float, ...]

    def value(self, coordinates: tuple[float, ...]) -> float:
        try:
            result = fsum(weight * move for weight, move in zip(self.weights, coordinates, strict=True))
        except (OverflowError, ValueError) as exc:
            raise ValueError("nonfinite joint stress constraint arithmetic") from exc
        if not isfinite(result):
            raise ValueError("nonfinite joint stress constraint arithmetic")
        return result

    def contains(self, coordinates: tuple[float, ...]) -> bool:
        value = self.value(coordinates)
        return ((self.source.lower is None or value >= self.source.lower)
                and (self.source.upper is None or value <= self.source.upper))


@dataclass(frozen=True, slots=True)
class HistoricalDependence:
    """A zero-centered historical covariance ellipsoid in explicit units.

    No distribution, correlation or volatility is invented. History is
    demeaned only to estimate covariance; the stress origin is unchanged
    market levels. Singular PSD covariance is supported only on its range:
    its nullspace is an explicit equality constraint, not free stress space.
    PSD is tested in dimensionless standardized coordinates, so differing
    factor units cannot mask an invalid small-variance block. Eigenvalues
    inside the relative roundoff threshold are treated as numerical zero,
    and the actual rank/threshold are reported.
    """
    risk_axis: RiskAxis
    coordinate_units: tuple[CoordinateUnit, ...]
    covariance: Float64Array
    radius: float
    provenance: str
    sample_count: int | None = None
    history_fingerprint: str | None = None
    rank: int = field(init=False)
    eigenvalue_tolerance: float = field(init=False)
    identity: str = field(init=False)
    _whitening: Float64Array | None = field(init=False, repr=False)
    _nullspace: Float64Array | None = field(init=False, repr=False)
    _scales: tuple[float, ...] = field(init=False, repr=False)
    _active_indices: tuple[int, ...] = field(init=False, repr=False)
    _zero_indices: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.risk_axis) is not RiskAxis:
            raise TypeError("dependence requires the exact ordered physical RiskAxis")
        count = len(self.risk_axis.keys)
        units = validate_coordinate_units(self.coordinate_units, count=count)
        raw = self.covariance.array if type(self.covariance) is Float64Array else self.covariance
        matrix = numeric_array(raw, shape=(count, count), label="historical covariance")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("historical covariance must be explicitly symmetric")
        radius = finite_number(self.radius, "dependence radius")
        if radius < 0.0:
            raise ValueError("dependence radius must be nonnegative")
        if ((self.sample_count is None) != (self.history_fingerprint is None)
                or self.sample_count is not None and
                (type(self.sample_count) is not int or self.sample_count < 2
                 or type(self.history_fingerprint) is not str
                 or len(self.history_fingerprint) != 64
                 or any(char not in "0123456789abcdef" for char in self.history_fingerprint))):
            raise ValueError("historical sample count and digest must be supplied together")
        stored = Float64Array.from_values(matrix, (count, count), name="historical covariance")
        # PSD validation is performed in standardized coordinates so a
        # large bp-variance axis cannot mask invalid small-percentage axes.
        # Preserve the supplied covariance; this is a change of units, not
        # fitted correlation, an eigenvalue repair, or diagonal jitter.
        diagonal = np.diag(stored.array)
        if np.any(diagonal < 0.0):
            raise ValueError("historical covariance has a negative variance")
        active = tuple(int(i) for i in np.flatnonzero(diagonal > 0.0))
        zero = tuple(int(i) for i in np.flatnonzero(diagonal == 0.0))
        if zero and np.any(stored.array[list(zero), :] != 0.0):
            raise ValueError("zero-variance covariance axis has a nonzero cross-covariance")
        scales = np.sqrt(diagonal)
        rank = 0
        tolerance = 0.0
        whitening = None
        null_rows = []
        if active:
            positions = list(active)
            std = scales[positions]
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    normalized = stored.array[np.ix_(positions, positions)] / std[:, None] / std[None, :]
                    # Mathematical symmetry/diagonal are exact after the
                    # unit transform; preserve one explicitly computed
                    # triangle to avoid last-bit asymmetry.
                    normalized = np.triu(normalized) + np.triu(normalized, 1).T
                    np.fill_diagonal(normalized, 1.0)
                    values, vectors = np.linalg.eigh(normalized)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValueError("historical covariance standardization or eigenanalysis failed") from exc
            if not np.isfinite(values).all() or not np.isfinite(vectors).all():
                raise ValueError("historical covariance eigenanalysis is nonfinite")
            tolerance = float(8 * np.finfo(np.float64).eps * len(active) * np.max(np.abs(values)))
            if np.any(values < -tolerance):
                raise ValueError("historical covariance is not positive semidefinite")
            positive = values > tolerance
            rank = int(np.count_nonzero(positive))
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if rank:
                        whiten = np.zeros((rank, count), dtype=np.float64)
                        whiten[:, positions] = (
                            vectors[:, positive].T / np.sqrt(values[positive])[:, None] / std[None, :]
                        )
                        whitening = Float64Array.from_values(whiten, (rank, count),
                                                             name="covariance whitening")
                    if rank < len(active):
                        nulls = np.zeros((len(active)-rank, count), dtype=np.float64)
                        nulls[:, positions] = vectors[:, ~positive].T / std[None, :]
                        null_rows.extend(nulls)
            except FloatingPointError as exc:
                raise ValueError("covariance range geometry overflows") from exc
        for index in zero:
            row = np.zeros(count, dtype=np.float64)
            row[index] = 1.0
            null_rows.append(row)
        nullspace = (Float64Array.from_values(np.asarray(null_rows), (count-rank, count),
                                              name="covariance nullspace") if null_rows else None)
        object.__setattr__(self, "coordinate_units", units)
        object.__setattr__(self, "covariance", stored)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "provenance", text(self.provenance, "dependence provenance"))
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "eigenvalue_tolerance", tolerance)
        object.__setattr__(self, "_whitening", whitening)
        object.__setattr__(self, "_nullspace", nullspace)
        object.__setattr__(self, "_scales", tuple(float(value) for value in scales))
        object.__setattr__(self, "_active_indices", active)
        object.__setattr__(self, "_zero_indices", zero)
        object.__setattr__(self, "identity", stable_digest((
            "historical-stress-dependence-v1", self.risk_axis.identity, units,
            stored.payload_fingerprint, radius, self.provenance,
            self.sample_count, self.history_fingerprint, rank, tolerance,
        )))

    @classmethod
    def from_history(cls, *, risk_axis: RiskAxis, coordinate_units, observations,
                     radius: float, provenance: str) -> HistoricalDependence:
        """Sample covariance of actual caller-supplied labelled movement rows."""
        if type(risk_axis) is not RiskAxis:
            raise TypeError("dependence requires the exact ordered physical RiskAxis")
        count = len(risk_axis.keys)
        units = validate_coordinate_units(coordinate_units, count=count)
        rows = numeric_array(observations, shape=(None, count), label="historical movements").copy()
        if len(rows) < 2:
            raise ValueError("at least two historical movement observations required")
        try:
            with np.errstate(over="raise", invalid="raise"):
                centered = rows - rows.mean(axis=0)
                matrix = (centered.T @ centered) / (len(rows)-1)
                # Covariance is symmetric by construction. Use the upper
                # triangle once to avoid platform-dependent last-bit asymmetry.
                matrix = np.triu(matrix) + np.triu(matrix, 1).T
        except FloatingPointError as exc:
            raise ValueError("historical covariance arithmetic is nonfinite") from exc
        fingerprint = sha256(rows.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
        return cls(
            risk_axis=risk_axis, coordinate_units=units, covariance=matrix,
            radius=radius, provenance=provenance, sample_count=len(rows),
            history_fingerprint=fingerprint,
        )

    @property
    def whitening(self) -> np.ndarray:
        return (np.frombuffer(b"", dtype=np.float64).reshape(0, len(self.risk_axis.keys))
                if self._whitening is None else self._whitening.array)

    @property
    def nullspace(self) -> np.ndarray:
        return (np.frombuffer(b"", dtype=np.float64).reshape(0, len(self.risk_axis.keys))
                if self._nullspace is None else self._nullspace.array)

    def assert_axis(self, axis: RiskAxis, units: tuple[CoordinateUnit, ...]) -> None:
        if self.risk_axis != axis or self.coordinate_units != units:
            raise ValueError("historical dependence axis or coordinate units differ from effective limits")

    def severity(self, coordinates) -> float:
        x = numeric_array(coordinates, shape=(len(self.risk_axis.keys),), label="stress coordinates")
        if not self.rank:
            return 0.0 if np.all(x == 0.0) else float("inf")
        with np.errstate(over="ignore", invalid="ignore"):
            if self._zero_indices and np.any(x[list(self._zero_indices)] != 0.0):
                return float("inf")
            active = list(self._active_indices)
            scale = hypot(*(x[active] / np.asarray(self._scales)[active]))
            if not isfinite(scale):
                return float("inf")
            if self._nullspace is not None:
                residual = hypot(*(self._nullspace.array @ x))
                # Permit only scale-relative floating-point residuals when
                # projecting a mathematically valid covariance-range vector.
                tolerance = 64 * np.finfo(np.float64).eps * len(x) * scale
                if not isfinite(residual) or residual > tolerance:
                    return float("inf")
            value = 0.0 if self._whitening is None else hypot(*(self._whitening.array @ x))
        return value if isfinite(value) else float("inf")

    def contains(self, coordinates) -> bool:
        if self.radius == 0.0:
            # A zero-radius domain contains the exact unchanged origin
            # only, irrespective of floating-point projection tolerances.
            x = numeric_array(coordinates, shape=(len(self.risk_axis.keys),), label="stress coordinates")
            return bool(np.all(x == 0.0))
        severity = self.severity(coordinates)
        return severity <= self.radius


__all__ = ["JointStressConstraint", "CompiledJointStressConstraint", "HistoricalDependence"]
