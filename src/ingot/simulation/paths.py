"""Validated scenario output arrays and run/grid identity."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import Iterator, Mapping

import numpy as np

from ingot.scenario_identity import ScenarioIdentity
from .grid import SimulationGrid


@dataclass(frozen=True, slots=True)
class ScenarioPaths:
    """Factor outputs; each state and numeraire is in ``[date, path]`` order.

    This object is not a set of scenario discount or forwarding curves. The
    carried identity binds arrays to currencies, measure, clock and path order.
    """
    rate_states: Mapping[str, np.ndarray]
    fx_spots: Mapping[str, np.ndarray]
    numeraires: Mapping[str, np.ndarray]
    grid: SimulationGrid
    path_ids: tuple[int, ...]
    base_currency: str
    measure_currency: str
    measure: str
    identity: ScenarioIdentity
    model_fingerprints: Mapping[str, str]
    model_spec_fingerprint: str
    curve_fingerprints: Mapping[str, str]
    grid_fingerprint: str
    index_convention_identity: str | None = field(default=None,repr=False)

    def __post_init__(self):
        paths = tuple(self.path_ids)
        if paths != self.identity.path_ids or not paths:
            raise ValueError("scenario path IDs must exactly match scenario identity")
        if (self.identity.base_currency != self.base_currency.upper()
                or self.identity.measure_currency != self.measure_currency.upper()
                or self.identity.measure != self.measure
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != self.grid.model_clock):
            raise ValueError("scenario identity metadata must match paths and grid")
        expected_grid = _grid_fingerprint(self.grid)
        if self.grid_fingerprint != expected_grid:
            raise ValueError("scenario grid differs from the grid used to generate these paths")
        ndate, npath = len(self.grid.calendar_dates), len(paths)
        rates = _ImmutablePathArrays.from_values(self.rate_states, (ndate, npath), "rate_states")
        fx = _ImmutablePathArrays.from_values(self.fx_spots, (ndate, npath), "fx_spots", positive=True)
        nums = _ImmutablePathArrays.from_values(self.numeraires, (ndate, npath), "numeraires", positive=True)
        if set(rates) != set(self.model_fingerprints) or set(rates) != set(nums):
            raise ValueError("scenario model fingerprints, rates, and numeraires must cover the same currencies")
        if not rates or any(not isinstance(v, str) or not v for v in self.model_fingerprints.values()):
            raise ValueError("scenario model parameter fingerprints must be non-empty")
        if not isinstance(self.model_spec_fingerprint, str) or not self.model_spec_fingerprint:
            raise ValueError("scenario model specification fingerprint must be non-empty")
        if self.index_convention_identity is not None and (
                not isinstance(self.index_convention_identity,str)
                or len(self.index_convention_identity)!=64
                or any(c not in "0123456789abcdef" for c in self.index_convention_identity)):
            raise ValueError("scenario index convention identity must be a SHA256")
        if not self.curve_fingerprints or any(not isinstance(v, str) or not v for v in self.curve_fingerprints.values()):
            raise ValueError("scenario curve fingerprints must be non-empty")
        if not set(rates).issubset(self.curve_fingerprints):
            raise ValueError("scenario curves must cover each simulated rate currency")
        for currency, values in nums.items():
            if not np.allclose(values[0], 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(f"{currency} numeraire must be normalized to N(0)=1")
        object.__setattr__(self, "rate_states", rates)
        object.__setattr__(self, "fx_spots", fx)
        object.__setattr__(self, "numeraires", nums)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "base_currency", self.base_currency.upper())
        object.__setattr__(self, "measure_currency", self.measure_currency.upper())
        object.__setattr__(self, "model_fingerprints", MappingProxyType(dict(self.model_fingerprints)))
        object.__setattr__(self, "curve_fingerprints", MappingProxyType(dict(self.curve_fingerprints)))

    @property
    def array_fingerprint(self) -> str:
        """Hash exact immutable values, shapes and ordered factor axes on demand."""
        digest = sha256()
        for name, arrays in (("rate_states", self.rate_states), ("fx_spots", self.fx_spots),
                             ("numeraires", self.numeraires)):
            digest.update(name.encode())
            arrays.update_digest(digest)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class _ImmutablePathArrays(Mapping[str, np.ndarray]):
    """Own exact bytes; expose fresh zero-copy views with separate metadata.

    Unlike an owning ndarray made readonly, neither view data nor its base can
    be made writable. Reshaping/retyping a returned view also cannot alter the
    owner's dimensions. Input validation and storage share one immutable copy.
    """

    shape: tuple[int, int]
    _buffers: Mapping[str, bytes] = field(repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_buffers", MappingProxyType(dict(self._buffers)))

    @classmethod
    def from_values(cls, values, shape, name, *, positive=False):
        buffers = {}
        for key, value in values.items():
            array = np.asarray(value, dtype=np.float64)
            label = f"{name}[{key}]"
            if array.shape != shape:
                raise ValueError(f"{label} must be a finite [date, path] array with shape {shape}")
            # Take the snapshot before validating, and do not expose mutable
            # ndarray ownership even if the original array was readonly.
            buffer = array.tobytes(order="C")
            stored = np.frombuffer(buffer, dtype=np.float64)
            if not np.isfinite(stored).all():
                raise ValueError(f"{label} must be a finite [date, path] array with shape {shape}")
            if positive and np.any(stored <= 0):
                raise ValueError(f"{label} must contain positive values")
            buffers[str(key).upper()] = buffer
        return cls(shape, buffers)

    def __getitem__(self, key: str) -> np.ndarray:
        return np.frombuffer(self._buffers[key], dtype=np.float64).reshape(self.shape)

    def __iter__(self) -> Iterator[str]:
        return iter(self._buffers)

    def __len__(self) -> int:
        return len(self._buffers)

    def update_digest(self, digest):
        digest.update(repr((self.shape, tuple(self._buffers))).encode())
        for buffer in self._buffers.values():
            digest.update(buffer)


def _grid_fingerprint(grid: SimulationGrid) -> str:
    payload = repr((grid.model_clock, tuple(grid.calendar_dates), tuple(grid.model_times)))
    return sha256(payload.encode("utf-8")).hexdigest()
