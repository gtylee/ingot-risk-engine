"""Immutable dense path data in double and explicit native-stored precision.

The owner contains immutable bytes and frozen dimensions, not an exposed
ndarray. A fresh read-only view lets callers use NumPy without being able to
change the stored shape, dtype or write flag. No value is rounded here: ORE's
native cube precision boundary is applied by the relevant source adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Iterator

import numpy as np


class _ImmutableArrayViews:
    """Common NumPy/value semantics for the two explicit precision owners."""
    __slots__ = ()

    @property
    def nbytes(self) -> int:
        return len(self._buffer)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        view = self.array
        if dtype is not None and np.dtype(dtype) != view.dtype:
            if copy is False:
                raise ValueError("dtype conversion requires a copy")
            return view.astype(dtype)
        return view.copy() if copy is True else view

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self) -> Iterator:
        return iter(self.array)

    def __getitem__(self, index):
        value = self.array[index]
        return float(value) if np.isscalar(value) else value

    def __eq__(self, other) -> bool:
        if not isinstance(other, _ImmutableArrayViews):
            return NotImplemented
        return self.shape == other.shape and (
            self._buffer == other._buffer or np.array_equal(self.array, other.array))

    def __hash__(self) -> int:
        # Python numeric equality treats +0 and -0 alike; their actual bytes
        # stay distinct for lineage and native reports. Only the hash's
        # temporary representation canonicalizes negative zero.
        values = np.asarray(self.array, dtype=np.float64)
        negative_zeros = (values == 0.) & np.signbit(values)
        if np.any(negative_zeros):
            values = values.copy()
            values[negative_zeros] = 0.
            return hash((self.shape, values.tobytes(order="C")))
        return hash((self.shape, self._buffer if self.array.dtype == np.float64
                     else values.tobytes(order="C")))


@dataclass(frozen=True, slots=True, eq=False)
class Float64Array(_ImmutableArrayViews):
    """Value owner for finite C-order float64 matrices and cubes."""

    shape: tuple[int, ...]
    _buffer: bytes = field(repr=False)

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        if (not shape or any(type(n) is not int or n <= 0 for n in shape)
                or type(self._buffer) is not bytes):
            raise ValueError("array storage requires positive dimensions and immutable bytes")
        if len(self._buffer) != prod(shape) * np.dtype(np.float64).itemsize:
            raise ValueError("array storage bytes do not match dimensions")
        if not np.isfinite(self.array).all():
            raise ValueError("array storage requires finite values")
        object.__setattr__(self, "shape", shape)

    @classmethod
    def from_values(cls, values, shape: tuple[int, ...], *, name: str) -> Float64Array:
        """Validate exact axes; reuse already immutable compatible storage."""
        if type(values) is cls:
            if values.shape != shape:
                raise ValueError(f"{name} must have dimensions {shape}")
            return values
        try:
            raw = np.asarray(values)
            if np.iscomplexobj(raw) or (np.ma.isMaskedArray(values)
                                       and np.any(np.ma.getmaskarray(values))):
                raise ValueError("complex or masked values are not supported")
            data = np.asarray(raw, dtype=np.float64, order="C")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a rectangular numeric array") from exc
        if data.shape != shape or any(n <= 0 for n in shape):
            raise ValueError(f"{name} must have dimensions {shape}")
        # tobytes takes the immutable snapshot before validation. Even a
        # caller-owned mutable ndarray cannot subsequently alter this value.
        try:
            return cls(shape, data.tobytes(order="C"))
        except ValueError as exc:
            raise ValueError(f"{name} must contain only finite values") from exc

    @property
    def array(self) -> np.ndarray:
        """New read-only metadata view over the original immutable buffer."""
        return np.frombuffer(self._buffer, dtype=np.float64).reshape(self.shape)


@dataclass(frozen=True, slots=True, eq=False)
class NativeStoredFloat32Array(_ImmutableArrayViews):
    """Explicit native float-cube values, already rounded at the source boundary.

    This does not round arbitrary double-precision exposure marks. Construct
    it only from float32 arrays explicitly produced by the native adapter.
    Consumers may widen on demand; the backing storage remains float32.
    """

    shape: tuple[int, ...]
    _buffer: bytes = field(repr=False)

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        if (not shape or any(type(n) is not int or n <= 0 for n in shape)
                or type(self._buffer) is not bytes
                or len(self._buffer) != prod(shape) * np.dtype(np.float32).itemsize):
            raise ValueError("native float32 storage requires matching positive dimensions and immutable bytes")
        if not np.isfinite(self.array).all():
            raise ValueError("native float32 array storage requires finite values")
        object.__setattr__(self, "shape", shape)

    @classmethod
    def from_values(cls, values, shape: tuple[int, ...], *, name: str) -> NativeStoredFloat32Array:
        if isinstance(values, cls):
            if values.shape != shape:
                raise ValueError(f"{name} must have dimensions {shape}")
            return values
        data = np.asarray(values)
        if (data.dtype != np.float32 or data.shape != shape
                or (np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)))):
            raise ValueError(f"{name} must contain explicit native-rounded float32 values with dimensions {shape}")
        return cls(shape, data.tobytes(order="C"))

    @property
    def array(self) -> np.ndarray:
        return np.frombuffer(self._buffer, dtype=np.float32).reshape(self.shape)
