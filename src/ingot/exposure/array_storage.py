"""Immutable dense or row-blocked path data in explicit numerical precision.

The owner contains immutable bytes and frozen dimensions, not an exposed
ndarray. A fresh read-only view lets callers use NumPy without being able to
change the stored shape, dtype or write flag. No value is rounded here: ORE's
native cube precision boundary is applied by the relevant source adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import prod
from operator import index as integer_index
from typing import Iterator

import numpy as np


class _ImmutableArrayViews:
    """Common NumPy/value semantics across immutable numerical owners."""
    __slots__ = ()

    @property
    def nbytes(self) -> int:
        return len(self._buffer)

    @property
    def dtype(self) -> np.dtype:
        """Logical precision metadata, never a request for dense materialization."""
        return self._dtype

    def row(self, index: int) -> np.ndarray:
        """Read-only first-axis view over the immutable owner."""
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("row index must be an integer")
        return self.array[integer_index(index)]

    def iter_payload_chunks(self) -> Iterator[bytes]:
        """Exact logical C-order bytes, preserving signed zeros and precision."""
        yield self._buffer

    @property
    def payload_fingerprint(self) -> str:
        digest = sha256()
        for chunk in self.iter_payload_chunks():
            digest.update(chunk)
        return digest.hexdigest()

    def _numeric_rows(self):
        if len(self.shape) == 1:
            yield self.array
        else:
            for i in range(self.shape[0]):
                yield self.row(i)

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
        if self.shape != other.shape:
            return False
        if self is other:
            return True
        if type(self) is not BlockFloat64Array and type(other) is not BlockFloat64Array:
            if self._buffer == other._buffer:
                return True
        elif type(self) is BlockFloat64Array and type(other) is BlockFloat64Array:
            if (self.transpose_rows == other.transpose_rows
                    and all(a is b for a, b in zip(self.rows, other.rows, strict=True))):
                return True
        return all(np.array_equal(a, b) for a, b in
                   zip(self._numeric_rows(), other._numeric_rows(), strict=True))

    def __hash__(self) -> int:
        # Hash logical float64 values in row order, not the storage layout
        # or the native precision tag. Equal numeric values must hash alike
        # even for native float32 vs widened float64 or blocked vs dense.
        # Signed zero normalisation applies ONLY to Python numeric hashing;
        # the exact byte fingerprint deliberately retains those sign bits.
        digest = sha256()
        for row in self._numeric_rows():
            values = np.asarray(row, dtype=np.float64)
            negative_zeros = (values == 0.) & np.signbit(values)
            if np.any(negative_zeros):
                values = values.copy()
                values[negative_zeros] = 0.
            digest.update(values.tobytes(order="C"))
        return hash((self.shape, digest.digest()))


@dataclass(frozen=True, slots=True, eq=False)
class Float64Array(_ImmutableArrayViews):
    """Value owner for finite C-order float64 matrices and cubes."""

    _dtype = np.dtype(np.float64)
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
class BlockFloat64Array(_ImmutableArrayViews):
    """Logical immutable [trade,path,date] cube sharing exact 2D row owners.

    A native pricing owner is often [date,path], so transpose_rows=True
    exposes its [path,date] logical view without repacking a single value.
    All rows share one orientation and shape. Only explicit dense array
    access materializes the complete cube; no dense buffer is cached.
    """

    _dtype = np.dtype(np.float64)
    rows: tuple[Float64Array, ...] = field(repr=False)
    transpose_rows: bool = False
    shape: tuple[int, int, int] = field(init=False)

    def __post_init__(self) -> None:
        rows = tuple(self.rows)
        if type(self.transpose_rows) is not bool:
            raise TypeError("block row orientation must be an explicit bool")
        if (not rows or any(type(row) is not Float64Array or len(row.shape) != 2
                            for row in rows)):
            raise TypeError("block cube requires nonempty immutable float64 matrix owners")
        row_shape = rows[0].shape
        if any(row.shape != row_shape for row in rows):
            raise ValueError("block row dimensions must agree")
        object.__setattr__(self, "rows", rows)
        logical = row_shape[::-1] if self.transpose_rows else row_shape
        object.__setattr__(self, "shape", (len(rows), *logical))

    @classmethod
    def from_rows(
        cls, rows: tuple[Float64Array, ...], *, transpose_rows: bool = False,
    ) -> BlockFloat64Array:
        """Retain exact validated row owners, never mutable ndarray views."""
        return cls(tuple(rows), transpose_rows=transpose_rows)

    @property
    def nbytes(self) -> int:
        """Logical payload bytes; storage budgets deduplicate shared owners."""
        return prod(self.shape) * self.dtype.itemsize

    def row_owner(self, index: int) -> Float64Array:
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("row index must be an integer")
        return self.rows[integer_index(index)]

    def row(self, index: int) -> np.ndarray:
        """Fresh immutable logical [path,date] view; no dense materialization."""
        row = self.row_owner(index).array
        return row.T if self.transpose_rows else row

    def iter_payload_chunks(self) -> Iterator[bytes]:
        for i, owner in enumerate(self.rows):
            if self.transpose_rows:
                yield self.row(i).tobytes(order="C")
            else:
                yield from owner.iter_payload_chunks()

    @property
    def array(self) -> np.ndarray:
        """Explicit dense read-only C-order materialization; never cached."""
        # Contiguous owners contribute their existing byte buffers.
        # Transposed owners need a logical C-order repack; explicit dense
        # access may transiently hold a second full payload. Never retain
        # that assembly in the block owner.
        payload = b"".join(self.iter_payload_chunks())
        return np.frombuffer(payload, dtype=np.float64).reshape(self.shape)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if copy is False:
            raise ValueError("a blocked cube cannot provide a no-copy dense array")
        return _ImmutableArrayViews.__array__(self, dtype=dtype, copy=copy)

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(len(self.rows)):
            yield self.row(i)

    def __getitem__(self, index):
        # Integer trade selection and subsequent within-row indexing are
        # common public consumers. Preserve those as row-local views.
        first = index[0] if isinstance(index, tuple) and index else index
        def basic(value):
            return (value is None or value is Ellipsis or isinstance(value, slice)
                    or (isinstance(value, (int, np.integer))
                        and not isinstance(value, (bool, np.bool_))))
        rest = index[1:] if isinstance(index, tuple) else ()
        if (isinstance(first, (int, np.integer)) and not isinstance(first, (bool, np.bool_))
                and all(basic(value) for value in rest)):
            row = self.row(first)
            value = row[index[1:]] if isinstance(index, tuple) and len(index) > 1 else row
            return float(value) if np.isscalar(value) else value
        # Preserve NumPy's mixed advanced-index axis order: an integer
        # trade selector with any advanced index is not always equivalent
        # to indexing the 2D row. Explicit non-basic indexing requests a
        # dense value.
        return _ImmutableArrayViews.__getitem__(self, index)


@dataclass(frozen=True, slots=True, eq=False)
class NativeStoredFloat32Array(_ImmutableArrayViews):
    """Explicit native float-cube values, already rounded at the source boundary.

    This does not round arbitrary double-precision exposure marks. Construct
    it only from float32 arrays explicitly produced by the native adapter.
    Consumers may widen on demand; the backing storage remains float32.
    """

    _dtype = np.dtype(np.float32)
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
