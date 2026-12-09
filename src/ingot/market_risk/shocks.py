"""Immutable physical P-measure market shock batches, separate from XVA paths."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
import json
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np

from ingot.domain.risk_objective import RiskAxis
from ingot.exposure.array_storage import Float64Array
from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorDefinition, RiskFactorKey

ShiftKind = Literal["absolute", "relative"]


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty, unpadded string")
    return value


def _currency(value: str) -> str:
    if (not isinstance(value, str) or len(value) != 3
            or not value.isascii() or not value.isalpha()):
        raise ValueError("reporting_currency must be a three-letter currency code")
    return value.upper()


def _contains_masked(values) -> bool:
    if np.ma.isMaskedArray(values):
        return True
    if isinstance(values, np.ndarray):
        return False
    return (isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            and any(_contains_masked(item) for item in values))


def _reject_masked(values, *, label: str) -> None:
    # np.asarray(masked_array) discards its mask and may resurrect missing
    # shock/weight values; reject the wrapped input before that conversion.
    if _contains_masked(values):
        raise ValueError(f"{label} cannot contain masked arrays")


def _numeric_array(value, *, label: str, shape: tuple[int, ...]) -> np.ndarray:
    """Validate a numeric input before taking an immutable owned snapshot."""
    _reject_masked(value, label=label)

    def contains_bool(item) -> bool:
        if isinstance(item, (bool, np.bool_)):
            return True
        if isinstance(item, np.ndarray):
            return item.dtype.kind == "b"
        return (isinstance(item, Sequence) and not isinstance(item, (str, bytes))
                and any(contains_bool(member) for member in item))

    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.shape != shape or contains_bool(value):
            raise ValueError(f"{label} must be a real numeric array of shape {shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.ascontiguousarray(raw, dtype=np.float64)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a real numeric array of shape {shape}") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite float64 values")
    return array


def _finite_storage(value, *, label: str, shape: tuple[int, ...]) -> Float64Array:
    """Immutable bytes and dimensions, never an exposed ndarray owner."""
    if type(value) is Float64Array:
        return Float64Array.from_values(value, shape, name=label)
    array = _numeric_array(value, label=label, shape=shape)
    return Float64Array.from_values(array, shape, name=label)


def _finite_array(value, *, label: str, shape: tuple[int, ...]) -> np.ndarray:
    """Fresh read-only view for computed values, including an empty selection."""
    if any(n == 0 for n in shape):
        array = _numeric_array(value, label=label, shape=shape)
        return np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(shape)
    return _finite_storage(value, label=label, shape=shape).array


def _validated_weights(values, *, count: int) -> Float64Array:
    storage = _finite_storage(values, label="scenario weights", shape=(count,))
    weights = storage.array
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("scenario weights must be nonnegative with positive total mass")
    return storage


def _validate_factor_values(key: RiskFactorKey, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"shifted factor {key!r} must be finite")
    if key.kind == "FX_SPOT" and np.any(values <= 0):
        raise ValueError(f"FX spot {key.qualifier} must remain strictly positive")
    if key.kind.endswith("_VOLATILITY") and np.any(values < 0):
        raise ValueError(f"volatility {key!r} must remain nonnegative")


@dataclass(frozen=True, slots=True)
class ShockAxis:
    """A physical factor and its explicit shock arithmetic.

    Absolute shocks use the factor definition's unit (e.g. 0.0001 in
    decimal-rate units is +1 bp). Relative shocks are dimensionless signed
    fractions: the output value is `base * (1 + shock)`, even for negative
    rates. These are shocks, not target levels or risk-neutral innovations.
    The existing typed source key says whether the value is an observed raw
    quote or a built node; no conversion/rebootstrap is implied here.
    """

    definition: RiskFactorDefinition
    shift_kind: ShiftKind

    def __post_init__(self) -> None:
        if not isinstance(self.definition, RiskFactorDefinition):
            raise TypeError("shock axis needs a RiskFactorDefinition")
        if self.shift_kind not in ("absolute", "relative"):
            raise ValueError("shock axis needs absolute or relative shift_kind")
        if (self.key.kind == "CURVE_QUOTE" and not isinstance(self.definition.source_key, QuoteKey)
                or self.key.kind == "ZERO_RATE" and not isinstance(self.definition.source_key, BuiltNodeKey)):
            raise ValueError("native curve quote and zero-rate keys require their declared physical source type")

    @property
    def key(self) -> RiskFactorKey:
        return self.definition.key

    @property
    def shift_unit(self) -> str:
        return self.definition.unit if self.shift_kind == "absolute" else "relative_fraction"

    @property
    def source_space(self) -> Literal["raw_quote", "built_node"]:
        return "raw_quote" if isinstance(self.definition.source_key, QuoteKey) else "built_node"


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MarketShockBatch:
    """A labelled, weighted set of joint market shocks under the P measure.

    Every row is a scenario (including zero-shock rows if explicitly provided).
    The separate base values and base_id describe the reference market, never
    inferred from row zero. The base ID is distinct from every scenario ID.
    Factor order is caller-owned and preserved. Public arrays are fresh
    metadata views over immutable storage. Base
    values cover exactly these shocked physical factors; the valuation adapter
    owns all unchanged market inputs and source dependency reconstruction.
    Mixed quote/node axes are allowed for independent inputs; adapters must
    reject dependency overlap when they cannot unambiguously rebuild them.

    Weights are nonnegative finite masses (not necessarily normalized). A
    zero-weight scenario still has an identity and valuation, but no risk
    distribution mass. The exact reducer uses original masses.
    """

    scenario_ids: tuple[str, ...]
    axes: tuple[ShockAxis, ...]
    # Constructor-only array values; dataclasses.replace retrieves fresh
    # property views while persistent state is the private bytes owner.
    shocks: InitVar[np.ndarray]
    weights: InitVar[np.ndarray]
    base_values: Mapping[RiskFactorKey, float]
    base_id: str
    reporting_currency: str
    provenance: str
    measure: Literal["P"] = "P"
    risk_axis: RiskAxis = field(init=False)
    _base_storage: Float64Array = field(init=False, repr=False)
    _shock_storage: Float64Array = field(init=False, repr=False)
    _weight_storage: Float64Array = field(init=False, repr=False)
    digest: str = field(init=False)

    def __init__(self, scenario_ids: Sequence[str], axes: Sequence[ShockAxis],
                 shocks, weights, base_values: Mapping[RiskFactorKey, float],
                 base_id: str, reporting_currency: str, provenance: str,
                 measure: Literal["P"] = "P") -> None:
        if measure != "P":
            raise ValueError("market shock batches require P measure (not Q-measure XVA paths)")
        if isinstance(scenario_ids, str):
            raise ValueError("scenario_ids must be an ordered sequence of IDs")
        ids = tuple(_identifier(v, "scenario ID") for v in scenario_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("scenario IDs must be nonempty and unique")
        base_id = _identifier(base_id, "base market ID")
        if base_id in ids:
            raise ValueError("scenario and explicit base IDs must be distinct")
        provenance = _identifier(provenance, "scenario provenance")
        currency = _currency(reporting_currency)

        axes = tuple(axes)
        if not axes or any(not isinstance(axis, ShockAxis) for axis in axes):
            raise ValueError("market shock batch requires ordered ShockAxis objects")
        risk_axis = RiskAxis(definitions=tuple(axis.definition for axis in axes))
        keys = risk_axis.keys
        # An oriented FX spot is one physical price. Do not accept its inverse
        # as another independently shocked factor, even with a distinct alias.
        pairs = [frozenset(key.qualifier.split("/")) for key in keys if key.kind == "FX_SPOT"]
        if len(pairs) != len(set(pairs)):
            raise ValueError("opposite or duplicate FX spot orientations are not independent axes")

        raw_curves = {key.qualifier for key in keys if key.kind == "CURVE_QUOTE"}
        node_curves = {key.qualifier for key in keys if key.kind == "ZERO_RATE"}
        if raw_curves & node_curves:
            raise ValueError("one native curve cannot be shocked in both raw quotes and built nodes")

        if not isinstance(base_values, Mapping) or set(base_values) != set(keys):
            raise ValueError("base_values must cover exactly the ordered shock factors")
        base_snapshot: dict[RiskFactorKey, float] = {}
        for key in keys:
            value = base_values[key]
            _reject_masked(value, label="base factor values")
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError("base factor values must be finite real numbers")
            try:
                base_snapshot[key] = float(value)
            except (OverflowError, TypeError) as exc:
                raise ValueError("base factor values must be finite float64 numbers") from exc
        base_storage = _finite_storage(tuple(base_snapshot.values()), label="base factors", shape=(len(axes),))
        shock_storage = _finite_storage(shocks, label="market shocks", shape=(len(ids), len(axes)))
        weight_storage = _validated_weights(weights, count=len(ids))
        base = base_storage.array
        shocks = shock_storage.array
        weights = weight_storage.array

        # Validate actual target levels before the pricing adapter sees any row.
        # Work column-wise to avoid materializing a second full shock matrix.
        for j, axis in enumerate(axes):
            _validate_factor_values(axis.key, base[j:j+1])
            _validate_factor_values(axis.key, self._shift_column(base[j], shocks[:, j], axis.shift_kind))

        # Length-prefixed JSON header, canonical physical axis identity, and
        # little-endian float64 bytes preserve order, shape and source lineage.
        header = json.dumps(
            ("ingot-market-shock-batch-v1", ids, risk_axis.identity,
             tuple(axis.shift_kind for axis in axes), base_id, currency, provenance, measure),
            ensure_ascii=True, separators=(",", ":"),
        ).encode("utf-8")
        digest = sha256()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        for array in (base, shocks, weights):
            digest.update(memoryview(array.astype("<f8", copy=False)).cast("B"))

        object.__setattr__(self, "measure", measure)
        object.__setattr__(self, "scenario_ids", ids)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "base_id", base_id)
        object.__setattr__(self, "reporting_currency", currency)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "risk_axis", risk_axis)
        object.__setattr__(self, "base_values", MappingProxyType(base_snapshot))
        object.__setattr__(self, "_base_storage", base_storage)
        object.__setattr__(self, "_shock_storage", shock_storage)
        object.__setattr__(self, "_weight_storage", weight_storage)
        object.__setattr__(self, "digest", digest.hexdigest())

    @property
    def shocks(self) -> np.ndarray:
        return self._shock_storage.array

    @property
    def weights(self) -> np.ndarray:
        return self._weight_storage.array

    @property
    def base_array(self) -> np.ndarray:
        return self._base_storage.array

    @staticmethod
    def _shift_column(base: float, shocks: np.ndarray, kind: ShiftKind) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            return base + shocks if kind == "absolute" else base * (1.0 + shocks)

    @property
    def factor_keys(self) -> tuple[RiskFactorKey, ...]:
        return self.risk_axis.keys

    @property
    def normalized_weights(self) -> np.ndarray:
        """Float64 normalized view; exact tail arithmetic uses original masses.

        Dividing by the maximum first avoids overflow of finite raw masses.
        Extremely tiny positive probabilities may underflow this display view.
        """
        with np.errstate(under="ignore"):
            scaled = self.weights / np.max(self.weights)
            weights = scaled / np.sum(scaled, dtype=np.float64)
        return _finite_array(weights, label="normalized scenario weights", shape=self.weights.shape)

    def _position(self, index: int) -> int:
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or index < 0 or index >= len(self.scenario_ids)):
            raise IndexError("scenario index is outside the ordered batch")
        return int(index)

    def scenario_value_matrix(self, indices: Sequence[int] | None = None) -> np.ndarray:
        """Resolve selected rows to target levels in the original physical order.

        A batch valuation adapter may request a bounded block of row positions.
        This does not build curves, interpolate nodes or convert any currencies.
        """
        if indices is None:
            shocks = self.shocks
        else:
            positions = tuple(self._position(i) for i in indices)
            if len(positions) != len(set(positions)):
                raise ValueError("scenario selection has duplicate positions")
            shocks = self.shocks[np.asarray(positions, dtype=np.intp)]
        values = np.empty(shocks.shape, dtype=np.float64)
        base = self.base_array
        for j, axis in enumerate(self.axes):
            values[:, j] = self._shift_column(base[j], shocks[:, j], axis.shift_kind)
        return _finite_array(values, label="scenario values", shape=values.shape)

    def scenario_values(self, index: int) -> Mapping[RiskFactorKey, float]:
        """Return one immutable, explicitly ordered target-level mapping."""
        i = self._position(index)
        # All target levels were already validated at construction. Scalar
        # arithmetic avoids allocating one NumPy matrix per exact callback.
        values = (
            float(base) + float(shock) if axis.shift_kind == "absolute"
            else float(base) * (1.0 + float(shock))
            for axis, base, shock in zip(self.axes, self.base_array, self.shocks[i], strict=True)
        )
        return MappingProxyType(dict(zip(self.factor_keys, values, strict=True)))


__all__ = ["MarketShockBatch", "ShockAxis", "ShiftKind"]
