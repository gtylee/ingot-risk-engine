"""Immutable physical P-measure market shock batches, separate from XVA paths."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np

from ingot.domain.risk_objective import RiskAxis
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


def _finite_array(value, *, label: str, shape: tuple[int, ...]) -> np.ndarray:
    """Make a truly immutable, owned float64 snapshot, not a writable view.

    A bytes backing prevents recipients from re-enabling NumPy write flags.
    """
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
            array = np.ascontiguousarray(raw, dtype="<f8")
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a real numeric array of shape {shape}") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite float64 values")
    return np.frombuffer(array.tobytes(order="C"), dtype="<f8").reshape(shape)


def _validated_weights(values, *, count: int) -> np.ndarray:
    weights = _finite_array(values, label="scenario weights", shape=(count,))
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("scenario weights must be nonnegative with positive total mass")
    return weights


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


@dataclass(frozen=True, slots=True, eq=False)
class MarketShockBatch:
    """A labelled, weighted set of joint market shocks under the P measure.

    Every row is a scenario (including zero-shock rows if explicitly provided).
    The separate base values and base_id describe the reference market, never
    inferred from row zero. Factor order is caller-owned and preserved. Base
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
    shocks: np.ndarray
    weights: np.ndarray
    base_values: Mapping[RiskFactorKey, float]
    base_id: str
    reporting_currency: str
    provenance: str
    measure: Literal["P"] = "P"
    risk_axis: RiskAxis = field(init=False)
    base_array: np.ndarray = field(init=False, repr=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.measure != "P":
            raise ValueError("market shock batches require P measure (not Q-measure XVA paths)")
        if isinstance(self.scenario_ids, str):
            raise ValueError("scenario_ids must be an ordered sequence of IDs")
        ids = tuple(_identifier(v, "scenario ID") for v in self.scenario_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("scenario IDs must be nonempty and unique")
        base_id = _identifier(self.base_id, "base market ID")
        provenance = _identifier(self.provenance, "scenario provenance")
        currency = _currency(self.reporting_currency)

        axes = tuple(self.axes)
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

        if not isinstance(self.base_values, Mapping) or set(self.base_values) != set(keys):
            raise ValueError("base_values must cover exactly the ordered shock factors")
        base_values: dict[RiskFactorKey, float] = {}
        for key in keys:
            value = self.base_values[key]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError("base factor values must be finite real numbers")
            try:
                base_values[key] = float(value)
            except (OverflowError, TypeError) as exc:
                raise ValueError("base factor values must be finite float64 numbers") from exc
        base = _finite_array(tuple(base_values.values()), label="base factors", shape=(len(axes),))
        shocks = _finite_array(self.shocks, label="market shocks", shape=(len(ids), len(axes)))
        weights = _validated_weights(self.weights, count=len(ids))

        # Validate actual target levels before the pricing adapter sees any row.
        # Work column-wise to avoid materializing a second full shock matrix.
        for j, axis in enumerate(axes):
            _validate_factor_values(axis.key, base[j:j+1])
            _validate_factor_values(axis.key, self._shift_column(base[j], shocks[:, j], axis.shift_kind))

        # Length-prefixed JSON header, canonical physical axis identity, and
        # little-endian float64 bytes preserve order, shape and source lineage.
        header = json.dumps(
            ("ingot-market-shock-batch-v1", ids, risk_axis.identity,
             tuple(axis.shift_kind for axis in axes), base_id, currency, provenance, self.measure),
            ensure_ascii=True, separators=(",", ":"),
        ).encode("utf-8")
        digest = sha256()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        for array in (base, shocks, weights):
            digest.update(memoryview(array).cast("B"))

        object.__setattr__(self, "scenario_ids", ids)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "base_id", base_id)
        object.__setattr__(self, "reporting_currency", currency)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "risk_axis", risk_axis)
        object.__setattr__(self, "base_values", MappingProxyType(base_values))
        object.__setattr__(self, "base_array", base)
        object.__setattr__(self, "shocks", shocks)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "digest", digest.hexdigest())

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
        for j, axis in enumerate(self.axes):
            values[:, j] = self._shift_column(self.base_array[j], shocks[:, j], axis.shift_kind)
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
