"""Typed, engine-independent risk-factor identities and definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from math import isfinite
from typing import Iterable, Mapping


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _number_text(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _coordinate_value(value: object) -> tuple[str, str]:
    if isinstance(value, bool):
        raise ValueError("risk-factor coordinate values cannot be booleans")
    if isinstance(value, datetime):
        return "datetime", value.isoformat()
    if isinstance(value, date):
        return "date", value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("risk-factor coordinate values must be finite")
        return "number", _number_text(value)
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("risk-factor coordinate values must be finite")
        return "number", _number_text(Decimal(str(value)))
    if isinstance(value, int):
        return "number", str(value)
    if isinstance(value, str):
        return "text", value.strip()
    raise ValueError(f"unsupported risk-factor coordinate value: {type(value).__name__}")


def _fx_pair(value: str) -> str:
    """Keep the supplied base/quote orientation; rates are quote per base."""
    pair = value.strip().upper()
    if "/" in pair:
        parts = pair.split("/")
    elif len(pair) == 6 and pair.isascii() and pair.isalpha():
        parts = (pair[:3], pair[3:])
    else:
        raise ValueError("FX spot qualifier must name an oriented pair such as EUR/USD")
    if (len(parts) != 2 or any(len(ccy) != 3 or not ccy.isascii() or not ccy.isalpha()
                               for ccy in parts) or parts[0] == parts[1]):
        raise ValueError("FX spot pair must contain two distinct three-letter currencies")
    return f"{parts[0]}/{parts[1]}"


@dataclass(frozen=True, slots=True)
class RiskFactorKey:
    """Canonical semantic identity, independent of an ORE array position.

    ``coordinate`` is a labelled set such as ``{"expiry": "10Y",
    "tenor": "5Y", "strike": 0.02}``. Coordinate labels are case-folded
    and sorted; numeric values normalize across integer, float, and Decimal
    inputs while text values retain their labels. FX spot qualifiers are
    oriented ``BASE/QUOTE`` pairs, with rates expressed as quote currency per
    unit of base currency.
    """

    kind: str
    qualifier: str
    coordinate: tuple[tuple[str, str], ...] | Mapping[str, object] = ()
    _coordinate_types: tuple[tuple[str, str], ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        kind = _text(self.kind, "risk-factor kind").upper().replace("-", "_").replace(" ", "_")
        qualifier = _text(self.qualifier, "risk-factor qualifier")
        if kind == "FX_SPOT":
            qualifier = _fx_pair(qualifier)
        raw: Iterable[tuple[object, object]]
        raw = self.coordinate.items() if isinstance(self.coordinate, Mapping) else self.coordinate
        coordinates: dict[str, tuple[str, str]] = {}
        try:
            pairs = tuple(raw)
        except TypeError as exc:
            raise ValueError("risk-factor coordinate must be a mapping or label/value pairs") from exc
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("risk-factor coordinates must be label/value pairs")
            label = _text(pair[0], "coordinate label").casefold()
            if label in coordinates:
                raise ValueError(f"duplicate risk-factor coordinate {label!r}")
            value_type, value = _coordinate_value(pair[1])
            if not value:
                raise ValueError(f"coordinate {label!r} must have a value")
            coordinates[label] = (value_type, value)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "qualifier", qualifier)
        object.__setattr__(self, "coordinate", tuple(sorted(
            (label, value) for label, (_value_type, value) in coordinates.items())))
        object.__setattr__(self, "_coordinate_types", tuple(sorted(
            (label, value_type) for label, (value_type, _value) in coordinates.items())))

    @property
    def sort_key(self) -> tuple[object, ...]:
        return self.kind, self.qualifier, self.coordinate_types, self.coordinate

    @property
    def coordinate_types(self) -> tuple[tuple[str, str], ...]:
        """Declared coordinate value kinds, e.g. numeric strike vs text tenor."""
        return self._coordinate_types

    def coordinate_value(self, label: str) -> str | None:
        return dict(self.coordinate).get(label.casefold())

    def coordinate_type(self, label: str) -> str | None:
        return dict(self.coordinate_types).get(label.casefold())


@dataclass(frozen=True, slots=True)
class QuoteKey:
    """Identity for an observed market quote, kept distinct from built nodes."""

    value: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _text(self.value, "quote key"))


@dataclass(frozen=True, slots=True)
class BuiltNodeKey:
    """Identity for a constructed market object, not a raw quote identifier."""

    value: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _text(self.value, "built-node key"))


@dataclass(frozen=True, slots=True)
class RiskFactorDefinition:
    """Meaning and market representation associated with one semantic factor."""

    key: RiskFactorKey
    representation: str
    unit: str
    currency: str | None
    domain: str
    source_key: QuoteKey | BuiltNodeKey

    def __post_init__(self) -> None:
        if not isinstance(self.key, RiskFactorKey):
            raise ValueError("risk-factor definition key must be a RiskFactorKey")
        for name in ("representation", "unit", "domain"):
            object.__setattr__(self, name, _text(getattr(self, name), f"risk-factor {name}"))
        if self.currency is not None:
            currency = _text(self.currency, "risk-factor currency").upper()
            if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
                raise ValueError("risk-factor currency must be a three-letter code or None")
            object.__setattr__(self, "currency", currency)
        if not isinstance(self.source_key, (QuoteKey, BuiltNodeKey)):
            raise ValueError("risk-factor source_key must be a QuoteKey or BuiltNodeKey")
