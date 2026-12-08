"""Typed scalar objectives and ordered risk axes for derivative calculations."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Literal

from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey


MarketTreatment = Literal["frozen_market", "rebuilt_market", "recalibrated_market"]
DerivativeMethod = Literal["pathwise", "implicit", "finite_difference", "hybrid"]


@dataclass(frozen=True, slots=True)
class RiskObjective:
    """Meaning and units of one scalar being differentiated."""

    name: str
    value_unit: str
    measure: str
    market_treatment: MarketTreatment
    derivative_method: DerivativeMethod
    value_currency: str | None = None

    def __post_init__(self) -> None:
        for name in ("name", "value_unit", "measure"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"risk objective {name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        if self.market_treatment not in {
            "frozen_market", "rebuilt_market", "recalibrated_market"
        }:
            raise ValueError("unsupported market treatment")
        if self.derivative_method not in {"pathwise", "implicit", "finite_difference", "hybrid"}:
            raise ValueError("unsupported derivative method")
        if self.value_currency is not None:
            currency = (self.value_currency.strip().upper()
                        if isinstance(self.value_currency, str) else "")
            if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
                raise ValueError("value_currency must be a three-letter code or None")
            object.__setattr__(self, "value_currency", currency)


@dataclass(frozen=True, slots=True)
class RiskAxis:
    """Canonical ordered physical risk nodes, never per-role duplicates."""

    definitions: tuple[RiskFactorDefinition, ...]
    identity: str = field(init=False)

    def __post_init__(self) -> None:
        definitions = tuple(self.definitions)
        if not definitions or any(not isinstance(x, RiskFactorDefinition) for x in definitions):
            raise ValueError("risk axis requires ordered RiskFactorDefinition values")
        keys = tuple(x.key for x in definitions)
        sources = tuple(x.source_key for x in definitions)
        if len(keys) != len(set(keys)) or len(sources) != len(set(sources)):
            raise ValueError("risk axis physical factor keys and sources must be unique")
        payload = tuple(
            (x.key.kind, x.key.qualifier, x.key.coordinate, x.key.coordinate_types,
             x.representation, x.unit, x.currency, x.domain,
             type(x.source_key).__name__, x.source_key.value)
            for x in definitions)
        identity = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "definitions", definitions)

    @property
    def keys(self) -> tuple[RiskFactorKey, ...]:
        return tuple(definition.key for definition in self.definitions)
