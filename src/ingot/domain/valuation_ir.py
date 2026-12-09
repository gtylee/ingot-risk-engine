"""Identity of resolved numerical inputs and distinct named market roles."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
import json
from typing import Literal

from ingot.domain.risk_objective import RiskAxis

CurveRole = Literal["discount", "projection"]


@dataclass(frozen=True, slots=True)
class CurveBinding:
    """Select a physical curve for a currency discount or named-index role."""

    currency: str
    role: CurveRole
    curve_id: str
    index: str | None = None

    def __post_init__(self) -> None:
        currency = self.currency.strip().upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("curve binding currency must be a three-letter code")
        if self.role not in {"discount", "projection"} or not isinstance(self.curve_id, str) or not self.curve_id.strip():
            raise ValueError("valid curve role and ID required")
        if self.role == "projection":
            if not isinstance(self.index, str) or not self.index.strip():
                raise ValueError("projection binding requires a named index")
            index = self.index.strip().upper()
            if not index.startswith(currency + "-"):
                raise ValueError("projection index currency differs from curve binding")
            object.__setattr__(self, "index", index)
        elif self.index is not None:
            raise ValueError("discount binding cannot name a projection index")
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "curve_id", self.curve_id.strip())


@dataclass(frozen=True, slots=True)
class ValuationIR:
    """Source-resolved selection identity, not a second product engine."""

    asof: date
    valuation_currency: str
    measure: str
    market_configuration: str
    curve_bindings: tuple[CurveBinding, ...]
    curve_sources: tuple[tuple[str, str], ...]
    risk_axis: RiskAxis
    index_convention_identity: str | None = field(default=None, repr=False)
    identity: str = field(init=False)

    def __post_init__(self) -> None:
        currency = self.valuation_currency.strip().upper() if isinstance(self.valuation_currency, str) else ""
        if type(self.asof) is not date or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("valuation IR requires a calendar asof and currency")
        if any(not isinstance(x, str) or not x.strip() for x in (self.measure, self.market_configuration)):
            raise ValueError("valuation IR requires measure and selected market configuration")
        bindings = tuple(self.curve_bindings)
        if not bindings or any(not isinstance(b, CurveBinding) for b in bindings):
            raise ValueError("valuation IR requires explicit curve bindings")
        roles = tuple((b.currency, b.role, b.index) for b in bindings)
        if len(roles) != len(set(roles)):
            raise ValueError("valuation IR has duplicate named curve-role bindings")
        sources = tuple((key, digest) for key, digest in self.curve_sources)
        source_ids = tuple(key for key, _ in sources)
        if (len(source_ids) != len(set(source_ids)) or set(source_ids) != {b.curve_id for b in bindings}
                or any(not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                       for _, digest in sources)):
            raise ValueError("curve sources must identify each selected physical curve exactly")
        if not isinstance(self.risk_axis, RiskAxis):
            raise ValueError("valuation IR requires typed risk axis")
        bindings = tuple(sorted(bindings, key=lambda b: (b.currency, b.role, b.index or "", b.curve_id)))
        sources = tuple(sorted(sources))
        measure, configuration = self.measure.strip(), self.market_configuration.strip()
        payload = (self.asof.isoformat(), currency, measure, configuration,
                   tuple((b.currency, b.role, b.index, b.curve_id) for b in bindings),
                   sources, self.risk_axis.identity)
        if self.index_convention_identity is not None:
            declared = self.index_convention_identity
            if not isinstance(declared, str) or len(declared) != 64 or any(c not in "0123456789abcdef" for c in declared):
                raise ValueError("index convention identity must be a SHA256")
            payload += (declared,)
        identity = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        object.__setattr__(self, "valuation_currency", currency)
        object.__setattr__(self, "measure", measure)
        object.__setattr__(self, "market_configuration", configuration)
        object.__setattr__(self, "curve_bindings", bindings)
        object.__setattr__(self, "curve_sources", sources)
        object.__setattr__(self, "identity", identity)
