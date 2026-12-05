"""Date and source-identity bindings for reduced FX event results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
import json
from typing import Mapping, Sequence

from ingot.reports.schema import name

def _event_trade_data_digest(
    trade_id: str,
    product: str,
    trade_data: Mapping[str, object],
    event_date: date,
    valuation_date: date,
    source_sha256: Sequence[tuple[str, str]],
) -> str:
    values: dict[str, object] = {}
    for key, value in trade_data.items():
        if isinstance(value, datetime):
            raise ValueError("event-bound trade data cannot contain datetime values")
        if isinstance(value, date):
            values[key] = {"date": value.isoformat()}
        elif type(value) in (str, bool, int, float):
            values[key] = value
        else:
            raise ValueError(f"event-bound trade data has unsupported value for {key!r}")
    payload = {
        "trade_id": trade_id,
        "product": product,
        "event_date": event_date.isoformat(),
        "valuation_date": valuation_date.isoformat(),
        "source_sha256": sorted(tuple(item) for item in source_sha256),
        "trade_data": values,
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True, slots=True)
class AdditionalResultsEventContext:
    """Source-bound date facts for a native engine that omits expired results."""

    trade_id: str
    product: str
    event_status: str
    event_date: date
    valuation_date: date
    source_sha256: tuple[tuple[str, str], ...]
    trade_data_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", name(self.trade_id, "event-context trade id"))
        if self.product not in {"FxForward", "FxOption"}:
            raise ValueError("event context is only supported for FX forwards and options")
        expected_status = {"FxForward": "settled", "FxOption": "expired"}[self.product]
        if self.event_status != expected_status:
            raise ValueError(f"{self.product} event context must be marked {expected_status}")
        for field_name in ("event_date", "valuation_date"):
            value = getattr(self, field_name)
            if isinstance(value, datetime) or not isinstance(value, date):
                raise ValueError(f"event-context {field_name} must be a date")
        if not isinstance(self.source_sha256, (tuple, list)):
            raise ValueError("event-context source identities must be a sequence")
        source_items = []
        for item in self.source_sha256:
            if (not isinstance(item, (tuple, list)) or len(item) != 2
                    or not isinstance(item[0], str) or not isinstance(item[1], str)):
                raise ValueError("event-context source identities must be name/SHA-256 pairs")
            source_items.append((item[0], item[1]))
        sources = tuple(sorted(source_items))
        required_sources = {"curveconfig", "conventions", "market", "ore_fx", "portfolio", "pricingengine"}
        if (len(sources) != len(required_sources)
                or {item[0] for item in sources} != required_sources
                or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                       for _, digest in sources)):
            raise ValueError("event context must retain all six source SHA-256 identities")
        if (not isinstance(self.trade_data_sha256, str) or len(self.trade_data_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.trade_data_sha256)):
            raise ValueError("event context trade-data digest must be lowercase SHA-256")
        object.__setattr__(self, "source_sha256", sources)

    @classmethod
    def bind(
        cls,
        *,
        trade_id: str,
        product: str,
        event_status: str,
        event_date: date,
        valuation_date: date,
        source_sha256: Sequence[tuple[str, str]],
        trade_data: Mapping[str, object],
    ) -> AdditionalResultsEventContext:
        if (isinstance(event_date, datetime) or not isinstance(event_date, date)
                or isinstance(valuation_date, datetime) or not isinstance(valuation_date, date)):
            raise ValueError("event-context dates must be date values")
        source_items = tuple(tuple(item) for item in source_sha256)
        return cls(
            trade_id, product, event_status, event_date, valuation_date,
            source_items,
            _event_trade_data_digest(
                trade_id, product, trade_data, event_date, valuation_date, source_items,
            ),
        )
