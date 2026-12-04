"""Immutable market input and calibrated market value objects.

QuantLib curve instances are exposed only by the market layer.  Callers should
regard them as read-only; the surrounding mappings and metadata are immutable.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Selected raw market/configuration values for one valuation."""
    asof: date
    base_currency: str
    quote_values: Mapping[str, float]
    curve_quotes: Mapping[str, tuple[tuple[str, float], ...]]
    currency_discount_curves: Mapping[str, str]
    index_forward_curves: Mapping[str, str]
    fx_spots: Mapping[tuple[str, str], float]

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("snapshot asof must be a date")
        for field in ("quote_values", "curve_quotes", "currency_discount_curves",
                      "index_forward_curves", "fx_spots"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


@dataclass(frozen=True, slots=True)
class BuiltMarket:
    """Calibrated market state; FX rates are CCY2 per CCY1 as of valuation."""
    asof: date
    base_currency: str
    discount_curves: Mapping[str, Any]
    forwarding_curves: Mapping[str, Any]
    fx_spots_asof: Mapping[tuple[str, str], float]
    fixings: Mapping[tuple[str, date], float]
    provenance: Mapping[str, Mapping[str, Any]]

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("built market asof must be a date")
        for field in ("discount_curves", "forwarding_curves", "fx_spots_asof", "fixings"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))
        provenance = {key: MappingProxyType(dict(value))
                      for key, value in self.provenance.items()}
        object.__setattr__(self, "provenance", MappingProxyType(provenance))
