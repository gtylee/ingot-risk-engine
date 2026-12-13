"""Measured source evidence for the bounded commodity calibration report."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite


def _name(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n"):
        raise ValueError(f"invalid {field}")


@dataclass(frozen=True, slots=True)
class CommodityPricePillar:
    date: date
    time: float
    quote_id: str
    price: float

    def __post_init__(self) -> None:
        _name(self.quote_id, "commodity price quote")
        if type(self.date) is not date or not isfinite(self.time) or self.time <= 0 or not isfinite(self.price):
            raise ValueError("commodity price calibration needs a finite future dated pillar")


@dataclass(frozen=True, slots=True)
class CommodityPriceDetails:
    curve_id: str
    currency: str
    calendar: str
    day_counter: str
    pillars: tuple[CommodityPricePillar, ...]

    def __post_init__(self) -> None:
        _name(self.curve_id, "commodity price curve ID")
        if (not isinstance(self.currency, str) or len(self.currency) != 3 or not self.currency.isascii()
                or not self.currency.isalpha() or not self.currency.isupper()):
            raise ValueError("invalid commodity curve currency")
        _name(self.calendar, "commodity term structure calendar")
        _name(self.day_counter, "commodity price model clock")
        pillars = tuple(self.pillars)
        if not all(isinstance(p, CommodityPricePillar) for p in pillars):
            raise ValueError("commodity price report requires typed measured pillars")
        dates = tuple(p.date for p in pillars)
        times = tuple(p.time for p in pillars)
        if (len(dates) < 2 or any(b <= a for a, b in zip(dates, dates[1:]))
                or any(b <= a for a, b in zip(times, times[1:]))
                or len({p.quote_id for p in pillars}) != len(dates)):
            raise ValueError("commodity price report requires ordered, distinct measured pillars")
        object.__setattr__(self, "pillars", pillars)


@dataclass(frozen=True, slots=True)
class CommodityVolatilityNode:
    expiry: date
    strike: float
    quote_id: str
    volatility: float

    def __post_init__(self) -> None:
        _name(self.quote_id, "commodity option source quote")
        if (type(self.expiry) is not date or not isfinite(self.strike) or self.strike <= 0
                or not isfinite(self.volatility) or self.volatility <= 0):
            raise ValueError("commodity volatility calibration requires positive measured Black nodes")


@dataclass(frozen=True, slots=True)
class CommodityVolatilityDetails:
    curve_id: str
    calendar: str
    day_counter: str
    nodes: tuple[CommodityVolatilityNode, ...]

    def __post_init__(self) -> None:
        _name(self.curve_id, "commodity volatility curve ID")
        _name(self.calendar, "commodity volatility calendar")
        _name(self.day_counter, "commodity volatility clock")
        nodes = tuple(self.nodes)
        if not all(isinstance(p, CommodityVolatilityNode) for p in nodes):
            raise ValueError("commodity volatility metadata requires typed measured nodes")
        expiries, strikes = {p.expiry for p in nodes}, {p.strike for p in nodes}
        if (not expiries or len(strikes) < 2 or len(expiries) * len(strikes) != len(nodes)
                or len({(p.expiry, p.strike) for p in nodes}) != len(nodes)
                or len({p.quote_id for p in nodes}) != len(nodes)):
            raise ValueError("commodity volatility metadata requires every measured grid node")
        object.__setattr__(self, "nodes", nodes)
