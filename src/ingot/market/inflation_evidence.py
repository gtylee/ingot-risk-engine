"""Immutable measurements from a live zero-inflation calibration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite


@dataclass(frozen=True, slots=True)
class InflationPillarEvidence:
    pillar_date: date
    quote_id: str
    quote_value: float
    time: float
    zero_rate: float
    cpi: float

    def __post_init__(self):
        if (not isinstance(self.pillar_date, date) or not self.quote_id
                or not all(isfinite(x) for x in (self.quote_value, self.time,
                                                  self.zero_rate, self.cpi))
                or self.time < 0 or self.cpi <= 0):
            raise ValueError("invalid zero-inflation calibration pillar")


@dataclass(frozen=True, slots=True)
class InflationHelperExchange:
    """Live helper maturity geometry and signed unit-notional exchanges."""

    pillar_date: date
    quote_id: str
    pay_date: date
    fixed_growth: float
    indexed_growth: float
    fixing_date: date
    fixing_value: float

    def __post_init__(self):
        if (any(not isinstance(value, date) for value in
                (self.pillar_date, self.pay_date, self.fixing_date)) or not self.quote_id
                or self.fixing_date > self.pay_date
                or not all(isfinite(x) for x in (self.fixed_growth, self.indexed_growth,
                                                  self.fixing_value))
                or self.fixing_value <= 0):
            raise ValueError("invalid zero-inflation helper exchange")


@dataclass(frozen=True, slots=True)
class ZeroInflationCalibrationEvidence:
    day_counter: str
    base_date: date
    base_cpi: float
    pillars: tuple[InflationPillarEvidence, ...]
    exchanges: tuple[InflationHelperExchange, ...]
    cashflow_blocker: str = ""

    def __post_init__(self):
        pillars, exchanges = tuple(self.pillars), tuple(self.exchanges)
        if (not self.day_counter or not isinstance(self.base_date, date)
                or not isfinite(self.base_cpi) or self.base_cpi <= 0 or not pillars
                or any(not isinstance(p, InflationPillarEvidence) for p in pillars)
                or len({p.pillar_date for p in pillars}) != len(pillars)
                or len({p.quote_id for p in pillars}) != len(pillars)
                or any(not isinstance(r, InflationHelperExchange) for r in exchanges)
                or (bool(exchanges) == bool(self.cashflow_blocker))
                or (exchanges and tuple((r.pillar_date, r.quote_id) for r in exchanges)
                    != tuple((p.pillar_date, p.quote_id) for p in pillars))):
            raise ValueError("invalid zero-inflation calibration evidence")
        object.__setattr__(self, "pillars", pillars)
        object.__setattr__(self, "exchanges", exchanges)
