"""Immutable curve/path geometry for a frozen-state LGM risk graph."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.numerical.log_discount import LogDiscountPoint


@dataclass(frozen=True, slots=True)
class ConditionalBondGeometry:
    curve_id: str
    valuation: date
    maturity: date
    row: int
    h_t: float
    h_maturity: float
    zeta: float
    start: LogDiscountPoint
    end: LogDiscountPoint

    @property
    def key(self):
        return self.curve_id, self.valuation, self.maturity

    def __post_init__(self):
        if (not self.curve_id or self.maturity < self.valuation or self.row < 0
                or any(not isfinite(v) for v in (self.h_t, self.h_maturity, self.zeta))
                or self.zeta < 0 or not isinstance(self.start, LogDiscountPoint)
                or not isinstance(self.end, LogDiscountPoint)):
            raise ValueError("invalid resolved conditional-bond geometry")


@dataclass(frozen=True, slots=True)
class NumeraireGeometry:
    date: date
    row: int
    h: float
    zeta: float
    discount: LogDiscountPoint

    def __post_init__(self):
        if (self.row < 0 or not isfinite(self.h) or not isfinite(self.zeta) or self.zeta < 0
                or not isinstance(self.discount, LogDiscountPoint)):
            raise ValueError("invalid resolved LGM numeraire geometry")
