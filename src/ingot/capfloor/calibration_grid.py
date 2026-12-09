"""Normalized cap/floor calibration coordinates after market-role selection."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class NormalizedCapFloorGrid:
    """Immutable rectangular absolute-strike quote grid with real quote IDs."""

    expiries: tuple[str, ...]
    strikes: tuple[float, ...]
    volatilities: tuple[tuple[float, ...], ...]
    quote_ids: tuple[tuple[str, ...], ...]

    @classmethod
    def from_points(cls, *, expiries, points: Mapping[str, Mapping[float, tuple[float,str]]]):
        ordered = tuple(expiries)
        strikes = tuple(sorted({k for row in points.values() for k in row}))
        if not ordered or not strikes or set(ordered) != set(points):
            raise UnsupportedInputError("cap/floor quote grid requires nonempty selected expiries and strikes")
        for expiry in ordered:
            if set(points[expiry]) != set(strikes):
                raise UnsupportedInputError(
                    "cap/floor term-vol grid must be rectangular; missing strike quotes are not filled")
        vols = tuple(tuple(points[e][k][0] for k in strikes) for e in ordered)
        ids = tuple(tuple(points[e][k][1] for k in strikes) for e in ordered)
        if (any(not isfinite(k) for k in strikes)
                or any(not isfinite(v) or v < 0 for row in vols for v in row)
                or any(not isinstance(qid,str) or not qid for row in ids for qid in row)):
            raise ValueError("cap/floor normalized quote values and identities must be valid")
        return cls(ordered,strikes,vols,ids)


@dataclass(frozen=True, slots=True)
class BoundOptionletCurves:
    """The three already selected curve roles; only stripping feeds the fit."""

    asof: date
    pricing_discount: ql.YieldTermStructure
    projection: ql.YieldTermStructure
    stripping_discount: ql.YieldTermStructure
    index_override: IndexOverrideSpec | None = None


@dataclass(frozen=True, slots=True)
class ResolvedOptionletConventions:
    """Numerical conventions independent of XML field names or native recipes."""

    index: str
    rate_period: str
    calendar: str
    business_day_convention: str
    day_counter: str
    settlement_days: int
    input_type: str
    input_model: str
    input_displacement: float
    output_model: str
    output_displacement: float
    interpolate_on: str
    time_interpolation: str
    strike_interpolation: str
    at_par_coupons: bool
    allow_extrapolation: bool
    rate_computation_period: str | None
    # The XML adapter preserves ORE's settled-node clock and first-fixing clamp.
    source_direct_ore_compatibility: bool = False
    calibration_quote_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HelperPremiumReceipt:
    expiry: str
    strike: float
    fixing_dates: tuple[date, ...]
    target_unit_premium: float
    fitted_unit_premium: float

    @property
    def residual(self) -> float:
        return self.fitted_unit_premium - self.target_unit_premium
