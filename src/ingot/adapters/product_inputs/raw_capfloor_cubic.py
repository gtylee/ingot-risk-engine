"""Source-bound QuantExt-style cubic USD optionlet diagnostic.

Pinned OREData capfloorvolcurve.cpp chooses PiecewiseOptionletStripper<Cubic>
and StrippedOptionletAdapter<Cubic, Cubic> when absent InterpolateOn uses
TermVolatilities, absent InterpolationMethod uses BicubicSpline, and
Extrapolation is Linear. QuantLib's Cubic factory defaults to Kruger slopes.
The QuantExt term surface uses QuantLib::BicubicSpline, as does the QL term
surface here. All 79 quarterly helpers use interpolated term quotes, while
only 12 tenors are quoted. This is a mathematical diagnostic, not a native
QuantExt execution or a live QL vol handle.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path

import QuantLib as ql

from ingot.capfloor.cubic_stripping import cubic_interpolate, strip_cubic_normal_optionlets
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdClosure
from ingot.adapters.product_inputs.raw_capfloor import RawUsdCapFloorCase
from .raw_capfloor_vol import build_raw_usd_normal_optionlets


@dataclass(frozen=True, slots=True)
class CubicCapFloorResidual:
    quote_id: str
    target_unit_pv: float
    cubic_unit_pv: float
    residual_unit_pv: float


@dataclass(frozen=True, slots=True)
class RawUsdCubicOptionlets:
    asof: date
    fixing_dates: tuple[date, ...]
    fixing_times: tuple[float, ...]
    strikes: tuple[float, ...]
    volatilities: tuple[tuple[float, ...], ...]
    pillar_dates: tuple[date, ...]
    pillar_volatilities: tuple[tuple[float, ...], ...]
    residuals: tuple[CubicCapFloorResidual, ...]
    source_sha256: tuple[tuple[str, str], ...]
    max_abs_unit_pv_residual: float
    source: str = "pinned_raw_QuantExt_Cubic_Cubic_mathematical_diagnostic"

    def volatility(self, fixing_date: date, strike: float,
                   *, extrapolate: bool = False) -> float:
        """Normal rate volatility; reject unvalidated extrapolation by default."""
        if not isinstance(fixing_date, date) or not isfinite(strike):
            raise ValueError("finite strike and fixing date required")
        t = (fixing_date - self.asof).days / 365.0
        if t < 0:
            raise ValueError("optionlet fixing date precedes valuation date")
        if not extrapolate and (t < self.fixing_times[0] or t > self.fixing_times[-1]
                                or strike < self.strikes[0] or strike > self.strikes[-1]):
            raise ValueError("cubic optionlet query outside calibrated date/strike grid")
        # The final QuantExt StrippedOptionletAdapter<Cubic,Cubic> applies
        # cubic extrapolation even before the first fixing. flatFirstPeriod
        # governs the pillar curve used during stripping, not this adapter.
        along_time = tuple(cubic_interpolate(self.strikes, row, strike) for row in self.volatilities)
        value = cubic_interpolate(self.fixing_times, along_time, t)
        if not isfinite(value) or value < 0:
            raise ValueError("cubic interpolation produced invalid normal volatility")
        return value


def build_raw_usd_cubic_optionlets(case: RawUsdCapFloorCase,
                                    curves: ExposureUsdClosure,
                                    conventions_path: Path) -> RawUsdCubicOptionlets:
    """Verify the legacy selected USD fixture, then reuse generic cubic stripping."""
    checked = build_raw_usd_normal_optionlets(case, curves, conventions_path)
    if len(checked.residuals) != 228 or checked.max_abs_unit_pv_residual > 1e-12:
        raise ValueError("source-bound normal term grid is incomplete")
    target = {(r.expiry, r.strike): r for r in checked.residuals}
    strikes = tuple(case.strikes)
    grid = strip_cubic_normal_optionlets(
        asof=ql.Date.from_date(case.asof), calendar=ql.UnitedKingdom(ql.UnitedKingdom.Exchange),
        convention=ql.Following, day_counter=ql.Actual365Fixed(),
        index=ql.USDLibor(ql.Period("3M"), ql.YieldTermStructureHandle(curves.usd3m)),
        discount_curve=curves.usd1d, expiries=tuple(case.expiries), strikes=strikes,
        term_vols=tuple(tuple(target[(expiry,k)].quoted_normal_vol for k in strikes)
                        for expiry in case.expiries), at_par=True,
        # The existing detailed report used this positive lower root bound.
        # Retain its exact deterministic solver convention in the caller,
        # without duplicating the generic cubic numerical kernel.
        minimum_normal_volatility=1e-8)
    fixing_dates = tuple(d.to_date() for d in grid.fixing_dates)
    if tuple(day.isoformat() for day in fixing_dates) != checked.optionlet_fixing_dates:
        raise ValueError("generic strip fixing dates differ from independently checked source grid")
    residuals = tuple(CubicCapFloorResidual(target[(expiry,strike)].quote_id,
                        target[(expiry,strike)].target_unit_pv, actual,
                        actual-target[(expiry,strike)].target_unit_pv)
                        for expiry,strike,_,actual in grid.quote_residuals)
    maximum = max(abs(r.residual_unit_pv) for r in residuals)
    if maximum > 1e-8:
        raise ValueError(f"cubic source helper repricing exceeds 1e-8: {maximum:g}")
    return RawUsdCubicOptionlets(case.asof, fixing_dates, grid.fixing_times, strikes,
        grid.vols, fixing_dates, grid.vols, residuals, checked.source_sha256, maximum)
