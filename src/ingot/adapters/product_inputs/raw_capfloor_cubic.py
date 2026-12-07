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
from math import isfinite, sqrt
from pathlib import Path

import QuantLib as ql

from ingot.capfloor.stripping import _native_helper
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdClosure
from ingot.adapters.product_inputs.raw_capfloor import RawUsdCapFloorCase
from .raw_capfloor_vol import build_raw_usd_normal_optionlets


def _cubic(xs: tuple[float, ...], ys: tuple[float, ...], x: float) -> float:
    if len(xs) != len(ys) or len(xs) < 2 or any(b <= a for a, b in zip(xs, xs[1:])):
        raise ValueError("cubic nodes must be increasing and aligned")
    return float(ql.KrugerCubic(xs, ys)(x, True))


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
        along_time = tuple(_cubic(self.strikes, row, strike) for row in self.volatilities)
        value = _cubic(self.fixing_times, along_time, t)
        if not isfinite(value) or value < 0:
            raise ValueError("cubic interpolation produced invalid normal volatility")
        return value


def build_raw_usd_cubic_optionlets(case: RawUsdCapFloorCase,
                                    curves: ExposureUsdClosure,
                                    conventions_path: Path) -> RawUsdCubicOptionlets:
    """Bootstrap all 79 quarterly helpers, then cubic-interpolate both axes."""
    checked = build_raw_usd_normal_optionlets(case, curves, conventions_path)
    if len(checked.residuals) != 228 or checked.max_abs_unit_pv_residual > 1e-12:
        raise ValueError("source-bound normal term grid is incomplete")
    # build_raw_usd_normal_optionlets independently verifies both supplied
    # curve roles and their dated nodes against this same raw source closure.
    # Reuse that checked closure for the stripped surface's projection index.
    source_curves = curves
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    asof = ql.Date(case.asof.day, case.asof.month, case.asof.year)
    strikes = tuple(case.strikes)
    strike_count = len(strikes)
    target = {(r.expiry, r.strike): r for r in checked.residuals}
    try:
        settings.evaluationDate = asof
        ql.IborCoupon.createAtParCoupons()
        calendar = ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
        dc = ql.Actual365Fixed()
        index = ql.USDLibor(ql.Period('3M'), ql.YieldTermStructureHandle(source_curves.usd3m))
        quote_matrix = ql.Matrix(len(case.expiries), strike_count)
        for i, expiry in enumerate(case.expiries):
            for j, strike in enumerate(strikes):
                quote_matrix[i][j] = target[(expiry, strike)].quoted_normal_vol
        term_surface = ql.CapFloorTermVolSurface(0, calendar, ql.Following,
            [ql.Period(e) for e in case.expiries], strikes, quote_matrix, dc)
        term_surface.enableExtrapolation()
        fixing_qdates = tuple(ql.Date.from_date(date.fromisoformat(x))
                              for x in checked.optionlet_fixing_dates)
        fixing_times = tuple(dc.yearFraction(asof, d) for d in fixing_qdates)
        if len(fixing_qdates) != 79:
            raise ValueError('expected 79 quarterly USD optionlet maturities')
        helpers = []
        pillar_qdates = []
        for i in range(len(fixing_qdates)):
            tenor = ql.Period(6 + 3*i, ql.Months)
            row = []
            for strike in strikes:
                helper = _native_helper(index, tenor, strike, asof, calendar)
                kind = ql.CapFloor.Floor if helper.atmRate(source_curves.usd1d) > strike else ql.CapFloor.Cap
                helper = _native_helper(index, tenor, strike, asof, calendar, kind)
                coupons = tuple(ql.as_floating_rate_coupon(cf) for cf in helper.floatingLeg())
                if len(coupons) != i + 1:
                    raise ValueError(f"unexpected quarterly cap/floor helper length {tenor}")
                terms = tuple((dc.yearFraction(asof, c.fixingDate()), float(c.indexFixing()),
                               float(source_curves.usd1d.discount(c.date())) * float(c.accrualPeriod())
                               * float(c.nominal())) for c in coupons)
                if any(abs(t - fixing_times[k]) > 1e-12 for k, (t, _, _) in enumerate(terms)):
                    raise ValueError('helper fixing dates differ from optionlet grid')
                row.append((kind, terms, float(term_surface.volatility(tenor, strike))))
                if len(pillar_qdates) == i:
                    pillar_qdates.append(coupons[-1].fixingDate())
            helpers.append(tuple(row))
        if tuple(pillar_qdates) != fixing_qdates:
            raise ValueError("cubic helper pillar dates are not strictly increasing")
        pillar_times = fixing_times
        # Every quarterly helper adds exactly one fixing date. The earlier
        # coupon vols are already fixed at cubic knots, so solve its terminal
        # caplet from the remaining premium, including tiny positive prices.
        pillars = [[] for _ in strikes]
        for j, strike in enumerate(strikes):
            for i in range(len(fixing_qdates)):
                kind, terms, term_vol = helpers[i][j]
                cp = ql.Option.Call if kind == ql.CapFloor.Cap else ql.Option.Put
                target_pv = sum(weight * float(ql.bachelierBlackFormula(
                    cp, strike, forward, term_vol * sqrt(max(t, 0.0))))
                    for t, forward, weight in terms)
                known = sum(weight * float(ql.bachelierBlackFormula(
                    cp, strike, forward, pillars[j][k] * sqrt(max(t, 0.0))))
                    for k, (t, forward, weight) in enumerate(terms[:-1]))
                remaining = target_pv - known
                t, forward, weight = terms[-1]
                def last_price(vol: float) -> float:
                    return weight * float(ql.bachelierBlackFormula(
                        cp, strike, forward, vol * sqrt(max(t, 0.0))))
                low, high = 1e-8, .5
                if remaining <= 0 or last_price(low) > remaining or last_price(high) < remaining:
                    raise ValueError(f"quarterly cubic strip has no positive root: {6+3*i}M/{strike:g}")
                for _step in range(64):
                    mid = (low + high) / 2
                    if last_price(mid) < remaining:
                        low = mid
                    else:
                        high = mid
                pillars[j].append((low + high) / 2)
        vol_rows = tuple(tuple(pillars[j][i] for j in range(strike_count))
                         for i in range(len(fixing_qdates)))
        if any(not isfinite(v) or v <= 0 for row in vol_rows for v in row):
            raise ValueError("cubic stripped normal vol is nonpositive or nonfinite")
        residuals = []
        for expiry in case.expiries:
            i = round((ql.Period(expiry).length() *
                       (12 if ql.Period(expiry).units() == ql.Years else 1) - 6) / 3)
            if i < 0 or i >= len(fixing_qdates):
                raise ValueError(f'quoted tenor {expiry} is outside quarterly helper grid')
            for j, strike in enumerate(strikes):
                kind, terms, _ = helpers[i][j]
                cp = ql.Option.Call if kind == ql.CapFloor.Cap else ql.Option.Put
                actual = sum(weight * float(ql.bachelierBlackFormula(
                    cp, strike, forward, pillars[j][k] * sqrt(max(t, 0.0))))
                    for k, (t, forward, weight) in enumerate(terms))
                quoted = target[(expiry, strike)]
                residuals.append(CubicCapFloorResidual(quoted.quote_id,
                    quoted.target_unit_pv, actual, actual - quoted.target_unit_pv))
        maximum = max(abs(r.residual_unit_pv) for r in residuals)
        if maximum > 1e-8:
            raise ValueError(f"cubic source helper repricing exceeds 1e-8: {maximum:g}")
        return RawUsdCubicOptionlets(case.asof,
            tuple(date.fromisoformat(x) for x in checked.optionlet_fixing_dates),
            fixing_times, strikes, vol_rows,
            tuple(date(d.year(), d.month(), d.dayOfMonth()) for d in pillar_qdates),
            vol_rows,
            tuple(residuals), checked.source_sha256, maximum)
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
