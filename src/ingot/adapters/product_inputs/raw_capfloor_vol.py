"""Pinned Exposure USD normal cap term vols and QL optionlet stripping.

The stripping discount is USD1D and the index projection is USD3M. The
selected trade-pricing USD-IN-EUR discount curve is a separate dependency.
This QL OptionletStripper1/StrippedOptionletAdapter calculation uses QL's
linear stripped-vol interpolation. The pinned QuantExt implementation uses a
piecewise cubic strip and cubic adapter; quote repricing here does not prove
surface equivalence between those algorithms.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

import QuantLib as ql

from ingot.capfloor.stripping import _native_helper
from ingot.adapters.market_inputs.exposure_usd import (ExposureUsdClosure,
    ExposureUsdSources, build_exposure_usd_closure)
from ingot.adapters.product_inputs.raw_capfloor import RawUsdCapFloorCase


@dataclass(frozen=True, slots=True)
class RawCapFloorQuoteResidual:
    quote_id: str
    expiry: str
    strike: float
    quoted_normal_vol: float
    target_unit_pv: float
    stripped_unit_pv: float
    residual_unit_pv: float


@dataclass(frozen=True, slots=True)
class RawUsdNormalOptionlets:
    # Immutable dated results: QL's zero-settlement surface is tied to the
    # process evaluation date, so returning its live handle would be unsafe.
    optionlet_fixing_dates: tuple[str, ...]
    optionlet_strikes: tuple[tuple[float, ...], ...]
    optionlet_volatilities: tuple[tuple[float, ...], ...]
    residuals: tuple[RawCapFloorQuoteResidual, ...]
    source_sha256: tuple[tuple[str, str], ...]
    min_optionlet_vol: float
    zero_optionlet_count: int
    zero_optionlet_target_unit_pv: float | None
    max_abs_unit_pv_residual: float
    source: str = "pinned_raw_quotes_ql_linear_strip_diagnostic_no_runtime_handle"


def _dated_nodes(curve: ql.YieldTermStructure) -> tuple[tuple[str, float], ...]:
    if curve.dayCounter().name() != "Actual/365 (Fixed)":
        raise ValueError("USD source curve day counter differs from pinned closure")
    return tuple((str(day.ISO()), float(df)) for day, df in
                 zip(curve.dates(), curve.discounts()))


def build_raw_usd_normal_optionlets(case: RawUsdCapFloorCase,
                                     curves: ExposureUsdClosure,
                                     conventions_path: Path) -> RawUsdNormalOptionlets:
    """Build the selected 12x19 grid without filling, smoothing, or fitting.

    Residuals independently price ORE-style helpers with flat quoted vols and
    with stripped optionlets, using the same USD1D discount and USD3M index.
    """
    if case.asof != curves.asof or case.asof.isoformat() != "2016-02-05":
        raise ValueError("cap/floor and source curve dates must match pinned Exposure date")
    if (case.vol_curve_id, case.vol_type, case.index, case.discount_curve_id,
            case.projection_curve_id, case.input_type, case.settlement_days,
            case.interpolation_method) != (
            "USD_CF_N", "Normal", "USD-LIBOR-3M", "Yield/USD/USD1D",
            "Yield/USD/USD3M", "TermVolatilities (implicit)", 0,
            "BicubicSpline (implicit)"):
        raise ValueError("unsupported USD cap/floor volatility configuration")
    names = ("curveconfig", "conventions", "market")
    source_files = (case.source_paths[2], Path(conventions_path).resolve(), case.source_paths[4])
    hashes = tuple((name, sha256(path.read_bytes()).hexdigest()) for name, path in zip(names, source_files))
    if hashes != curves.source_sha256 or (hashes[0][1], hashes[2][1]) != (
            case.source_sha256[2], case.source_sha256[4]):
        raise ValueError("cap/floor quotes and USD curves must share identical pinned raw sources")
    # Hash labels alone cannot bind a supplied closure's curve roles: a caller
    # could swap its two objects or alter a DF while retaining the same labels.
    source_curves = build_exposure_usd_closure(ExposureUsdSources(*source_files,
                                                                  asof=case.asof))
    for role in ("usd1d", "usd3m"):
        supplied = getattr(curves, role)
        expected = getattr(source_curves, role)
        if type(supplied) is not type(expected):
            raise ValueError(f"{role} interpolation type differs from pinned source closure")
        if (supplied.referenceDate() != expected.referenceDate()
                or _dated_nodes(supplied) != _dated_nodes(expected)):
            raise ValueError(f"{role} dated curve nodes differ from pinned source closure")
    quotes: dict[str, float] = {}
    for line in case.source_paths[4].read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1].startswith("CAPFLOOR/RATE_NVOL/USD/"):
            try:
                value = float(fields[2])
            except ValueError as exc:
                raise ValueError(f"invalid USD normal quote {fields[1]}") from exc
            if fields[0] != "20160205" or fields[1] in quotes or not isfinite(value) or value < 0:
                raise ValueError(f"invalid or duplicate USD normal quote {fields[1]}")
            quotes[fields[1]] = value
    tenors = [ql.Period(text) for text in case.expiries]
    strikes = list(case.strikes)
    matrix = ql.Matrix(len(tenors), len(strikes))
    keys = []
    for i, expiry in enumerate(case.expiries):
        for j, strike in enumerate(strikes):
            key = f"CAPFLOOR/RATE_NVOL/USD/{expiry}/3M/0/0/{strike:g}"
            if key not in quotes:
                raise ValueError(f"missing selected USD normal quote {key}")
            matrix[i][j] = quotes[key]
            keys.append(key)
    if len(keys) != case.selected_quote_count or len(keys) != 228:
        raise ValueError("selected USD normal quote grid differs from 228 keys")

    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    asof = ql.Date(case.asof.day, case.asof.month, case.asof.year)
    try:
        settings.evaluationDate = asof
        # Pinned ORE leaves the QuantLib IborCoupon default at par. Its
        # forecast ends on the coupon accrual boundary, which can differ
        # from the index's unadjusted three-month maturity.
        ql.IborCoupon.createAtParCoupons()
        calendar = ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
        day_counter = ql.Actual365Fixed()
        surface = ql.CapFloorTermVolSurface(0, calendar, ql.Following, tenors,
                                            strikes, matrix, day_counter)
        surface.enableExtrapolation()
        discount = ql.YieldTermStructureHandle(source_curves.usd1d)
        index = ql.USDLibor(ql.Period("3M"), ql.YieldTermStructureHandle(source_curves.usd3m))
        stripper = ql.OptionletStripper1(surface, index, accuracy=1e-10,
                                         maxIter=500, discount=discount,
                                         type=ql.Normal, dontThrow=False)
        adapter = ql.StrippedOptionletAdapter(stripper)
        adapter.enableExtrapolation()
        handle = ql.OptionletVolatilityStructureHandle(adapter)
        rows = []
        for i, tenor in enumerate(tenors):
            for j, strike in enumerate(strikes):
                helper = _native_helper(index, tenor, strike, asof, calendar)
                kind = ql.CapFloor.Floor if helper.atmRate(source_curves.usd1d) > strike else ql.CapFloor.Cap
                helper = _native_helper(index, tenor, strike, asof, calendar, kind)
                flat = ql.ConstantOptionletVolatility(asof, calendar, ql.Following,
                                                       matrix[i][j], day_counter, ql.Normal)
                helper.setPricingEngine(ql.BachelierCapFloorEngine(
                    discount, ql.OptionletVolatilityStructureHandle(flat)))
                target = float(helper.NPV())
                helper.setPricingEngine(ql.BachelierCapFloorEngine(discount, handle))
                repriced = float(helper.NPV())
                if not all(map(isfinite, (target, repriced))):
                    raise ValueError(f"nonfinite cap/floor helper price {keys[i * len(strikes) + j]}")
                rows.append(RawCapFloorQuoteResidual(keys[i * len(strikes) + j],
                    case.expiries[i], strike, float(matrix[i][j]), target,
                    repriced, repriced - target))
        dates = tuple(str(d.ISO()) for d in stripper.optionletFixingDates())
        row_strikes = tuple(tuple(map(float, stripper.optionletStrikes(i)))
                            for i in range(len(dates)))
        vol_rows = tuple(tuple(map(float, stripper.optionletVolatilities(i)))
                         for i in range(len(dates)))
        optionlet_vols = [v for row in vol_rows for v in row]
        # One far OTM first optionlet is returned as zero by QL's close_enough
        # root shortcut although its tiny target PV is positive. An independent
        # root check gave 0.0175907471 for the ~7.47672e-30 unit PV. This is a
        # numerical identifiability limit, not an economically identified zero.
        optionlet_prices = stripper.optionletPrices()
        zeros = [(i, j) for i, row in enumerate(vol_rows) for j, v in enumerate(row)
                 if v == 0]
        zero_target = float(optionlet_prices[zeros[0][0]][zeros[0][1]]) if len(zeros) == 1 else None
        if not optionlet_vols or any(not isfinite(v) or v < 0 for v in optionlet_vols):
            raise ValueError("stripped optionlet volatility is negative or nonfinite")
        maximum = max(abs(row.residual_unit_pv) for row in rows)
        if maximum > 1e-8:
            raise ValueError(f"USD normal term quotes fail independent helper repricing: {maximum:g}")
        return RawUsdNormalOptionlets(dates, row_strikes, vol_rows, tuple(rows),
                                      hashes, min(optionlet_vols),
                                      len(zeros), zero_target, maximum)
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
