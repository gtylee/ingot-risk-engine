"""Deterministic original Exposure cap/floor pricing from raw source objects.

This prices the three selected trades only. The cubic optionlet diagnostic,
USD3M projection, USD-IN-EUR trade discount and EURUSD spot conversion have
distinct source roles. No saved ORE output is read by this runtime module.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import erf, exp, isfinite, pi, sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.product_inputs.raw_capfloor import (
    RawUsdCapFloorCase, RawUsdCapFloorTrade, assert_raw_capfloor_sources_unchanged,
    read_raw_usd_capfloor_case,
)
from .raw_capfloor_cubic import RawUsdCubicOptionlets


_FIXINGS_SHA = '3278d52f4fc1d8befe98273c20bc5b89f2f5684b593cf96b95ea47f6cd11b9f7'


@dataclass(frozen=True, slots=True)
class RawCapFloorOptionletRow:
    trade_id: str
    period: int
    accrual_start: date
    accrual_end: date
    fixing_date: date
    payment_date: date
    fixing_source: str
    index_rate: float
    accrual_fraction: float
    strike: float
    normal_vol: float | None
    unit_option_value: float
    independent_unit_option_value: float
    usd_in_eur_df: float
    signed_usd_pv: float


@dataclass(frozen=True, slots=True)
class RawCapFloorTradePrice:
    trade_id: str
    kind: str
    position: int
    usd_npv: float
    eur_npv: float
    rows: tuple[RawCapFloorOptionletRow, ...]


@dataclass(frozen=True, slots=True)
class RawCapFloorPricingDiagnostic:
    asof: date
    spot_usd_per_eur: float
    trades: tuple[RawCapFloorTradePrice, ...]
    source_sha256: tuple[tuple[str, str], ...]
    max_independent_unit_value_error: float
    scope: str = 'original_contracts_source_market_deterministic_pricing_only'


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _normal_option(forward: float, strike: float, stddev: float, is_call: bool) -> float:
    if stddev <= 0:
        return max(forward-strike,0.0) if is_call else max(strike-forward,0.0)
    z = (forward-strike)/stddev
    phi = exp(-z*z/2)/sqrt(2*pi)
    cdf = .5*(1+erf(z/sqrt(2)))
    return ((forward-strike)*cdf+stddev*phi if is_call
            else (strike-forward)*(1-cdf)+stddev*phi)


def _source_fixings(case: RawUsdCapFloorCase) -> tuple[dict[date, float], str]:
    root = ET.parse(case.source_paths[0]).getroot()
    nodes = root.findall("./Setup/Parameter[@name='fixingDataFile']")
    if len(nodes) != 1 or (nodes[0].text or '').strip() != '../../Input/fixings_20160205.txt':
        raise ValueError('original fixingDataFile selector required')
    path = case.source_paths[2].parent/'fixings_20160205.txt'
    if path.is_symlink() or not path.is_file():
        raise ValueError('raw fixing source must be a regular shared Input file')
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != _FIXINGS_SHA:
        raise ValueError('raw fixing source differs from pinned Exposure input')
    result: dict[date, float] = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == 'USD-LIBOR-3M':
            day = date.fromisoformat(fields[0])
            if day in result:
                raise ValueError(f'duplicate USD-LIBOR-3M fixing {day}')
            value = float(fields[2])
            if not isfinite(value):
                raise ValueError(f'nonfinite USD-LIBOR-3M fixing {day}')
            result[day] = value
    return result, digest


def _rows(trade: RawUsdCapFloorTrade, case: RawUsdCapFloorCase,
          cubic: RawUsdCubicOptionlets, usd3m: ql.YieldTermStructure,
          pricing_discount: ql.YieldTermStructure,
          fixings: dict[date, float]) -> tuple[RawCapFloorOptionletRow, ...]:
    asof = ql.Date.from_date(case.asof)
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    schedule = ql.Schedule(ql.Date.from_date(trade.start),ql.Date.from_date(trade.end),
        ql.Period('3M'),calendar,ql.ModifiedFollowing,ql.ModifiedFollowing,
        ql.DateGeneration.Forward,False)
    index = ql.USDLibor(ql.Period('3M'),ql.YieldTermStructureHandle(usd3m))
    dc = ql.Actual360()
    # Explicit at-par coupons reproduce the pinned ORE default. QuantLib
    # selects the forecast dates from the coupon accrual boundary and fixing
    # lag; the plain index maturity can differ around holidays and rolls.
    leg = ql.IborLeg([trade.notional],schedule,index,dc,ql.ModifiedFollowing,
                     [2],[1.],[0.],withIndexedCoupons=False)
    result = []
    for i, cashflow in enumerate(leg):
        coupon = ql.as_floating_rate_coupon(cashflow)
        start, end = coupon.accrualStartDate(), coupon.accrualEndDate()
        payment = coupon.date()
        if payment <= asof:
            continue
        fixing = coupon.fixingDate()
        fixing_py = _pydate(fixing)
        if fixing <= asof:
            try:
                forward = fixings[fixing_py]
            except KeyError as exc:
                raise ValueError(f'missing source USD-LIBOR-3M fixing {fixing_py}') from exc
            fixing_source = 'raw_historical_fixing'
            t = 0.0
        else:
            forward = float(coupon.indexFixing())
            fixing_source = 'source_USD3M_projection'
            t = ql.Actual365Fixed().yearFraction(asof,fixing)
        accrual = float(coupon.accrualPeriod())
        df = float(pricing_discount.discount(payment))
        for kind, strike, leg_sign in (
                (('cap',trade.cap_strike,1) if trade.cap_strike is not None else ('',None,0)),
                (('floor',trade.floor_strike,-1 if trade.option_type == 'collar' else 1)
                 if trade.floor_strike is not None else ('',None,0))):
            if strike is None:
                continue
            is_call = kind == 'cap'
            local_vol = cubic.volatility(fixing_py,strike,extrapolate=True) if t > 0 else None
            stddev = local_vol*sqrt(t) if local_vol is not None else 0.0
            ql_value = float(ql.bachelierBlackFormula(
                ql.Option.Call if is_call else ql.Option.Put,strike,forward,stddev))
            independent = _normal_option(forward,strike,stddev,is_call)
            if abs(ql_value-independent) > 1e-12:
                raise ValueError(f'independent normal option value differs on {trade.trade_id}/{i+1}')
            signed = trade.position*leg_sign*trade.notional*accrual*df*ql_value
            result.append(RawCapFloorOptionletRow(trade.trade_id,i+1,_pydate(start),
                _pydate(end),fixing_py,_pydate(payment),fixing_source,float(forward),
                float(accrual),strike,local_vol,ql_value,independent,df,signed))
    if not result:
        raise ValueError(f'no remaining payable cap/floor optionlets on {trade.trade_id}')
    return tuple(result)


def _resolved_pricing_inputs(
    ore_xml: Path, case: RawUsdCapFloorCase,
    assembly: ExposureMarketAssembly,
) -> tuple[ExposureMarketAssembly, RawUsdCubicOptionlets,
           ql.YieldTermStructure, ql.YieldTermStructure, float, Path]:
    source = Path(ore_xml).resolve()
    market = assembly
    if not isinstance(market, ExposureMarketAssembly):
        raise TypeError("source-bound Exposure market assembly required")
    if market.entrypoint != source:
        raise ValueError("resolved Exposure market entrypoint differs from CapFloor source")
    market.assert_sources_unchanged()
    expected_paths = (
        market.entrypoint, market.source_files["portfolioFile"],
        market.source_files["curveConfigFile"], market.source_files["marketConfigFile"],
        market.source_files["marketDataFile"], market.source_files["pricingEnginesFile"],
    )
    expected_hashes = (
        market.source_sha256["oreXml"], market.source_sha256["portfolioFile"],
        market.source_sha256["curveConfigFile"], market.source_sha256["marketConfigFile"],
        market.source_sha256["marketDataFile"], market.source_sha256["pricingEnginesFile"],
    )
    assert_raw_capfloor_sources_unchanged(case)
    if (market.asof != case.asof or "CapFloor" not in market.product_types
            or case.source_paths != expected_paths or case.source_sha256 != expected_hashes):
        raise ValueError("CapFloor contract identity differs from the resolved Exposure market")
    if (market.cubic_optionlet_diagnostic is None
            or market.cubic_optionlet_diagnostic.asof != case.asof):
        raise ValueError("resolved Exposure market lacks the source CapFloor optionlet surface")
    pricing = market.roles.get("pricing")
    if pricing is None:
        raise ValueError("selected Exposure pricing role is unavailable")
    selector = pricing.selector
    discount_mapping = selector.objects.get("DiscountingCurves")
    index_mapping = selector.objects.get("IndexForwardingCurves")
    spot_mapping = selector.objects.get("FxSpots")
    if (selector.requested_configuration != case.pricing_market
            or selector.selected_configuration != case.pricing_market
            or discount_mapping is None or index_mapping is None or spot_mapping is None
            or discount_mapping.values.get("USD") != case.pricing_discount_curve_id
            or index_mapping.values.get(case.index) != case.projection_curve_id
            or spot_mapping.values.get("EURUSD") != "FX/EUR/USD"):
        raise ValueError("resolved pricing role differs from CapFloor source market selectors")
    discount = pricing.discount_curves.get("USD")
    projection = pricing.index_curves.get(case.index)
    spot = market.available_fx_spots.get("FX/EUR/USD")
    if (discount is None or projection is None or spot is None
            or market.available_curves.get(case.pricing_discount_curve_id) is not discount
            or market.available_curves.get(case.projection_curve_id) is not projection
            or not isfinite(spot) or spot <= 0):
        raise ValueError("resolved CapFloor pricing role is missing a selected source object")
    conventions = market.source_files["conventionsFile"]
    return (market, market.cubic_optionlet_diagnostic, projection, discount,
            float(spot), conventions)


def price_original_exposure_capfloors(
    ore_xml: Path, *, assembly: ExposureMarketAssembly,
    case: RawUsdCapFloorCase | None = None,
) -> RawCapFloorPricingDiagnostic:
    """Value raw contracts from a pre-resolved market, without global QL fixings."""
    source = Path(ore_xml).resolve()
    case = case or read_raw_usd_capfloor_case(source)
    (market, cubic, usd3m, pricing_discount, spot_usd_per_eur,
     conventions) = _resolved_pricing_inputs(source, case, assembly)
    fixings,fixing_hash = _source_fixings(case)
    prices = []
    settings = ql.Settings.instance()
    prior_date = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date.from_date(case.asof)
        for trade in case.trades:
            rows = _rows(trade,case,cubic,usd3m,pricing_discount,fixings)
            usd_pv = sum(row.signed_usd_pv for row in rows)
            prices.append(RawCapFloorTradePrice(trade.trade_id,trade.option_type,
                trade.position,usd_pv,usd_pv/spot_usd_per_eur,rows))
    finally:
        settings.evaluationDate = prior_date
    maximum = max(abs(row.unit_option_value-row.independent_unit_option_value)
                  for price in prices for row in price.rows)
    sources = tuple((str(path),digest) for path,digest in zip(case.source_paths,case.source_sha256))
    market.assert_sources_unchanged()
    return RawCapFloorPricingDiagnostic(case.asof,spot_usd_per_eur,
        tuple(prices),sources+((str(conventions),sha256(conventions.read_bytes()).hexdigest()),
                              (str(case.source_paths[2].parent/'fixings_20160205.txt'),fixing_hash)),
        maximum)
