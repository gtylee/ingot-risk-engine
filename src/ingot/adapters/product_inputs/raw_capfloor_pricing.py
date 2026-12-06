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

from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources, build_exposure_usd_in_eur_closure)
from ingot.adapters.product_inputs.raw_capfloor import RawUsdCapFloorCase, RawUsdCapFloorTrade, read_raw_usd_capfloor_case
from .raw_capfloor_cubic import RawUsdCubicOptionlets, build_raw_usd_cubic_optionlets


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


def price_original_exposure_capfloors(ore_xml: Path) -> RawCapFloorPricingDiagnostic:
    """Value original raw contracts without reference outputs or global QL fixings."""
    case = read_raw_usd_capfloor_case(ore_xml)
    config, conventions, market = case.source_paths[2],case.source_paths[2].parent/'conventions.xml',case.source_paths[4]
    usd = build_exposure_usd_closure(ExposureUsdSources(config,conventions,market))
    discount = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(config,conventions,market))
    if (usd.asof != case.asof or discount.asof != case.asof or
            usd.source_sha256 != discount.source_sha256 or
            usd.source_sha256 != tuple((key,digest) for key,digest in
                (('curveconfig',case.source_sha256[2]),
                 ('conventions',sha256(conventions.read_bytes()).hexdigest()),
                 ('market',case.source_sha256[4])))):
        raise ValueError('cap/floor curve sources or dates differ')
    if (type(usd.usd3m) is not type(discount.usd3m) or
            tuple(usd.usd3m.nodes()) != tuple(discount.usd3m.nodes())):
        raise ValueError('USD3M projection differs across source closures')
    cubic = build_raw_usd_cubic_optionlets(case,usd,conventions)
    fixings,fixing_hash = _source_fixings(case)
    if not isfinite(discount.spot_eur_usd) or discount.spot_eur_usd <= 0:
        raise ValueError('invalid source EURUSD spot conversion')
    prices = []
    settings = ql.Settings.instance()
    prior_date = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date.from_date(case.asof)
        for trade in case.trades:
            rows = _rows(trade,case,cubic,discount.usd3m,discount.usd_in_eur,fixings)
            usd_pv = sum(row.signed_usd_pv for row in rows)
            prices.append(RawCapFloorTradePrice(trade.trade_id,trade.option_type,
                trade.position,usd_pv,usd_pv/discount.spot_eur_usd,rows))
    finally:
        settings.evaluationDate = prior_date
    maximum = max(abs(row.unit_option_value-row.independent_unit_option_value)
                  for price in prices for row in price.rows)
    sources = tuple((str(path),digest) for path,digest in zip(case.source_paths,case.source_sha256))
    return RawCapFloorPricingDiagnostic(case.asof,discount.spot_eur_usd,
        tuple(prices),sources+((str(conventions),sha256(conventions.read_bytes()).hexdigest()),
                              (str(case.source_paths[2].parent/'fixings_20160205.txt'),fixing_hash)),
        maximum)
