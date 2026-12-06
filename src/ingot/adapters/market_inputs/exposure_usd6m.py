"""Pinned Exposure USD6M projection closure and tenor-basis helper diagnostic.

The USD6M projection curve uses USD1D discounting and the independent USD3M
projection. The receive leg compounds two 3M fixings per 6M payment and adds
the quoted spread *outside* the compound product, as configured by QuantExt.
This builder never consumes saved ORE curves or valuation output.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_usd import (ExposureUsdSources,
    build_exposure_usd_closure, _PINNED_SHA256, _period, _date)
from ingot.market_builders.basis_cashflows import (
    CompoundedBasisCoupon, DiscountedCashflow, fair_compounded_basis_spread,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import bootstrap_helper_curve
from ingot.market_builders.root_finding import solve_bisection


class ExposureUsd6mSourceError(ValueError):
    pass


@dataclass(frozen=True)
class ExposureUsd6mPillar:
    kind: str
    key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


@dataclass(frozen=True)
class ExposureUsd6mClosure:
    asof: date
    usd6m: ql.YieldTermStructure
    usd1d: ql.YieldTermStructure
    usd3m: ql.YieldTermStructure
    pillars: tuple[ExposureUsd6mPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    quote_key_sha256: str
    scope: str = 'pinned_raw_USD6M_projection_helper_diagnostic'


_DEPOSITS = tuple('MM/RATE/USD/2D/' + x for x in ('1W','1M','2M','3M','6M'))
_FRAS = ('FRA/RATE/USD/6M/6M','FRA/RATE/USD/1Y/6M')
_BASIS = tuple('BASIS_SWAP/BASIS_SPREAD/3M/6M/USD/' + x for x in
               ('2Y','3Y','4Y','5Y','6Y','7Y','8Y','9Y','10Y','12Y','15Y','20Y','25Y','30Y'))


def _validate(sources: ExposureUsdSources) -> dict[str, float]:
    if sources.asof != date(2016,2,5):
        raise ExposureUsd6mSourceError('only pinned 2016-02-05 Exposure date is supported')
    for role, digest in _PINNED_SHA256.items():
        if sha256(getattr(sources,role).read_bytes()).hexdigest() != digest:
            raise ExposureUsd6mSourceError(f'{role} differs from pinned Exposure input')
    root = ET.fromstring(sources.curveconfig.read_bytes())
    nodes = [x for x in root.iter('YieldCurve') if x.findtext('CurveId') == 'USD6M']
    if len(nodes) != 1:
        raise ExposureUsd6mSourceError('one USD6M curve definition required')
    node = nodes[0]
    if ((node.findtext('Currency'),node.findtext('DiscountCurve')) != ('USD','USD1D')
            or any(node.find(k) is not None for k in
                   ('InterpolationVariable','InterpolationMethod','YieldCurveDayCounter'))):
        raise ExposureUsd6mSourceError('USD6M curve or interpolation selector changed')
    expected = (('Simple','Deposit','USD-LIBOR-CONVENTIONS',_DEPOSITS,'USD6M',None),
                ('Simple','FRA','USD-6M-FRA-CONVENTIONS',_FRAS,'USD6M',None),
                ('TenorBasis','Tenor Basis Swap','USD-LIBOR-3M-6M-BASIS-CONVENTIONS',
                 _BASIS,'USD6M','USD3M'))
    actual = tuple((x.tag,x.findtext('Type'),x.findtext('Conventions'),
                    tuple(y.text for y in x.findall('./Quotes/Quote')),
                    x.findtext('ProjectionCurve') or x.findtext('ProjectionCurvePay'),
                    x.findtext('ProjectionCurveReceive'))
                   for x in node.findall('./Segments/*'))
    if actual != expected:
        raise ExposureUsd6mSourceError('USD6M quote segments or projection roles changed')
    conventions = ET.fromstring(sources.conventions.read_bytes())
    required = {
        'USD-LIBOR-CONVENTIONS': {'IndexBased':'true','Index':'USD-LIBOR'},
        'USD-6M-FRA-CONVENTIONS': {'Index':'USD-LIBOR-6M'},
        'USD-LIBOR-3M-6M-BASIS-CONVENTIONS': {
            'PayIndex':'USD-LIBOR-6M','ReceiveIndex':'USD-LIBOR-3M',
            'ReceiveFrequency':'6M','SpreadOnRec':'true','IncludeSpread':'false',
            'SubPeriodsCouponType':'Compounding'},
    }
    for key, fields in required.items():
        matches = [x for x in conventions.iter() if x.findtext('Id') == key]
        if len(matches) != 1 or {x.tag:x.text for x in matches[0] if x.tag != 'Id'} != fields:
            raise ExposureUsd6mSourceError(f'{key} convention changed')
    keys = set(_DEPOSITS+_FRAS+_BASIS)
    quotes = {}
    for line in sources.market.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in keys:
            if fields[0] != '20160205' or fields[1] in quotes:
                raise ExposureUsd6mSourceError(f'duplicate or wrong-dated {fields[1]}')
            quotes[fields[1]] = float(fields[2])
    if quotes.keys() != keys or not all(isfinite(v) and abs(v)<1 for v in quotes.values()):
        raise ExposureUsd6mSourceError('USD6M market quote set is incomplete or invalid')
    return quotes


def _curve(days: list[ql.Date], dfs: list[float]) -> ql.YieldTermStructure:
    return DiscountCurveNodes.from_quantlib(days, dfs).to_quantlib(ql.Actual365Fixed())


def _basis_fair(tenor: ql.Period, projection6: ql.YieldTermStructure,
                projection3: ql.YieldTermStructure,
                discount: ql.YieldTermStructure, asof: ql.Date) -> tuple[ql.Date,float]:
    pay_index = ql.USDLibor(ql.Period('6M'),ql.YieldTermStructureHandle(projection6))
    rec_index = ql.USDLibor(ql.Period('3M'),ql.YieldTermStructureHandle(projection3))
    joint = ql.JointCalendar(ql.UnitedStates(ql.UnitedStates.Settlement),
                             ql.UnitedKingdom(ql.UnitedKingdom.Exchange))
    effective = joint.advance(joint.adjust(asof),pay_index.fixingDays(),ql.Days)
    termination = effective + tenor
    pay_schedule = ql.Schedule(effective,termination,ql.Period('6M'),joint,
        ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False)
    rec_schedule = ql.Schedule(effective,termination,ql.Period('6M'),joint,
        ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False)
    pay_leg = ql.IborLeg([1.0],pay_schedule,pay_index,ql.Actual360(),
                         ql.ModifiedFollowing,[2],[1.],[0.],withIndexedCoupons=False)
    pay_cashflows = tuple(DiscountedCashflow(
        float(ql.as_floating_rate_coupon(cf).amount()), float(discount.discount(cf.date())))
        for cf in pay_leg)
    receive_coupons = []
    for i in range(len(rec_schedule)-1):
        start,end = rec_schedule[i],rec_schedule[i+1]
        sub = ql.Schedule(start,end,rec_index.tenor(),rec_index.fixingCalendar(),
            rec_index.businessDayConvention(),rec_index.businessDayConvention(),
            ql.DateGeneration.Backward,False)
        rates, accruals = [], []
        for j in range(len(sub)-1):
            fixing = rec_index.fixingDate(sub[j])
            rates.append(float(rec_index.fixing(fixing)))
            accruals.append(float(rec_index.dayCounter().yearFraction(sub[j],sub[j+1])))
        receive_coupons.append(CompoundedBasisCoupon(
            tuple(rates), tuple(accruals), float(discount.discount(end)),
            float(rec_index.dayCounter().yearFraction(start,end))))
    try:
        spread = fair_compounded_basis_spread(pay_cashflows, receive_coupons)
    except ValueError as exc:
        raise ExposureUsd6mSourceError(str(exc)) from exc
    return pay_schedule[-1], spread


def build_exposure_usd6m_closure(sources: ExposureUsdSources) -> ExposureUsd6mClosure:
    """Bootstrap USD6M from raw 5 deposits, 2 FRAs and 14 tenor-basis quotes."""
    quotes = _validate(sources)
    base = build_exposure_usd_closure(sources)
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    asof = ql.Date.from_date(sources.asof)
    try:
        settings.evaluationDate = asof
        ql.IborCoupon.createAtParCoupons()
        libor6 = ql.USDLibor(ql.Period('6M'))
        deposit_helpers = []
        for key in _DEPOSITS:
            tenor = _period(key.rsplit('/',1)[1])
            dep = ql.USDLibor(tenor)
            deposit_helpers.append(ql.DepositRateHelper(quotes[key],tenor,
                dep.fixingDays(),dep.fixingCalendar(),dep.businessDayConvention(),
                dep.endOfMonth(),dep.dayCounter()))
        fra_helpers = []
        for key in _FRAS:
            start = _period(key.split('/')[-2])
            fra_helpers.append(ql.FraRateHelper(quotes[key],start.length() *
                (12 if start.units() == ql.Years else 1),libor6))
        helpers = deposit_helpers+fra_helpers
        short_rows = tuple((key, quotes[key], helper, 1.0) for key,helper in
                           zip(_DEPOSITS+_FRAS, helpers))
        short, short_repriced = bootstrap_helper_curve(
            'USD6M-SHORT', short_rows, asof=asof,
            day_counter=ql.Actual365Fixed(), extrapolate=True, residual_limit=1e-8)
        dates = list(short.dates())
        dfs = [float(short.discount(day)) for day in dates]
        short_labels = tuple((kind,key) for kind,keys in
                             (('Deposit',_DEPOSITS),('FRA',_FRAS)) for key in keys)
        pillars = [ExposureUsd6mPillar(kind,item.quote_key,item.quote,item.maturity,
                   item.implied_quote,item.implied_quote-item.quote)
                   for (kind,_),item in zip(short_labels,short_repriced)]
        for key in _BASIS:
            tenor = _period(key.rsplit('/',1)[1])
            # Each new log-DF node is placed at the adjusted swap maturity.
            # This reproduces the configured quote cashflows, but the pinned
            # QuantExt helper may choose a later latest-relevant-date pillar;
            # native off-pillar curve equality is not asserted here.
            maturity = _basis_fair(tenor,_curve(dates,dfs),base.usd3m,base.usd1d,asof)[0]
            if maturity <= dates[-1]:
                raise ExposureUsd6mSourceError('basis pillar dates do not increase')
            lower,upper = -2.0,0.1
            def fair(log_df: float) -> float:
                return _basis_fair(tenor,_curve(dates+[maturity],dfs+[exp(log_df)]),
                                   base.usd3m,base.usd1d,asof)[1]
            try:
                solved, _ = solve_bisection(
                    lambda log_df: fair(log_df)-quotes[key], lower, upper, iterations=72)
            except ValueError as exc:
                raise ExposureUsd6mSourceError(
                    f'basis quote {key} has no bracketed DF root') from exc
            implied = fair(solved)
            dates.append(maturity);dfs.append(exp(solved))
            pillars.append(ExposureUsd6mPillar('Tenor Basis Swap',key,quotes[key],
                _date(maturity),implied,implied-quotes[key]))
        curve = _curve(dates,dfs)
        maximum = max(abs(x.residual) for x in pillars)
        if maximum > 1e-9:
            raise ExposureUsd6mSourceError(f'USD6M source quotes do not reprice: {maximum:g}')
        hashes = tuple((role,sha256(getattr(sources,role).read_bytes()).hexdigest())
                       for role in ('curveconfig','conventions','market'))
        key_hash = sha256('\n'.join(x.key for x in pillars).encode()).hexdigest()
        return ExposureUsd6mClosure(sources.asof,curve,base.usd1d,base.usd3m,
                                    tuple(pillars),hashes,key_hash)
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
