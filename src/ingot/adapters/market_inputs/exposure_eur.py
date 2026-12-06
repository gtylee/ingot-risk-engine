"""Pinned Exposure EUR1D/EUR3M prerequisites for collateralized USD discounting.

The cross-currency USD-IN-EUR curve is deliberately outside this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_usd import _date, _period, _PINNED_SHA256
from ingot.market_builders.curve_nodes import DiscountCurveNodes


class ExposureEurSourceError(ValueError):
    pass


@dataclass(frozen=True)
class ExposureEurSources:
    curveconfig: Path
    conventions: Path
    market: Path
    asof: date = date(2016, 2, 5)


@dataclass(frozen=True)
class ExposureEurPillar:
    curve: str
    segment: str
    key: str
    quote: float
    maturity: date
    residual: float


@dataclass(frozen=True)
class ExposureEurClosure:
    asof: date
    eur1d: ql.YieldTermStructure
    eur3m: ql.YieldTermStructure
    pillars: tuple[ExposureEurPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    quote_key_sha256: str


_OIS = ('1W','2W','1M','2M','3M','4M','5M','6M','7M','8M','9M','10M','11M',
        '1Y','1Y3M','1Y6M','1Y9M','2Y','3Y','4Y','5Y','6Y','7Y','8Y','9Y',
        '10Y','12Y','15Y','20Y','25Y','30Y')
# Exact ordered XML segment membership is part of the source contract.
_EXPECTED = {
    'EUR1D': (
        ('Deposit','EUR-EONIA-CONVENTIONS',('MM/RATE/EUR/0D/1D',)),
        ('OIS','EUR-OIS-CONVENTIONS',tuple('IR_SWAP/RATE/EUR/2D/1D/'+t for t in _OIS)),
    ),
    'EUR3M': (
        ('Deposit','EUR-EURIBOR-CONVENTIONS',tuple('MM/RATE/EUR/2D/'+t for t in ('1W','1M','2M','3M'))),
        ('FRA','EUR-3M-FRA-CONVENTIONS',tuple('FRA/RATE/EUR/'+t+'/3M' for t in ('1M','2M','3M','4M','5M','6M','9M','1Y'))),
        ('Swap','EUR-3M-SWAP-CONVENTIONS',tuple('IR_SWAP/RATE/EUR/2D/3M/'+t for t in ('2Y','3Y','4Y','5Y','6Y','7Y','8Y','9Y','10Y','12Y','15Y','20Y','25Y','40Y','50Y'))),
    ),
}
_CONVENTIONS = {
    'EUR-EONIA-CONVENTIONS': {'IndexBased':'true','Index':'EUR-EONIA'},
    'EUR-EURIBOR-CONVENTIONS': {'IndexBased':'true','Index':'EUR-EURIBOR'},
    'EUR-3M-FRA-CONVENTIONS': {'Index':'EUR-EURIBOR-3M'},
    'EUR-3M-SWAP-CONVENTIONS': {'FixedCalendar':'TARGET','FixedFrequency':'Annual','FixedConvention':'MF','FixedDayCounter':'30/360','Index':'EUR-EURIBOR-3M'},
    'EUR-OIS-CONVENTIONS': {'SpotLag':'2','Index':'EUR-EONIA','FixedDayCounter':'A360','PaymentLag':'1','EOM':'false','FixedFrequency':'Annual','FixedConvention':'Following','FixedPaymentConvention':'Following','Rule':'Backward','RateCutoff':'1'},
}


def _validate(s: ExposureEurSources) -> dict[str,float]:
    if s.asof != date(2016,2,5):
        raise ExposureEurSourceError('only pinned 2016-02-05 Exposure snapshot is supported')
    for name, digest in _PINNED_SHA256.items():
        try:
            if sha256(getattr(s,name).read_bytes()).hexdigest() != digest:
                raise ExposureEurSourceError(f'{name} differs from pinned Exposure source')
        except OSError as exc:
            raise ExposureEurSourceError(f'{name} unavailable') from exc
    config = ET.fromstring(s.curveconfig.read_bytes())
    for curve_id, expected in _EXPECTED.items():
        matches = [x for x in config.iter('YieldCurve') if x.findtext('CurveId') == curve_id]
        if len(matches) != 1:
            raise ExposureEurSourceError(f'{curve_id} missing or duplicated')
        node = matches[0]
        if node.findtext('Currency') != 'EUR' or node.findtext('DiscountCurve') != 'EUR1D':
            raise ExposureEurSourceError(f'{curve_id} currency/discount dependency changed')
        actual = tuple((n.findtext('Type'),n.findtext('Conventions'),tuple(q.text for q in n.findall('./Quotes/Quote'))) for n in node.findall('./Segments/Simple'))
        if actual != expected:
            raise ExposureEurSourceError(f'{curve_id} segment specification changed')
        if curve_id == 'EUR1D' and (node.findtext('InterpolationVariable'),node.findtext('InterpolationMethod'),node.findtext('YieldCurveDayCounter'),node.findtext('Tolerance')) != ('Discount','LogLinear','A365','0.000000000001'):
            raise ExposureEurSourceError('EUR1D interpolation changed')
        if curve_id == 'EUR3M' and any(node.findtext(x) is not None for x in ('InterpolationVariable','InterpolationMethod','YieldCurveDayCounter')):
            raise ExposureEurSourceError('EUR3M interpolation override requires review')
    conventions = ET.fromstring(s.conventions.read_bytes())
    for key, expected in _CONVENTIONS.items():
        matches = [x for x in conventions.iter() if x.findtext('Id') == key]
        if len(matches) != 1 or {c.tag:c.text for c in matches[0] if c.tag != 'Id'} != expected:
            raise ExposureEurSourceError(f'{key} convention changed')
    keys = {k for segments in _EXPECTED.values() for _,_,quote_keys in segments for k in quote_keys}
    quotes = {}
    for line in s.market.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in keys:
            if parts[0] != '20160205' or parts[1] in quotes:
                raise ExposureEurSourceError(f'duplicate or wrong-dated quote {parts[1]}')
            quotes[parts[1]] = float(parts[2])
    if quotes.keys() != keys or not all(abs(x)<1 and x==x for x in quotes.values()):
        raise ExposureEurSourceError('missing or invalid EUR quotes')
    return quotes


def _build(s: ExposureEurSources) -> ExposureEurClosure:
    quotes = _validate(s)
    ql.Settings.instance().evaluationDate = ql.Date(5,ql.February,2016)
    ql.IborCoupon.createAtParCoupons()
    target = ql.TARGET()
    nonce = uuid4().hex
    eonia_base = ql.Eonia()
    eonia = ql.OvernightIndex('INGOT-EONIA-'+nonce, eonia_base.fixingDays(), ql.EURCurrency(), target, eonia_base.dayCounter())
    euribor_base = ql.Euribor(ql.Period(3,ql.Months))
    euribor = ql.IborIndex('INGOT-Euribor-'+nonce,euribor_base.tenor(),euribor_base.fixingDays(),ql.EURCurrency(),target,euribor_base.businessDayConvention(),euribor_base.endOfMonth(),euribor_base.dayCounter())
    first = []
    for segment, _, keys in _EXPECTED['EUR1D']:
        for key in keys:
            if segment == 'Deposit':
                helper = ql.DepositRateHelper(quotes[key],ql.Period(1,ql.Days),0,target,eonia.businessDayConvention(),eonia.endOfMonth(),eonia.dayCounter())
            else:
                helper = ql.OISRateHelper(2,_period(key.rsplit('/',1)[1]),quotes[key],eonia,
                    paymentLag=1,paymentConvention=ql.Following,paymentFrequency=ql.Annual,
                    paymentCalendar=target,lockoutDays=0,rule=ql.DateGeneration.Backward,
                    convention=ql.Following,fixedDayCount=ql.Actual360())
            first.append((segment,key,helper))
    raw1d = ql.PiecewiseLogLinearDiscount(ql.Settings.instance().evaluationDate,[h for _,_,h in first],ql.Actual365Fixed())
    raw1d.discount(first[-1][2].latestDate())
    first_pillars = tuple(ExposureEurPillar('EUR1D',seg,key,quotes[key],_date(h.latestDate()),h.impliedQuote()-quotes[key]) for seg,key,h in first)
    eur1d = DiscountCurveNodes.from_quantlib(
        [ql.Settings.instance().evaluationDate]+[h.latestDate() for _,_,h in first],
        [1.0]+[raw1d.discount(h.latestDate()) for _,_,h in first],
    ).to_quantlib(ql.Actual365Fixed())
    second = []
    for segment, _, keys in _EXPECTED['EUR3M']:
        for key in keys:
            tenor = key.rsplit('/',1)[1]
            if segment == 'Deposit':
                idx = ql.Euribor(_period(tenor))
                helper = ql.DepositRateHelper(quotes[key],_period(tenor),idx.fixingDays(),idx.fixingCalendar(),idx.businessDayConvention(),idx.endOfMonth(),idx.dayCounter())
            elif segment == 'FRA':
                forward = key.split('/')[-2]
                months = int(forward[:-1])*(12 if forward.endswith('Y') else 1)
                helper = ql.FraRateHelper(quotes[key],months,euribor)
            else:
                helper = ql.SwapRateHelper(quotes[key],_period(tenor),target,ql.Annual,ql.ModifiedFollowing,
                    ql.Thirty360(ql.Thirty360.BondBasis),euribor,ql.QuoteHandle(),ql.Period(0,ql.Days),ql.YieldTermStructureHandle(eur1d))
            second.append((segment,key,helper))
    raw3m = ql.PiecewiseLogLinearDiscount(ql.Settings.instance().evaluationDate,[h for _,_,h in second],ql.Actual365Fixed())
    raw3m.discount(second[-1][2].latestDate())
    second_pillars = tuple(ExposureEurPillar('EUR3M',seg,key,quotes[key],_date(h.latestDate()),h.impliedQuote()-quotes[key]) for seg,key,h in second)
    eur3m = DiscountCurveNodes.from_quantlib(
        [ql.Settings.instance().evaluationDate]+[h.latestDate() for _,_,h in second],
        [1.0]+[raw3m.discount(h.latestDate()) for _,_,h in second],
    ).to_quantlib(ql.Actual365Fixed())
    pillars = first_pillars+second_pillars
    return ExposureEurClosure(s.asof,eur1d,eur3m,pillars,
        tuple((name,sha256(getattr(s,name).read_bytes()).hexdigest()) for name in ('curveconfig','conventions','market')),
        sha256('\n'.join(p.key for p in pillars).encode()).hexdigest())


def build_exposure_eur_closure(s: ExposureEurSources) -> ExposureEurClosure:
    """Bootstrap in a fresh interpreter and return fixed-node QuantLib curves."""
    request = json.dumps(dict(curveconfig=str(s.curveconfig.resolve()),conventions=str(s.conventions.resolve()),
                              market=str(s.market.resolve()),asof=s.asof.isoformat()))
    run = subprocess.run([sys.executable,'-m','ingot.adapters.market_inputs.exposure_eur','--worker'],
                         input=request,text=True,capture_output=True,timeout=30,check=False)
    if run.returncode:
        raise ExposureEurSourceError(run.stderr.strip() or 'EUR curve worker failed')
    data = json.loads(run.stdout)
    def curve(name: str) -> ql.YieldTermStructure:
        nodes = data[name]
        return DiscountCurveNodes(
            tuple(date.fromisoformat(x[0]) for x in nodes),
            tuple(x[1] for x in nodes),
        ).to_quantlib(ql.Actual365Fixed())
    return ExposureEurClosure(date.fromisoformat(data['asof']),curve('eur1d'),curve('eur3m'),
        tuple(ExposureEurPillar(x['curve'],x['segment'],x['key'],x['quote'],date.fromisoformat(x['maturity']),x['residual']) for x in data['pillars']),
        tuple(tuple(x) for x in data['source_sha256']),data['quote_key_sha256'])


def _worker() -> None:
    data = json.load(sys.stdin)
    s = ExposureEurSources(Path(data['curveconfig']),Path(data['conventions']),Path(data['market']),date.fromisoformat(data['asof']))
    result = _build(s)
    def nodes(curve: ql.YieldTermStructure) -> list[tuple[str,float]]:
        return [(_date(d).isoformat(),float(v)) for d,v in zip(curve.dates(),curve.discounts())]
    print(json.dumps(dict(asof=result.asof.isoformat(),eur1d=nodes(result.eur1d),eur3m=nodes(result.eur3m),
        pillars=[dict(curve=p.curve,segment=p.segment,key=p.key,quote=p.quote,maturity=p.maturity.isoformat(),residual=p.residual) for p in result.pillars],
        source_sha256=result.source_sha256,quote_key_sha256=result.quote_key_sha256)))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    try:
        _worker()
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1) from None
