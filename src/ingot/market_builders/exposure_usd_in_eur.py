"""Pinned Exposure USD cashflow discount curve under EUR collateral."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.market_builders.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.market_builders.exposure_usd import ExposureUsdSources, build_exposure_usd_closure, _date, _PINNED_SHA256


class ExposureUsdInEurSourceError(ValueError):
    pass


@dataclass(frozen=True)
class ExposureUsdInEurSources:
    curveconfig: Path
    conventions: Path
    market: Path
    asof: date = date(2016, 2, 5)


@dataclass(frozen=True)
class ExposureUsdInEurPillar:
    kind: str
    key: str
    quote: float  # source units: FX forward points or decimal basis spread
    maturity: date
    residual: float  # decimal FX points or decimal basis spread


@dataclass(frozen=True)
class ExposureUsdInEurClosure:
    asof: date
    usd_in_eur: ql.YieldTermStructure
    eur1d: ql.YieldTermStructure
    eur3m: ql.YieldTermStructure
    usd3m: ql.YieldTermStructure
    spot_eur_usd: float
    pillars: tuple[ExposureUsdInEurPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    quote_key_sha256: str


_FX = tuple('FXFWD/RATE/EUR/USD/' + t for t in ('3M', '6M', '9M', '12M'))
_BASIS = tuple('CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/' + t for t in
               ('2Y', '3Y', '4Y', '5Y', '7Y', '10Y', '15Y', '20Y', '30Y', '40Y', '50Y'))
_SPOT = 'FX/RATE/EUR/USD'
_CONVENTIONS = {
    'EUR-USD-FX-CONVENTIONS': {'SpotDays':'0','SourceCurrency':'EUR','TargetCurrency':'USD',
        'PointsFactor':'10000','AdvanceCalendar':'TARGET,US, UK','SpotRelative':'true'},
    'EUR-USD-XCCY-BASIS-CONVENTIONS': {'SettlementDays':'2','SettlementCalendar':'TARGET,US,UK',
        'RollConvention':'MF','FlatIndex':'USD-LIBOR-3M','SpreadIndex':'EUR-EURIBOR-3M',
        'IsResettable':'Y','FlatIndexIsResettable':'Y'},
}


def _validate(s: ExposureUsdInEurSources) -> dict[str, float]:
    if s.asof != date(2016, 2, 5):
        raise ExposureUsdInEurSourceError('only pinned 2016-02-05 Exposure snapshot is supported')
    for name, digest in _PINNED_SHA256.items():
        try:
            if sha256(getattr(s, name).read_bytes()).hexdigest() != digest:
                raise ExposureUsdInEurSourceError(f'{name} differs from pinned Exposure source')
        except OSError as exc:
            raise ExposureUsdInEurSourceError(f'{name} unavailable') from exc
    root = ET.fromstring(s.curveconfig.read_bytes())
    nodes = [n for n in root.iter('YieldCurve') if n.findtext('CurveId') == 'USD-IN-EUR']
    if len(nodes) != 1:
        raise ExposureUsdInEurSourceError('USD-IN-EUR missing or duplicated')
    n = nodes[0]
    if n.findtext('Currency') != 'USD' or (n.findtext('DiscountCurve') or '') != '':
        raise ExposureUsdInEurSourceError('curve currency or discount selector changed')
    segments = n.findall('./Segments/CrossCurrency')
    expected = (
        ('FX Forward', _FX, 'EUR-USD-FX-CONVENTIONS', 'EUR1D', _SPOT, None, None),
        ('Cross Currency Basis Swap', _BASIS, 'EUR-USD-XCCY-BASIS-CONVENTIONS', 'EUR1D', _SPOT, 'USD3M', 'EUR3M'),
    )
    actual = tuple((x.findtext('Type'), tuple(y.text for y in x.findall('./Quotes/Quote')),
        x.findtext('Conventions'),x.findtext('DiscountCurve'),x.findtext('SpotRate'),
        x.findtext('ProjectionCurveDomestic'),x.findtext('ProjectionCurveForeign')) for x in segments)
    if actual != expected:
        raise ExposureUsdInEurSourceError('USD-IN-EUR segments or curve identities changed')
    if (n.findtext('InterpolationVariable'), n.findtext('InterpolationMethod'),
        n.findtext('YieldCurveDayCounter'), n.findtext('Tolerance')) != ('Discount','LogLinear','A365','0.000000000001'):
        raise ExposureUsdInEurSourceError('interpolation specification changed')
    conventions = ET.fromstring(s.conventions.read_bytes())
    for key, fields in _CONVENTIONS.items():
        matches = [x for x in conventions.iter() if x.findtext('Id') == key]
        if len(matches) != 1 or {x.tag:x.text for x in matches[0] if x.tag != 'Id'} != fields:
            raise ExposureUsdInEurSourceError(f'{key} convention changed')
    keys = set(_FX + _BASIS + (_SPOT,))
    quotes = {}
    for line in s.market.read_text().splitlines():
        f = line.split()
        if len(f) == 3 and f[1] in keys:
            if f[0] != '20160205' or f[1] in quotes:
                raise ExposureUsdInEurSourceError(f'duplicate or wrong-dated quote {f[1]}')
            quotes[f[1]] = float(f[2])
    if quotes.keys() != keys or quotes[_SPOT] <= 0 or not all(abs(v)<1000 and v==v for v in quotes.values()):
        raise ExposureUsdInEurSourceError('missing or invalid FX/basis quote')
    return quotes


def _calendar() -> ql.Calendar:
    return ql.JointCalendar(ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement),
                            ql.UnitedKingdom())


def _build(s: ExposureUsdInEurSources) -> ExposureUsdInEurClosure:
    quotes = _validate(s)
    source_args = (s.curveconfig, s.conventions, s.market, s.asof)
    eur = build_exposure_eur_closure(ExposureEurSources(*source_args))
    usd = build_exposure_usd_closure(ExposureUsdSources(*source_args))
    if eur.source_sha256 != usd.source_sha256:
        raise ExposureUsdInEurSourceError('prerequisite source snapshots differ')
    ql.Settings.instance().evaluationDate = ql.Date(5, ql.February, 2016)
    ql.IborCoupon.createAtParCoupons()
    cal = _calendar()
    collateral = ql.YieldTermStructureHandle(eur.eur1d)
    spot = ql.QuoteHandle(ql.SimpleQuote(quotes[_SPOT]))
    helpers = []
    for key in _FX:
        h = ql.FxSwapRateHelper(ql.QuoteHandle(ql.SimpleQuote(quotes[key]/10000)), spot,
            ql.Period(key.rsplit('/',1)[1]), 0, cal, ql.Following, False, True, collateral)
        helpers.append(('FX Forward', key, h))
    eur_index = ql.Euribor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(eur.eur3m))
    usd_index = ql.USDLibor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(usd.usd3m))
    for key in _BASIS:
        h = ql.MtMCrossCurrencyBasisSwapRateHelper(ql.QuoteHandle(ql.SimpleQuote(quotes[key])),
            ql.Period(key.rsplit('/',1)[1]), 2, cal, ql.ModifiedFollowing, False,
            eur_index, usd_index, collateral, True, True, False)
        helpers.append(('MtM basis', key, h))
    raw = ql.PiecewiseLogLinearDiscount(ql.Settings.instance().evaluationDate,
                                        [h for _,_,h in helpers], ql.Actual365Fixed())
    raw.discount(helpers[-1][2].latestDate())
    pillars = tuple(ExposureUsdInEurPillar(kind,key,quotes[key],_date(h.latestDate()),
        h.impliedQuote()-(quotes[key]/10000 if kind=='FX Forward' else quotes[key])) for kind,key,h in helpers)
    curve = ql.DiscountCurve([ql.Settings.instance().evaluationDate]+[h.latestDate() for _,_,h in helpers],
                             [1.0]+[raw.discount(h.latestDate()) for _,_,h in helpers],ql.Actual365Fixed())
    curve.enableExtrapolation()
    return ExposureUsdInEurClosure(s.asof,curve,eur.eur1d,eur.eur3m,usd.usd3m,quotes[_SPOT],pillars,
        eur.source_sha256,sha256('\n'.join(p.key for p in pillars).encode()).hexdigest())


def build_exposure_usd_in_eur_closure(s: ExposureUsdInEurSources) -> ExposureUsdInEurClosure:
    """Return independently frozen curves from a fresh QuantLib worker process."""
    request=json.dumps(dict(curveconfig=str(s.curveconfig.resolve()),conventions=str(s.conventions.resolve()),
                            market=str(s.market.resolve()),asof=s.asof.isoformat()))
    run=subprocess.run([sys.executable,'-m','ingot.market_builders.exposure_usd_in_eur','--worker'],
                       input=request,text=True,capture_output=True,timeout=60,check=False)
    if run.returncode:
        raise ExposureUsdInEurSourceError(run.stderr.strip() or 'USD-IN-EUR worker failed')
    data=json.loads(run.stdout)
    def curve(name: str) -> ql.YieldTermStructure:
        nodes=data[name]
        result=ql.DiscountCurve([ql.Date.from_date(date.fromisoformat(x[0])) for x in nodes],
                                [x[1] for x in nodes],ql.Actual365Fixed())
        result.enableExtrapolation()
        return result
    return ExposureUsdInEurClosure(date.fromisoformat(data['asof']),curve('usd_in_eur'),curve('eur1d'),
        curve('eur3m'),curve('usd3m'),data['spot_eur_usd'],
        tuple(ExposureUsdInEurPillar(x['kind'],x['key'],x['quote'],date.fromisoformat(x['maturity']),x['residual']) for x in data['pillars']),
        tuple(tuple(x) for x in data['source_sha256']),data['quote_key_sha256'])


def _worker() -> None:
    x=json.load(sys.stdin)
    result=_build(ExposureUsdInEurSources(Path(x['curveconfig']),Path(x['conventions']),Path(x['market']),date.fromisoformat(x['asof'])))
    def nodes(c: ql.YieldTermStructure) -> list[tuple[str,float]]:
        return [(_date(d).isoformat(),float(v)) for d,v in zip(c.dates(),c.discounts())]
    print(json.dumps(dict(asof=result.asof.isoformat(),usd_in_eur=nodes(result.usd_in_eur),
        eur1d=nodes(result.eur1d),eur3m=nodes(result.eur3m),usd3m=nodes(result.usd3m),
        spot_eur_usd=result.spot_eur_usd,
        pillars=[dict(kind=p.kind,key=p.key,quote=p.quote,maturity=p.maturity.isoformat(),residual=p.residual) for p in result.pillars],
        source_sha256=result.source_sha256,quote_key_sha256=result.quote_key_sha256)))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    try:
        _worker()
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1) from None
