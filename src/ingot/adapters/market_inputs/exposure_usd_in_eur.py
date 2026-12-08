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

from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources, ExposureUsdClosure, build_exposure_usd_closure, _date,
    _PINNED_SHA256, _serialize_usd_closure, _deserialize_usd_closure,
)
from ingot.market_builders.basis_cashflows import (
    ResettableBasisCoupon, fair_resettable_basis_spread,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import bootstrap_helper_curve
from ingot.market_builders.root_finding import solve_bisection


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


def _native_style_spread(eur_discount: ql.YieldTermStructure,
                         usd_discount: ql.YieldTermStructure,
                         eur_coupons: tuple, usd_coupons: tuple,
                         reset_reference: ql.Date, calendar: ql.Calendar,
                         spot_eur_usd: float) -> float:
    """Cashflow PV with QuantExt FxIndex two-day value-date normalization.

    The USD leg resets from EUR notional 1 at each accrual start; principal
    exchanges occur at every start/end. The EUR leg has constant notional 1.
    """
    if len(eur_coupons) != len(usd_coupons) or not eur_coupons:
        raise ExposureUsdInEurSourceError('basis legs have incompatible coupons')
    E, D = eur_discount.discount, usd_discount.discount
    initial, final = eur_coupons[0].accrualStartDate(), eur_coupons[-1].accrualEndDate()
    resolved = []
    for ec, uc in zip(eur_coupons,usd_coupons):
        start, end = ec.accrualStartDate(), ec.accrualEndDate()
        if (start, end) != (uc.accrualStartDate(), uc.accrualEndDate()):
            raise ExposureUsdInEurSourceError('basis coupon dates differ')
        fixing = calendar.advance(start,-2,ql.Days)
        if calendar.advance(fixing,2,ql.Days) != start:
            raise ExposureUsdInEurSourceError('FX reset value date differs from accrual start')
        resolved.append(ResettableBasisCoupon(
            float(ec.amount()), float(E(ec.date())), float(ec.accrualPeriod()),
            float(uc.amount()), float(D(uc.date())), float(D(start)), float(D(end)),
            float(E(start)), float(E(reset_reference)), float(D(reset_reference))))
    try:
        return fair_resettable_basis_spread(
            spot_eur_usd, float(E(initial)), float(E(final)), resolved)
    except ValueError as exc:
        raise ExposureUsdInEurSourceError(str(exc)) from exc


def _build(s: ExposureUsdInEurSources) -> tuple[ExposureUsdInEurClosure, ExposureUsdClosure]:
    quotes = _validate(s)
    source_args = (s.curveconfig, s.conventions, s.market, s.asof)
    eur = build_exposure_eur_closure(ExposureEurSources(*source_args))
    usd = build_exposure_usd_closure(ExposureUsdSources(*source_args))
    if eur.source_sha256 != usd.source_sha256:
        raise ExposureUsdInEurSourceError('prerequisite source snapshots differ')
    asof = ql.Date.from_date(s.asof)
    ql.Settings.instance().evaluationDate = asof
    ql.IborCoupon.createAtParCoupons()
    cal = _calendar()
    collateral = ql.YieldTermStructureHandle(eur.eur1d)
    spot = ql.QuoteHandle(ql.SimpleQuote(quotes[_SPOT]))
    fx_helpers = []
    for key in _FX:
        h = ql.FxSwapRateHelper(ql.QuoteHandle(ql.SimpleQuote(quotes[key]/10000)), spot,
            ql.Period(key.rsplit('/',1)[1]), 0, cal, ql.Following, False, True, collateral)
        fx_helpers.append((key, h))
    raw_fx, fx_repriced = bootstrap_helper_curve(
        'USD-IN-EUR-FX', tuple((key, quotes[key]/10000, helper, 1.0)
                               for key,helper in fx_helpers),
        asof=asof, day_counter=ql.Actual365Fixed(), extrapolate=True,
        residual_limit=1e-8)
    pillars = [ExposureUsdInEurPillar('FX Forward',key,quotes[key],item.maturity,
        item.implied_quote-quotes[key]/10000)
        for (key,_),item in zip(fx_helpers,fx_repriced)]
    dates = list(raw_fx.dates())
    dfs = [float(raw_fx.discount(day)) for day in dates]
    eur_index = ql.Euribor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(eur.eur3m))
    usd_index = ql.USDLibor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(usd.usd3m))
    reset_reference = cal.advance(asof, 2, ql.Days)
    for key in _BASIS:
        tenor = ql.Period(key.rsplit('/',1)[1])
        schedule = ql.Schedule(reset_reference, reset_reference+tenor, ql.Period(3,ql.Months),
            cal, ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        eur_coupons = tuple(ql.as_floating_rate_coupon(x) for x in ql.IborLeg([1.0],schedule,eur_index))
        usd_coupons = tuple(ql.as_floating_rate_coupon(x) for x in ql.IborLeg([1.0],schedule,usd_index))
        maturity = schedule[-1]
        def residual(last_df: float) -> float:
            trial = DiscountCurveNodes.from_quantlib(
                dates+[maturity],dfs+[last_df]).to_quantlib(ql.Actual365Fixed())
            return _native_style_spread(eur.eur1d,trial,eur_coupons,usd_coupons,
                                        reset_reference,cal,quotes[_SPOT])-quotes[key]
        lo, hi = 1e-6, 3.0
        try:
            solved, _ = solve_bisection(residual, lo, hi, iterations=75)
        except ValueError as exc:
            raise ExposureUsdInEurSourceError(
                f'cannot bracket native-style basis pillar {key}') from exc
        gap = residual(solved)
        if abs(gap) > 1e-12:
            raise ExposureUsdInEurSourceError(f'basis pillar residual too large {key}: {gap}')
        dates.append(maturity)
        dfs.append(solved)
        pillars.append(ExposureUsdInEurPillar('MtM basis',key,quotes[key],_date(maturity),gap))
    curve = DiscountCurveNodes.from_quantlib(dates,dfs).to_quantlib(ql.Actual365Fixed())
    pillars = tuple(pillars)
    return ExposureUsdInEurClosure(s.asof,curve,eur.eur1d,eur.eur3m,usd.usd3m,quotes[_SPOT],pillars,
        eur.source_sha256,sha256('\n'.join(p.key for p in pillars).encode()).hexdigest()), usd


def build_exposure_usd_in_eur_closure(s: ExposureUsdInEurSources) -> ExposureUsdInEurClosure:
    """Return independently frozen curves from a fresh QuantLib worker process."""
    cross, _ = _run_cross_worker(s, include_dependencies=False)
    return cross


def _build_exposure_usd_and_cross_closure(s: ExposureUsdInEurSources
                                         ) -> tuple[ExposureUsdClosure, ExposureUsdInEurClosure]:
    """Build both selected closures once in the isolated source-owned worker."""
    cross, usd = _run_cross_worker(s, include_dependencies=True)
    if usd is None or usd.source_sha256 != cross.source_sha256:
        raise ExposureUsdInEurSourceError('bundled dependency source snapshots differ')
    from ingot.adapters.market_inputs.exposure_usd import _usd_curve_economic_signature
    if _usd_curve_economic_signature(cross.usd3m) != dict(usd.curve_economic_signatures)['USD3M']:
        raise ExposureUsdInEurSourceError('bundled dependency curve economics differ')
    return usd, cross


def _run_cross_worker(s: ExposureUsdInEurSources, *, include_dependencies: bool
                      ) -> tuple[ExposureUsdInEurClosure, ExposureUsdClosure | None]:
    request=json.dumps(dict(curveconfig=str(s.curveconfig.resolve()),conventions=str(s.conventions.resolve()),
                            market=str(s.market.resolve()),asof=s.asof.isoformat(),
                            include_dependencies=include_dependencies))
    run=subprocess.run([sys.executable,'-m','ingot.adapters.market_inputs.exposure_usd_in_eur','--worker'],
                       input=request,text=True,capture_output=True,timeout=60,check=False)
    if run.returncode:
        raise ExposureUsdInEurSourceError(run.stderr.strip() or 'USD-IN-EUR worker failed')
    data=json.loads(run.stdout)
    def curve(name: str) -> ql.YieldTermStructure:
        nodes=data[name]
        return DiscountCurveNodes(
            tuple(date.fromisoformat(x[0]) for x in nodes),
            tuple(x[1] for x in nodes),
        ).to_quantlib(ql.Actual365Fixed())
    cross = ExposureUsdInEurClosure(date.fromisoformat(data['asof']),curve('usd_in_eur'),curve('eur1d'),
        curve('eur3m'),curve('usd3m'),data['spot_eur_usd'],
        tuple(ExposureUsdInEurPillar(x['kind'],x['key'],x['quote'],date.fromisoformat(x['maturity']),x['residual']) for x in data['pillars']),
        tuple(tuple(x) for x in data['source_sha256']),data['quote_key_sha256'])
    usd = _deserialize_usd_closure(data['source_usd']) if include_dependencies else None
    return cross, usd


def _worker() -> None:
    x=json.load(sys.stdin)
    result, usd=_build(ExposureUsdInEurSources(Path(x['curveconfig']),Path(x['conventions']),Path(x['market']),date.fromisoformat(x['asof'])))
    def nodes(c: ql.YieldTermStructure) -> list[tuple[str,float]]:
        return [(_date(d).isoformat(),float(v)) for d,v in zip(c.dates(),c.discounts())]
    data = dict(asof=result.asof.isoformat(),usd_in_eur=nodes(result.usd_in_eur),
        eur1d=nodes(result.eur1d),eur3m=nodes(result.eur3m),usd3m=nodes(result.usd3m),
        spot_eur_usd=result.spot_eur_usd,
        pillars=[dict(kind=p.kind,key=p.key,quote=p.quote,maturity=p.maturity.isoformat(),residual=p.residual) for p in result.pillars],
        source_sha256=result.source_sha256,quote_key_sha256=result.quote_key_sha256)
    if x.get('include_dependencies', False):
        data['source_usd'] = _serialize_usd_closure(usd)
    print(json.dumps(data))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    try:
        _worker()
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1) from None
