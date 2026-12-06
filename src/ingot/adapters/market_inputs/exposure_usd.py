"""Pinned Exposure USD1D/USD3M curve closure using raw ORE market inputs.

This module does not select a collateral discount curve for USD cashflows.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
import re
from uuid import uuid4
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.market_builders.curve_nodes import DiscountCurveNodes


class ExposureUsdSourceError(ValueError):
    """The supplied files are not the supported Exposure USD curve specification."""


@dataclass(frozen=True)
class ExposureUsdSources:
    curveconfig: Path
    conventions: Path
    market: Path
    asof: date = date(2016, 2, 5)


@dataclass(frozen=True)
class ExposureUsdPillar:
    curve: str
    segment: str
    key: str
    quote: float
    maturity: date
    implied_quote: float
    residual: float


@dataclass(frozen=True)
class ExposureUsdClosure:
    asof: date
    usd1d: ql.YieldTermStructure
    usd3m: ql.YieldTermStructure
    pillars: tuple[ExposureUsdPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    quote_key_sha256: str


_EXPECTED = {
    'USD1D': (
        ('Deposit', 'USD-FED-FUNDS-CONVENTIONS', ('MM/RATE/USD/0D/1D',)),
        ('OIS', 'USD-OIS-CONVENTIONS', tuple('IR_SWAP/RATE/USD/2D/1D/' + t for t in
            ('1M','3M','6M','9M','1Y','1Y3M','1Y6M','1Y9M','2Y','3Y','4Y','5Y','7Y','10Y','12Y','15Y','20Y','25Y','30Y'))),
    ),
    'USD3M': (
        ('Deposit', 'USD-LIBOR-CONVENTIONS', tuple('MM/RATE/USD/2D/' + t for t in ('1W','1M','2M','3M'))),
        ('FRA', 'USD-3M-FRA-CONVENTIONS', tuple('FRA/RATE/USD/' + t + '/3M' for t in ('3M','6M','9M','1Y'))),
        ('Swap', 'USD-3M-SWAP-CONVENTIONS', tuple('IR_SWAP/RATE/USD/2D/3M/' + t for t in
            ('2Y','3Y','4Y','5Y','6Y','7Y','8Y','9Y','10Y','12Y','15Y','20Y','25Y','30Y'))),
    ),
}
_PINNED_SHA256 = {
    'curveconfig': '56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f',
    'conventions': '50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef',
    'market': '9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa',
}
_CONVENTIONS = {
    'USD-FED-FUNDS-CONVENTIONS': {'IndexBased':'true','Index':'USD-FedFunds'},
    'USD-LIBOR-CONVENTIONS': {'IndexBased':'true','Index':'USD-LIBOR'},
    'USD-3M-FRA-CONVENTIONS': {'Index':'USD-LIBOR-3M'},
    'USD-3M-SWAP-CONVENTIONS': {'FixedCalendar':'US,UK','FixedFrequency':'Semiannual','FixedConvention':'MF','FixedDayCounter':'30/360','Index':'USD-LIBOR-3M'},
    'USD-OIS-CONVENTIONS': {'SpotLag':'2','Index':'USD-FedFunds','FixedDayCounter':'A360','PaymentLag':'2','EOM':'false','FixedFrequency':'Annual','FixedConvention':'Following','FixedPaymentConvention':'Following','Rule':'Backward','RateCutoff':'1'},
}


def _period(raw: str) -> ql.Period:
    pieces = re.findall(r'(\d+)([DWMY])', raw)
    if not pieces or ''.join(n + u for n, u in pieces) != raw:
        raise ExposureUsdSourceError(f'unsupported tenor {raw}')
    if len(pieces) == 1 and pieces[0][1] == 'W':
        return ql.Period(int(pieces[0][0]), ql.Weeks)
    months = sum(int(n) * (12 if u == 'Y' else 1) for n, u in pieces if u in 'MY')
    days = sum(int(n) * (7 if u == 'W' else 1) for n, u in pieces if u in 'DW')
    if months and days:
        raise ExposureUsdSourceError(f'mixed tenor {raw}')
    return ql.Period(months, ql.Months) if months else ql.Period(days, ql.Days)


def _date(d: ql.Date) -> date:
    return date(d.year(), d.month(), d.dayOfMonth())


def _xml(root: Path) -> ET.Element:
    try:
        return ET.fromstring(root.read_bytes())
    except (OSError, ET.ParseError) as exc:
        raise ExposureUsdSourceError(f'invalid source {root}') from exc


def _validate_sources(sources: ExposureUsdSources) -> dict[str, float]:
    if sources.asof != date(2016, 2, 5):
        raise ExposureUsdSourceError('only pinned 2016-02-05 Exposure snapshot is supported')
    for name, expected_hash in _PINNED_SHA256.items():
        try:
            actual_hash = sha256(getattr(sources, name).read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureUsdSourceError(f'{name} source unavailable') from exc
        if actual_hash != expected_hash:
            raise ExposureUsdSourceError(f'{name} differs from pinned Exposure source')
    config = _xml(sources.curveconfig)
    for curve_id, expected in _EXPECTED.items():
        matches = [n for n in config.iter('YieldCurve') if n.findtext('CurveId') == curve_id]
        if len(matches) != 1:
            raise ExposureUsdSourceError(f'{curve_id} definition missing or duplicated')
        node = matches[0]
        if node.findtext('Currency') != 'USD' or node.findtext('DiscountCurve') != 'USD1D':
            raise ExposureUsdSourceError(f'{curve_id} currency/discount dependency changed')
        actual = tuple((n.findtext('Type'), n.findtext('Conventions'), tuple(x.text for x in n.findall('./Quotes/Quote'))) for n in node.findall('./Segments/Simple'))
        if actual != expected:
            raise ExposureUsdSourceError(f'{curve_id} instruments changed')
        if curve_id == 'USD1D' and (node.findtext('InterpolationVariable'),node.findtext('InterpolationMethod'),node.findtext('YieldCurveDayCounter'),node.findtext('Tolerance')) != ('Discount','LogLinear','A365','0.000000000001'):
            raise ExposureUsdSourceError('USD1D interpolation changed')
        if curve_id == 'USD3M' and any(node.findtext(k) is not None for k in ('InterpolationVariable','InterpolationMethod','YieldCurveDayCounter')):
            raise ExposureUsdSourceError('USD3M interpolation override requires review')
    conventions = _xml(sources.conventions)
    for name, expected in _CONVENTIONS.items():
        matches = [n for n in conventions.iter() if n.findtext('Id') == name]
        if len(matches) != 1 or {c.tag: c.text for c in matches[0] if c.tag != 'Id'} != expected:
            raise ExposureUsdSourceError(f'{name} convention changed')
    quotes = {}
    required = {key for segments in _EXPECTED.values() for _, _, keys in segments for key in keys}
    try:
        for line in sources.market.read_text().splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[1] in required:
                if fields[0] != '20160205' or fields[1] in quotes:
                    raise ExposureUsdSourceError(f'duplicate or wrong dated quote {fields[1]}')
                quotes[fields[1]] = float(fields[2])
    except OSError as exc:
        raise ExposureUsdSourceError('market source unavailable') from exc
    if quotes.keys() != required or not all(abs(x) < 1 and x == x for x in quotes.values()):
        raise ExposureUsdSourceError('missing or invalid USD market quotes')
    return quotes


def _build_in_process(sources: ExposureUsdSources) -> ExposureUsdClosure:
    """Worker-only bootstrap; the process exits after serializing frozen nodes."""
    quotes = _validate_sources(sources)
    previous = ql.Settings.instance().evaluationDate
    previous_at_par = ql.IborCoupon.usingAtParCoupons()
    ql.IborCoupon.createAtParCoupons()
    ql.Settings.instance().evaluationDate = ql.Date(5, ql.February, 2016)
    try:
        us = ql.UnitedStates(ql.UnitedStates.Settlement)
        us_uk = ql.JointCalendar(us, ql.UnitedKingdom(ql.UnitedKingdom.Exchange))
        # Unique history keys keep unrelated process-wide fixings out of this build.
        nonce = uuid4().hex
        fed = ql.FedFunds()
        overnight = ql.OvernightIndex('INGOT-FedFunds-' + nonce, fed.fixingDays(), ql.USDCurrency(), fed.fixingCalendar(), fed.dayCounter())
        usd_libor = ql.USDLibor(ql.Period(3, ql.Months))
        libor = ql.IborIndex('INGOT-USDLibor-' + nonce, usd_libor.tenor(), usd_libor.fixingDays(), ql.USDCurrency(), usd_libor.fixingCalendar(), usd_libor.businessDayConvention(), usd_libor.endOfMonth(), usd_libor.dayCounter())
        first = []
        for segment, convention, keys in _EXPECTED['USD1D']:
            for key in keys:
                if segment == 'Deposit':
                    helper = ql.DepositRateHelper(quotes[key], ql.Period(1, ql.Days), 0, overnight.fixingCalendar(), overnight.businessDayConvention(), overnight.endOfMonth(), overnight.dayCounter())
                else:
                    helper = ql.OISRateHelper(2, _period(key.rsplit('/',1)[1]), quotes[key], overnight, paymentLag=2, paymentConvention=ql.Following, paymentFrequency=ql.Annual, paymentCalendar=overnight.fixingCalendar(), lockoutDays=0, rule=ql.DateGeneration.Backward, convention=ql.Following, fixedDayCount=ql.Actual360())
                first.append((segment,key,helper))
        usd1d = ql.PiecewiseLogLinearDiscount(ql.Settings.instance().evaluationDate, [x[2] for x in first], ql.Actual365Fixed())
        usd1d.enableExtrapolation()
        # Force the first calibration before constructing dependent helpers.
        usd1d.discount(first[-1][2].latestDate())
        first_pillars = tuple(ExposureUsdPillar('USD1D', segment, key, quotes[key], _date(helper.latestDate()), helper.impliedQuote(), helper.impliedQuote()-quotes[key]) for segment,key,helper in first)
        usd1d = DiscountCurveNodes.from_quantlib(
            [ql.Settings.instance().evaluationDate] + [h.latestDate() for _,_,h in first],
            [1.0] + [usd1d.discount(h.latestDate()) for _,_,h in first],
        ).to_quantlib(ql.Actual365Fixed())
        discount = ql.YieldTermStructureHandle(usd1d)
        second = []
        for segment, convention, keys in _EXPECTED['USD3M']:
            for key in keys:
                tenor = key.rsplit('/',1)[1]
                if segment == 'Deposit':
                    deposit_index = ql.USDLibor(_period(tenor))
                    helper = ql.DepositRateHelper(quotes[key], _period(tenor), deposit_index.fixingDays(), deposit_index.fixingCalendar(), deposit_index.businessDayConvention(), deposit_index.endOfMonth(), deposit_index.dayCounter())
                elif segment == 'FRA':
                    start = _period(key.split('/')[-2]); months = start.length() * (12 if start.units() == ql.Years else 1)
                    helper = ql.FraRateHelper(quotes[key], months, libor)
                else:
                    helper = ql.SwapRateHelper(quotes[key], _period(tenor), us_uk, ql.Semiannual, ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.USA), libor, ql.QuoteHandle(), ql.Period(0, ql.Days), discount)
                second.append((segment,key,helper))
        # ORE's USD3M segment leaves the interpolation fields unspecified. This
        # bounded closure uses the ORE default discount/log-linear/ACT365 policy.
        usd3m = ql.PiecewiseLogLinearDiscount(ql.Settings.instance().evaluationDate, [x[2] for x in second], ql.Actual365Fixed())
        usd3m.enableExtrapolation()
        usd3m.discount(second[-1][2].latestDate())
        second_pillars = tuple(ExposureUsdPillar('USD3M', segment, key, quotes[key], _date(helper.latestDate()), helper.impliedQuote(), helper.impliedQuote()-quotes[key]) for segment,key,helper in second)
        pillars = first_pillars + second_pillars
        usd3m = DiscountCurveNodes.from_quantlib(
            [ql.Settings.instance().evaluationDate] + [h.latestDate() for _,_,h in second],
            [1.0] + [usd3m.discount(h.latestDate()) for _,_,h in second],
        ).to_quantlib(ql.Actual365Fixed())
        hashes = tuple((name, sha256(getattr(sources,name).read_bytes()).hexdigest()) for name in ('curveconfig','conventions','market'))
        key_hash = sha256('\n'.join(p.key for p in pillars).encode()).hexdigest()
        return ExposureUsdClosure(sources.asof, usd1d, usd3m, pillars, hashes, key_hash)
    finally:
        ql.Settings.instance().evaluationDate = previous
        if previous_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def build_exposure_usd_closure(sources: ExposureUsdSources) -> ExposureUsdClosure:
    """Build in a fresh process, returning fixed-node curves free of QL global state."""
    request = json.dumps({
        'curveconfig': str(sources.curveconfig.resolve()),
        'conventions': str(sources.conventions.resolve()),
        'market': str(sources.market.resolve()),
        'asof': sources.asof.isoformat(),
    })
    completed = subprocess.run(
        [sys.executable, '-m', 'ingot.adapters.market_inputs.exposure_usd', '--worker'],
        input=request, text=True, capture_output=True, timeout=30, check=False,
    )
    if completed.returncode:
        raise ExposureUsdSourceError(completed.stderr.strip() or 'USD curve worker failed')
    result = json.loads(completed.stdout)
    def restore_curve(name: str) -> ql.YieldTermStructure:
        nodes = result[name]
        return DiscountCurveNodes(
            tuple(date.fromisoformat(x[0]) for x in nodes),
            tuple(x[1] for x in nodes),
        ).to_quantlib(ql.Actual365Fixed())
    return ExposureUsdClosure(
        date.fromisoformat(result['asof']), restore_curve('usd1d'), restore_curve('usd3m'),
        tuple(ExposureUsdPillar(p['curve'], p['segment'], p['key'], p['quote'],
             date.fromisoformat(p['maturity']), p['implied_quote'], p['residual'])
             for p in result['pillars']),
        tuple(tuple(x) for x in result['source_sha256']), result['quote_key_sha256'],
    )


def _worker() -> None:
    data = json.load(sys.stdin)
    sources = ExposureUsdSources(Path(data['curveconfig']), Path(data['conventions']),
                                 Path(data['market']), date.fromisoformat(data['asof']))
    result = _build_in_process(sources)
    def nodes(curve: ql.YieldTermStructure) -> list[tuple[str, float]]:
        return [(_date(d).isoformat(), float(v)) for d, v in zip(curve.dates(), curve.discounts())]
    print(json.dumps({
        'asof': result.asof.isoformat(), 'usd1d': nodes(result.usd1d), 'usd3m': nodes(result.usd3m),
        'pillars': [dict(curve=p.curve, segment=p.segment, key=p.key, quote=p.quote,
                         maturity=p.maturity.isoformat(), implied_quote=p.implied_quote,
                         residual=p.residual) for p in result.pillars],
        'source_sha256': result.source_sha256, 'quote_key_sha256': result.quote_key_sha256,
    }))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    try:
        _worker()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None
