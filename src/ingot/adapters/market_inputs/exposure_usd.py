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
from types import SimpleNamespace

import QuantLib as ql

from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs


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
    curve_economic_signatures: tuple[tuple[str, tuple], ...]

    def __post_init__(self) -> None:
        signatures = _usd_curve_economic_signatures(self.usd1d, self.usd3m)
        if self.curve_economic_signatures != signatures:
            raise ExposureUsdSourceError(
                "USD curve nodes differ from their frozen source-built economics")

    def assert_source_curves_unchanged(self) -> None:
        """Reject changed nodes or interpolation terms despite retained source hashes."""
        if self.curve_economic_signatures != _usd_curve_economic_signatures(
                self.usd1d, self.usd3m):
            raise ExposureUsdSourceError(
                "USD curve nodes differ from their frozen source-built economics")


def _usd_curve_economic_signature(curve: ql.YieldTermStructure) -> tuple:
    return (
        type(curve).__module__, type(curve).__qualname__, curve.referenceDate().ISO(),
        curve.dayCounter().name(), bool(curve.allowsExtrapolation()),
        tuple((date(day.year(), day.month(), day.dayOfMonth()).isoformat(), float(df))
              for day, df in curve.nodes()),
    )


def _usd_curve_economic_signatures(
    usd1d: ql.YieldTermStructure, usd3m: ql.YieldTermStructure,
) -> tuple[tuple[str, tuple], ...]:
    return (("USD1D", _usd_curve_economic_signature(usd1d)),
            ("USD3M", _usd_curve_economic_signature(usd3m)))


_PINNED_SHA256 = {
    'curveconfig': '56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f',
    'conventions': '50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef',
    'market': '9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa',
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


def _validate_sources(sources: ExposureUsdSources) -> None:
    if sources.asof != date(2016, 2, 5):
        raise ExposureUsdSourceError('only pinned 2016-02-05 Exposure snapshot is supported')
    for name, expected_hash in _PINNED_SHA256.items():
        try:
            actual_hash = sha256(getattr(sources, name).read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureUsdSourceError(f'{name} source unavailable') from exc
        if actual_hash != expected_hash:
            raise ExposureUsdSourceError(f'{name} differs from pinned Exposure source')
    request = SimpleNamespace(curve_config_file=sources.curveconfig,
                              conventions_file=sources.conventions)
    specs = resolve_curve_specs(request, {"USD1D", "USD3M"})
    overnight, term = specs["USD1D"], specs["USD3M"]
    if (overnight.currency != "USD" or term.currency != "USD"
            or term.discount_curve_id != "USD1D"
            or {segment.segment_type for segment in overnight.helper_segments} != {"Deposit", "OIS"}
            or {segment.segment_type for segment in term.helper_segments} != {"Deposit", "FRA", "Swap"}):
        raise ExposureUsdSourceError("selected USD discount/projection roles are unsupported")


def _build_in_process(sources: ExposureUsdSources) -> ExposureUsdClosure:
    """Worker-only bootstrap; the process exits after serializing frozen nodes."""
    _validate_sources(sources)
    previous = ql.Settings.instance().evaluationDate
    previous_at_par = ql.IborCoupon.usingAtParCoupons()
    ql.IborCoupon.createAtParCoupons()
    asof = ql.Date.from_date(sources.asof)
    ql.Settings.instance().evaluationDate = asof
    try:
        first = build_ore_helper_curve(
            asof=sources.asof, curve_id='USD1D',
            curve_config_file=sources.curveconfig,
            conventions_file=sources.conventions, market_file=sources.market)
        second = build_ore_helper_curve(
            asof=sources.asof, curve_id="USD3M",
            curve_config_file=sources.curveconfig,
            conventions_file=sources.conventions, market_file=sources.market,
            dependency_curves={"USD1D": first.curve})
        segment_by_quote = {
            quote_id: segment.segment_type
            for closure in (first, second)
            for segment in closure.spec.helper_segments
            for quote_id in segment.quote_ids
        }
        pillars = tuple(ExposureUsdPillar(
            curve_id, segment_by_quote[item.quote_key], item.quote_key,
            item.quote, item.maturity, item.implied_quote, item.residual)
            for curve_id, closure in (("USD1D", first), ("USD3M", second))
            for item in closure.pillars)
        hashes = tuple((name, sha256(getattr(sources,name).read_bytes()).hexdigest()) for name in ('curveconfig','conventions','market'))
        key_hash = sha256('\n'.join(p.key for p in pillars).encode()).hexdigest()
        return ExposureUsdClosure(
            sources.asof, first.curve, second.curve, pillars, hashes, key_hash,
            _usd_curve_economic_signatures(first.curve, second.curve))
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
    usd1d, usd3m = restore_curve('usd1d'), restore_curve('usd3m')
    return ExposureUsdClosure(
        date.fromisoformat(result['asof']), usd1d, usd3m,
        tuple(ExposureUsdPillar(p['curve'], p['segment'], p['key'], p['quote'],
             date.fromisoformat(p['maturity']), p['implied_quote'], p['residual'])
             for p in result['pillars']),
        tuple(tuple(x) for x in result['source_sha256']), result['quote_key_sha256'],
        _usd_curve_economic_signatures(usd1d, usd3m),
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
