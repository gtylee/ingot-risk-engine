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
from types import SimpleNamespace

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_usd import _date, _PINNED_SHA256
from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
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


def _validate(s: ExposureEurSources) -> None:
    if s.asof != date(2016,2,5):
        raise ExposureEurSourceError('only pinned 2016-02-05 Exposure snapshot is supported')
    for name, digest in _PINNED_SHA256.items():
        try:
            if sha256(getattr(s,name).read_bytes()).hexdigest() != digest:
                raise ExposureEurSourceError(f'{name} differs from pinned Exposure source')
        except OSError as exc:
            raise ExposureEurSourceError(f'{name} unavailable') from exc
    request = SimpleNamespace(curve_config_file=s.curveconfig,
                              conventions_file=s.conventions)
    specs = resolve_curve_specs(request, {"EUR1D", "EUR3M"})
    overnight, term = specs["EUR1D"], specs["EUR3M"]
    if (overnight.currency != "EUR" or term.currency != "EUR"
            or term.discount_curve_id != "EUR1D"
            or {segment.segment_type for segment in overnight.helper_segments} != {"Deposit", "OIS"}
            or {segment.segment_type for segment in term.helper_segments} != {"Deposit", "FRA", "Swap"}):
        raise ExposureEurSourceError("selected EUR discount/projection roles are unsupported")


def _build(s: ExposureEurSources) -> ExposureEurClosure:
    _validate(s)
    previous_date = ql.Settings.instance().evaluationDate
    previous_at_par = ql.IborCoupon.usingAtParCoupons()
    asof = ql.Date.from_date(s.asof)
    ql.Settings.instance().evaluationDate = asof
    ql.IborCoupon.createAtParCoupons()
    try:
        first = build_ore_helper_curve(
            asof=s.asof, curve_id="EUR1D", curve_config_file=s.curveconfig,
            conventions_file=s.conventions, market_file=s.market)
        second = build_ore_helper_curve(
            asof=s.asof, curve_id="EUR3M", curve_config_file=s.curveconfig,
            conventions_file=s.conventions, market_file=s.market,
            dependency_curves={"EUR1D": first.curve})
        segment_by_quote = {
            quote_id: segment.segment_type
            for closure in (first, second)
            for segment in closure.spec.helper_segments
            for quote_id in segment.quote_ids
        }
        pillars = tuple(ExposureEurPillar(
            curve_id, segment_by_quote[item.quote_key], item.quote_key,
            item.quote, item.maturity, item.residual)
            for curve_id, closure in (("EUR1D", first), ("EUR3M", second))
            for item in closure.pillars)
        hashes = tuple((name, sha256(getattr(s, name).read_bytes()).hexdigest())
                       for name in ("curveconfig", "conventions", "market"))
        return ExposureEurClosure(
            s.asof, first.curve, second.curve, pillars, hashes,
            sha256("\n".join(p.key for p in pillars).encode()).hexdigest())
    finally:
        ql.Settings.instance().evaluationDate = previous_date
        if previous_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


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
