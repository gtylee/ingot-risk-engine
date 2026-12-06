"""Pinned Exposure EUR/USD ATM FX volatility from raw ORE selectors.

OREData fxvolcurve.cpp's ATM branch uses QuantLib BlackVarianceCurve with
forceMonotoneVariance=false, Actual/365 (Fixed), and extrapolation enabled.
The seven selected ATM quotes do not require spot, discount curves, delta
conversion, or smile calibration. RR/BF and extra ATM tenors are inactive.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql


class ExposureFxVolSourceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ExposureFxVolSources:
    ore: Path
    curveconfig: Path
    todaysmarket: Path
    market: Path


@dataclass(frozen=True, slots=True)
class ExposureFxVolPillar:
    quote_id: str
    tenor: str
    expiry: date
    quoted_vol: float
    repriced_vol: float
    residual: float


@dataclass(frozen=True, slots=True)
class ExposureFxVolClosure:
    asof: date
    pair: str
    curve_id: str
    spot_quote_id: str
    spot: float
    calendar: str
    day_counter: str
    atm_type: str
    delta_type: str
    time_interpolation: str
    time_extrapolation: str
    pillars: tuple[ExposureFxVolPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    surface: ql.BlackVarianceCurve

    def volatility(self, expiry: date) -> float:
        if expiry < self.asof:
            raise ValueError('FX vol expiry precedes valuation date')
        qdate = ql.Date(expiry.day, expiry.month, expiry.year)
        return float(self.surface.blackVol(qdate, 0.0, True))


_PINNED = {
    'curveconfig': '56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f',
    'todaysmarket': 'efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433',
    'market': '9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa',
}
_PINNED_ENTRYPOINTS = {
    'capfloor': 'e906bfdb16c73b4de14d1032aa42d5a9aa4a9ccb6f7a9b97bb1bca440ccd4882',
    'fx': '762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3',
}
_TENORS = ('1M', '3M', '6M', '1Y', '2Y', '3Y', '10Y')


def _one(node: ET.Element, path: str) -> str:
    matches = node.findall(path)
    if len(matches) != 1 or not (matches[0].text or '').strip():
        raise ExposureFxVolSourceError(f'exactly one nonempty {path} required')
    return matches[0].text.strip()


def build_exposure_eurusd_fx_vol(sources: ExposureFxVolSources) -> ExposureFxVolClosure:
    """Reprice every configured ATM quote on the selected native QL curve."""
    files = tuple((name, Path(getattr(sources, name)).resolve())
                  for name in ('curveconfig', 'todaysmarket', 'market'))
    ore_path = Path(sources.ore).resolve()
    entrypoint_case = ore_path.stem.removeprefix('ore_')
    if entrypoint_case not in {'capfloor', 'fx'}:
        raise ExposureFxVolSourceError('only original Exposure capfloor and fx entrypoints are supported')
    files = (('ore', ore_path), *files)
    hashes = []
    for name, path in files:
        try:
            digest = sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureFxVolSourceError(f'{name} raw source unavailable') from exc
        expected = (_PINNED_ENTRYPOINTS[entrypoint_case] if name == 'ore'
                    else _PINNED[name])
        if digest != expected:
            raise ExposureFxVolSourceError(f'{name} differs from pinned Exposure source')
        hashes.append((name, digest))
    path = dict(files)
    root = ET.parse(path['ore']).getroot()
    setup = root.find('Setup')
    markets = root.find('Markets')
    if root.tag != 'ORE' or setup is None or markets is None:
        raise ExposureFxVolSourceError('ORE Setup and Markets required')
    def parameters(node: ET.Element) -> dict[str, str]:
        values = {}
        for item in node.findall('Parameter'):
            key = item.get('name')
            if not key or key in values:
                raise ExposureFxVolSourceError('duplicate or empty ORE parameter')
            values[key] = (item.text or '').strip()
        return values
    p, m = parameters(setup), parameters(markets)
    if (p.get('asofDate'), p.get('inputPath'), m.get('fxcalibration'), m.get('pricing')) != (
            '2016-02-05', 'Input', 'xois_eur', 'xois_eur'):
        raise ExposureFxVolSourceError('unsupported FX calibration/pricing selector or date')
    if (p.get('curveConfigFile'), p.get('marketConfigFile'), p.get('marketDataFile')) != (
            '../../Input/curveconfig.xml', '../../Input/todaysmarket.xml',
            '../../Input/market_20160205.txt'):
        raise ExposureFxVolSourceError('unsupported raw FX volatility source paths')
    if path['ore'].parent.name != 'Input' or path['ore'].parent.parent.name != 'Exposure':
        raise ExposureFxVolSourceError('ORE file must be in Exposure/Input')
    shared = path['ore'].parent.parent.parent / 'Input'
    if any(path[key].parent != shared for key in ('curveconfig', 'todaysmarket', 'market')):
        raise ExposureFxVolSourceError('FX volatility files must be in shared Examples/Input')

    market_root = ET.parse(path['todaysmarket']).getroot()
    configs = market_root.findall("./Configuration[@id='xois_eur']")
    if len(configs) != 1:
        raise ExposureFxVolSourceError('one xois_eur market configuration required')
    explicit_vol_id = configs[0].findtext('FxVolatilitiesId')
    if explicit_vol_id is not None and explicit_vol_id.strip() != 'default':
        raise ExposureFxVolSourceError('unsupported FX volatility mapping selector')
    explicit_spot_id = configs[0].findtext('FxSpotsId')
    if explicit_spot_id is not None and explicit_spot_id.strip() != 'default':
        raise ExposureFxVolSourceError('unsupported FX spot mapping selector')
    mapping = market_root.findall("./FxVolatilities[@id='default']/FxVolatility[@pair='EURUSD']")
    if len(mapping) != 1 or (mapping[0].text or '').strip() != 'FXVolatility/EUR/USD/EURUSD':
        raise ExposureFxVolSourceError('unsupported selected EURUSD FX volatility mapping')
    spot_mapping = market_root.findall("./FxSpots[@id='default']/FxSpot[@pair='EURUSD']")
    if len(spot_mapping) != 1 or (spot_mapping[0].text or '').strip() != 'FX/EUR/USD':
        raise ExposureFxVolSourceError('unsupported selected EURUSD spot mapping')
    config = ET.parse(path['curveconfig']).getroot()
    nodes = [node for node in config.findall('./FXVolatilities/FXVolatility')
             if node.findtext('CurveId') == 'EURUSD']
    if len(nodes) != 1:
        raise ExposureFxVolSourceError('one EURUSD FX volatility configuration required')
    node = nodes[0]
    fields = [child.tag for child in node]
    expected = {'CurveId', 'CurveDescription', 'Dimension', 'Expiries', 'FXSpotID',
                'FXForeignCurveID', 'FXDomesticCurveID'}
    if len(fields) != len(expected) or set(fields) != expected:
        raise ExposureFxVolSourceError('unsupported or duplicate EURUSD FX volatility field')
    if (_one(node, 'Dimension'), _one(node, 'FXSpotID'),
            _one(node, 'FXForeignCurveID'), _one(node, 'FXDomesticCurveID')) != (
            'ATM', 'FX/EUR/USD', 'Yield/USD/USD1D', 'Yield/EUR/EUR1D'):
        raise ExposureFxVolSourceError('unsupported EURUSD FX volatility convention/curve role')
    tenors = tuple(x.strip() for x in _one(node, 'Expiries').split(','))
    if tenors != _TENORS:
        raise ExposureFxVolSourceError('unsupported selected EURUSD ATM tenors')
    selected = tuple(f'FX_OPTION/RATE_LNVOL/EUR/USD/{tenor}/ATM' for tenor in tenors)
    quotes: dict[str, float] = {}
    spot_values: list[float] = []
    for line in path['market'].read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == 'FX/RATE/EUR/USD':
            if parts[0] != '20160205':
                raise ExposureFxVolSourceError('EURUSD spot has wrong date')
            try:
                spot_values.append(float(parts[2]))
            except ValueError as exc:
                raise ExposureFxVolSourceError('invalid EURUSD spot') from exc
        if len(parts) == 3 and parts[1] in selected:
            if parts[0] != '20160205' or parts[1] in quotes:
                raise ExposureFxVolSourceError(f'duplicate or wrong-dated EURUSD FX quote {parts[1]}')
            try:
                value = float(parts[2])
            except ValueError as exc:
                raise ExposureFxVolSourceError(f'invalid EURUSD FX quote {parts[1]}') from exc
            if not isfinite(value) or value <= 0:
                raise ExposureFxVolSourceError(f'invalid EURUSD FX quote {parts[1]}')
            quotes[parts[1]] = value
    if any(key not in quotes for key in selected):
        raise ExposureFxVolSourceError('missing selected EURUSD ATM quote')
    if len(spot_values) != 1 or not isfinite(spot_values[0]) or spot_values[0] <= 0:
        raise ExposureFxVolSourceError('one positive EURUSD spot quote required')
    asof = ql.Date(5, ql.February, 2016)
    # ORE's default Calendar for FX/EUR/USD is the EUR,USD joint calendar;
    # absent DayCounter is Actual/365 and ATM uses no delta conversion.
    calendar = ql.JointCalendar(ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement))
    dates = tuple(calendar.advance(asof, ql.Period(tenor)) for tenor in tenors)
    if any(b <= a for a, b in zip(dates, dates[1:])):
        raise ExposureFxVolSourceError('duplicate or non-increasing FX vol expiry dates')
    vols = tuple(quotes[key] for key in selected)
    surface = ql.BlackVarianceCurve(asof, dates, vols, ql.Actual365Fixed(), False)
    surface.enableExtrapolation()
    pillars = tuple(ExposureFxVolPillar(key, tenor,
        date(d.year(), d.month(), d.dayOfMonth()), vol,
        float(surface.blackVol(d, 0.0)), float(surface.blackVol(d, 0.0))-vol)
        for key, tenor, d, vol in zip(selected, tenors, dates, vols))
    if any(abs(p.residual) > 1e-14 for p in pillars):
        raise ExposureFxVolSourceError('EURUSD ATM quote failed independent QL repricing')
    return ExposureFxVolClosure(date(2016, 2, 5), 'EURUSD', 'EURUSD',
        'FX/RATE/EUR/USD', spot_values[0],
        'EUR,USD joint (implicit)', 'Actual/365 (Fixed) (implicit)',
        'AtmDeltaNeutral (default, unused for ATM quotes)',
        'Spot (default, unused for ATM quotes)',
        'linear total variance', 'flat volatility', pillars, tuple(hashes), surface)
