"""Pinned original MinimalSetup GBP direct zero curves and EURGBP spot roles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError


_PINNED = {
    'ore.xml': '6c70f82ec28c02051b352f4c63b859e8fa15c4341b41347802f9fae74f4f0f98',
    'curveconfig.xml': '3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022',
    'conventions.xml': '0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62',
    'todaysmarket.xml': '782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3',
    'market_20160205_flat.txt': '8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a',
}
_QUOTES = {
    'GBP1D': 'ZERO/RATE/GBP/GBP1D/A365F/1Y',
    'GBP6M': 'ZERO/RATE/GBP/GBP6M/A365F/1Y',
}
_SPOT = 'FX/RATE/EUR/GBP'
_ROLES = (
    ('discount:GBP', 'Yield/GBP/GBP1D'),
    ('forward:GBP-SONIA', 'Yield/GBP/GBP1D'),
    ('forward:GBP-LIBOR-6M', 'Yield/GBP/GBP6M'),
    ('forward:GBP-LIBOR-3M', 'Yield/GBP/GBP6M'),
    ('fx:EURGBP', 'FX/EUR/GBP'),
)


@dataclass(frozen=True, slots=True)
class MinimalSetupGbpFxClosure:
    asof: date
    gbp1d: ql.YieldTermStructure
    gbp6m: ql.YieldTermStructure
    gbp_per_eur: float
    maturity: date
    quote_values: tuple[tuple[str, float], ...]
    quote_residuals: tuple[tuple[str, float], ...]
    named_roles: tuple[tuple[str, str], ...]
    source_hashes: tuple[tuple[str, str], ...]
    selected_configuration: str = 'default'


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f'MinimalSetup needs exactly one {label}')
    return found[0]


def _expect(root: ET.Element, path: str, value: str, label: str) -> None:
    if (_one(root, path, label).text or '').strip() != value:
        raise UnsupportedInputError(f'MinimalSetup {label} differs from pinned source')


def _quote(lines: tuple[str, ...], key: str) -> float:
    selected = []
    for line in lines:
        fields = line.partition('#')[0].split()
        if len(fields) == 3 and fields[1] == key:
            if fields[0] != '20160205':
                raise UnsupportedInputError(f'wrong date for {key}')
            try:
                value = float(fields[2])
            except ValueError as exc:
                raise UnsupportedInputError(f'invalid quote {key}') from exc
            if not isfinite(value):
                raise UnsupportedInputError(f'nonfinite quote {key}')
            selected.append(value)
    if len(selected) != 1:
        raise UnsupportedInputError(f'missing or duplicate quote {key}')
    return selected[0]


def build_minimal_setup_gbp_fx_closure(source_input: Path) -> MinimalSetupGbpFxClosure:
    """Resolve the original default GBP/FX roles without changing QL globals."""
    root = Path(source_input)
    files = {}
    for name, digest in _PINNED.items():
        path = root/name
        if path.is_symlink() or not path.is_file():
            raise UnsupportedInputError(f'MinimalSetup {name} must be a regular file')
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise UnsupportedInputError(f'MinimalSetup {name} differs from pinned source')
        files[name] = data
    setup = ET.fromstring(files['ore.xml'])
    _expect(setup,"./Setup/Parameter[@name='asofDate']",'2016-02-05','asof')
    for selector in ('lgmcalibration','pricing','simulation'):
        _expect(setup,f"./Markets/Parameter[@name='{selector}']",'default',selector)
    market = ET.fromstring(files['todaysmarket.xml'])
    selection = _one(market,"./Configuration[@id='default']",'default market configuration')
    _expect(selection,'./DiscountingCurvesId','default','discount selector')
    _expect(selection,'./YieldCurvesId','default','yield selector')
    paths = (
        ("./DiscountingCurves[@id='default']/DiscountingCurve[@currency='GBP']",_ROLES[0][1]),
        ("./IndexForwardingCurves[@id='default']/Index[@name='GBP-SONIA']",_ROLES[1][1]),
        ("./IndexForwardingCurves[@id='default']/Index[@name='GBP-LIBOR-6M']",_ROLES[2][1]),
        ("./IndexForwardingCurves[@id='default']/Index[@name='GBP-LIBOR-3M']",_ROLES[3][1]),
        ("./FxSpots[@id='default']/FxSpot[@pair='EURGBP']",_ROLES[4][1]),
    )
    for path, value in paths:
        _expect(market,path,value,path)
    config = ET.fromstring(files['curveconfig.xml'])
    for curve_id, quote_id in _QUOTES.items():
        node = _one(config,f"./YieldCurves/YieldCurve[CurveId='{curve_id}']",curve_id)
        if {x.tag for x in node} != {'CurveId','CurveDescription','Currency','DiscountCurve','Segments'} or len(node) != 5:
            raise UnsupportedInputError(f'{curve_id} fields changed')
        _expect(node,'./Currency','GBP',f'{curve_id} currency')
        _expect(node,'./DiscountCurve','',f'{curve_id} discount dependency')
        segment = _one(node,'./Segments/Direct',f'{curve_id} direct segment')
        if len(node.findall('./Segments/*')) != 1 or len(segment.findall('./Quotes/Quote')) != 1:
            raise UnsupportedInputError(f'{curve_id} segment count changed')
        _expect(segment,'./Type','Zero',f'{curve_id} type')
        _expect(segment,'./Conventions','GBP-ZERO-CONVENTIONS-TENOR-BASED',f'{curve_id} convention')
        _expect(segment,'./Quotes/Quote',quote_id,f'{curve_id} quote')
    conventions = ET.fromstring(files['conventions.xml'])
    zero = _one(conventions,"./Zero[Id='GBP-ZERO-CONVENTIONS-TENOR-BASED']",'GBP zero convention')
    expected = {'Id':'GBP-ZERO-CONVENTIONS-TENOR-BASED','TenorBased':'true',
                'DayCounter':'A365','Compounding':'Continuous','CompoundingFrequency':'Daily',
                'TenorCalendar':'TARGET','SpotLag':'0','SpotCalendar':'TARGET',
                'RollConvention':'Following','EOM':'false'}
    if len(zero) != len(expected) or {x.tag:(x.text or '').strip() for x in zero} != expected:
        raise UnsupportedInputError('GBP zero convention changed')
    lines = tuple(files['market_20160205_flat.txt'].decode().splitlines())
    values = tuple((key,_quote(lines,key)) for key in (*_QUOTES.values(),_SPOT))
    quoted = dict(values)
    if quoted[_SPOT] <= 0:
        raise UnsupportedInputError('EURGBP spot must be positive')
    anchor = ql.Date(5,ql.February,2016)
    target = ql.TARGET()
    maturity = target.advance(anchor,ql.Period(1,ql.Years),ql.Following,False)
    daycount = ql.Actual365Fixed()
    accrual = daycount.yearFraction(anchor,maturity)
    curves = {}
    residuals = []
    for curve_id, key in _QUOTES.items():
        rate = quoted[key]
        df = exp(-rate*accrual)
        if not isfinite(df) or df <= 0:
            raise UnsupportedInputError(f'invalid {curve_id} discount factor')
        curve = ql.DiscountCurve((anchor,maturity),(1.0,df),daycount,target,ql.LogLinear())
        curve.enableExtrapolation()
        implied = -log(curve.discount(maturity))/accrual
        if abs(implied-rate) > 1e-12:
            raise UnsupportedInputError(f'{curve_id} direct zero fails reprice')
        curves[curve_id] = curve
        residuals.append((key,implied-rate))
    return MinimalSetupGbpFxClosure(date(2016,2,5),curves['GBP1D'],curves['GBP6M'],
        quoted[_SPOT],date(maturity.year(),maturity.month(),maturity.dayOfMonth()),
        values,tuple(residuals),_ROLES,
        tuple((name,sha256(data).hexdigest()) for name,data in files.items()))


__all__ = ['MinimalSetupGbpFxClosure','build_minimal_setup_gbp_fx_closure']
