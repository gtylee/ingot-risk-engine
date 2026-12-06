from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolSources, ExposureFxVolSourceError, build_exposure_eurusd_fx_vol)
import ingot.adapters.market_inputs.exposure_fx_vol as fx_module


BASE = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples')
SOURCES = ExposureFxVolSources(BASE/'Exposure/Input/ore_capfloor.xml',
    BASE/'Input/curveconfig.xml', BASE/'Input/todaysmarket.xml',
    BASE/'Input/market_20160205.txt')


@pytest.fixture(scope='module')
def closure():
    if not SOURCES.ore.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    return build_exposure_eurusd_fx_vol(SOURCES)


def test_exact_selected_atm_quotes_and_source_identity(closure):
    assert closure.asof == date(2016, 2, 5)
    assert closure.pair == closure.curve_id == 'EURUSD'
    assert closure.spot_quote_id == 'FX/RATE/EUR/USD'
    assert closure.spot == pytest.approx(1.132337)
    assert closure.calendar == 'EUR,USD joint (implicit)'
    assert closure.time_interpolation == 'linear total variance'
    assert closure.time_extrapolation == 'flat volatility'
    assert [(p.tenor, p.expiry, p.quoted_vol) for p in closure.pillars] == [
        ('1M', date(2016,3,7), .121699),
        ('3M', date(2016,5,5), .115589),
        ('6M', date(2016,8,5), .121982),
        ('1Y', date(2017,2,6), .120825),
        ('2Y', date(2018,2,5), .120465),
        ('3Y', date(2019,2,5), .122993),
        ('10Y', date(2026,2,5), .13628),
    ]
    assert max(abs(p.residual) for p in closure.pillars) < 2e-16
    assert dict(closure.source_sha256) == {
        name: sha256(getattr(SOURCES, name).read_bytes()).hexdigest()
        for name in ('ore','curveconfig','todaysmarket','market')}


def test_independent_total_variance_interpolation_and_extrapolation(closure):
    left, right = closure.pillars[2:4]
    midpoint = left.expiry + timedelta(days=41)
    t0 = (left.expiry-closure.asof).days/365
    t1 = (right.expiry-closure.asof).days/365
    t = (midpoint-closure.asof).days/365
    w0, w1 = left.quoted_vol**2*t0, right.quoted_vol**2*t1
    expected = ((w0 + (w1-w0)*(t-t0)/(t1-t0))/t)**.5
    assert closure.volatility(midpoint) == pytest.approx(expected, abs=1e-15)
    assert closure.volatility(closure.asof + timedelta(days=7)) == pytest.approx(
        closure.pillars[0].quoted_vol, abs=1e-15)
    assert closure.volatility(date(2030,2,5)) == pytest.approx(
        closure.pillars[-1].quoted_vol, abs=1e-15)
    with pytest.raises(ValueError, match='precedes'):
        closure.volatility(date(2016,2,4))


def test_changed_raw_bytes_rejected_even_if_unselected(tmp_path):
    if not SOURCES.ore.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    changed = tmp_path/'market_20160205.txt'
    changed.write_bytes(SOURCES.market.read_bytes() + b'\n# changed\n')
    with pytest.raises(ExposureFxVolSourceError, match='market differs from pinned'):
        build_exposure_eurusd_fx_vol(replace(SOURCES, market=changed))


def test_mutated_selector_and_dimension_fail_closed(tmp_path, monkeypatch):
    if not SOURCES.ore.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    # Test the semantic guard with a locally repinned mutated copy. Production
    # still requires the fixed original hashes above.
    copied = tmp_path/'Examples/Exposure/Input'
    shared = tmp_path/'Examples/Input'
    copied.mkdir(parents=True)
    shared.mkdir()
    ore = copied/'ore_capfloor.xml'
    ore.write_bytes(SOURCES.ore.read_bytes())
    paths = {}
    for field in ('curveconfig','todaysmarket','market'):
        p = shared/getattr(SOURCES,field).name
        p.write_bytes(getattr(SOURCES,field).read_bytes())
        paths[field] = p
    local = ExposureFxVolSources(ore,paths['curveconfig'],paths['todaysmarket'],paths['market'])
    tree = ET.parse(ore)
    tree.getroot().find("./Markets/Parameter[@name='fxcalibration']").text = 'default'
    tree.write(ore)
    monkeypatch.setitem(fx_module._PINNED_ENTRYPOINTS, 'capfloor', sha256(ore.read_bytes()).hexdigest())
    with pytest.raises(ExposureFxVolSourceError, match='calibration/pricing selector'):
        build_exposure_eurusd_fx_vol(local)
    ore.write_bytes(SOURCES.ore.read_bytes())
    monkeypatch.setitem(fx_module._PINNED_ENTRYPOINTS, 'capfloor', sha256(ore.read_bytes()).hexdigest())
    tree = ET.parse(paths['curveconfig'])
    node = next(n for n in tree.getroot().findall('./FXVolatilities/FXVolatility')
                if n.findtext('CurveId') == 'EURUSD')
    node.find('Dimension').text = 'Smile'
    tree.write(paths['curveconfig'])
    monkeypatch.setitem(fx_module._PINNED, 'curveconfig',
                        sha256(paths['curveconfig'].read_bytes()).hexdigest())
    with pytest.raises(ExposureFxVolSourceError, match='convention/curve role'):
        build_exposure_eurusd_fx_vol(local)
