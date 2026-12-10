
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolSources, ExposureFxVolSourceError, build_exposure_fx_vol)


BASE = NATIVE_EXAMPLES
SOURCES = ExposureFxVolSources(BASE/'Exposure/Input/ore_capfloor.xml',
    BASE/'Input/curveconfig.xml', BASE/'Input/todaysmarket.xml',
    BASE/'Input/market_20160205.txt')


@pytest.fixture(scope='module')
def closure():
    if not SOURCES.ore.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    return build_exposure_fx_vol(SOURCES, "EURUSD")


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


def test_unselected_raw_path_is_rejected(tmp_path):
    if not SOURCES.ore.exists():
        pytest.skip('pinned original Exposure snapshot unavailable')
    changed = tmp_path/'market_20160205.txt'
    changed.write_bytes(SOURCES.market.read_bytes() + b'\n# changed\n')
    with pytest.raises(ExposureFxVolSourceError, match='configured raw source path'):
        build_exposure_fx_vol(replace(SOURCES, market=changed), "EURUSD")


def test_resolved_role_and_renamed_entrypoint_and_dimension_guard(tmp_path):
    if not SOURCES.ore.exists():
        pytest.skip('source snapshot unavailable')
    copied = tmp_path/'CustomBook/Input'
    shared = tmp_path/'Input'
    copied.mkdir(parents=True)
    shared.mkdir()
    ore = copied/'renamed.xml'
    ore.write_bytes(SOURCES.ore.read_bytes())
    paths = {}
    for field in ('curveconfig','todaysmarket','market'):
        p = shared/getattr(SOURCES,field).name
        p.write_bytes(getattr(SOURCES,field).read_bytes())
        paths[field] = p
    conventions = SOURCES.ore.parent.parent.parent/'Input/conventions.xml'
    (shared/'conventions.xml').write_bytes(conventions.read_bytes())
    local = ExposureFxVolSources(ore,paths['curveconfig'],paths['todaysmarket'],paths['market'])
    tree = ET.parse(ore)
    tree.getroot().find("./Markets/Parameter[@name='pricing']").text = 'collateral_inccy'
    tree.write(ore)
    result = build_exposure_fx_vol(local, "EURUSD")
    assert result.spot == pytest.approx(1.132337)
    assert dict(result.source_sha256)["ore"] == sha256(ore.read_bytes()).hexdigest()
    # A valid source file change is tracked by actual digest, never a fixture pin.
    paths['market'].write_bytes(paths['market'].read_bytes() + b"\n# source comment\n")
    changed = build_exposure_fx_vol(local, "EURUSD")
    assert changed.source_sha256 != result.source_sha256
    assert changed.pillars == result.pillars
    tree = ET.parse(paths['curveconfig'])
    node = next(n for n in tree.getroot().findall('./FXVolatilities/FXVolatility')
                if n.findtext('CurveId') == 'EURUSD')
    node.find('Dimension').text = 'Smile'
    tree.write(paths['curveconfig'])
    references = {node.findtext("FXForeignCurveID"), node.findtext("FXDomesticCurveID")}
    asof = date(2016, 2, 5)
    curve = ql.FlatForward(ql.Date.from_date(asof), 0.01, ql.Actual365Fixed())
    curves = {reference: curve for reference in references}
    with pytest.raises(ExposureFxVolSourceError, match='only ORE BFRR smile quotes are supported'):
        build_exposure_fx_vol(local, "EURUSD", curve_objects=curves)
