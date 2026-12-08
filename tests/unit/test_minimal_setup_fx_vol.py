
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from datetime import date
from hashlib import sha256
from math import erf, log, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol


ENGINE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
GBP_PIN = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


@pytest.fixture(scope='module')
def actual():
    if not ENGINE.exists() or not GBP_PIN.exists():
        pytest.skip('pinned MinimalSetup source snapshots unavailable')
    return build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN)


def _cdf(x):
    return .5*(1+erf(x/sqrt(2)))


def test_source_atm_quote_and_inverse_pair_targets(actual):
    assert (actual.asof,actual.source_pair,actual.calibration_pair) == (
        date(2016,2,5),'EURGBP','GBPEUR')
    assert actual.source_quote_id == 'FX_OPTION/RATE_LNVOL/EUR/GBP/1Y/ATM'
    assert actual.source_quote_vol == .129775
    assert actual.source_expiry == date(2017,2,6)
    assert actual.source_quote_residual == 0
    assert actual.volatility.blackVol(ql.Date(5,2,2026),0.0) == pytest.approx(.129775)
    assert [x.tenor for x in actual.targets] == ['1Y','2Y','3Y','4Y','5Y','10Y']
    assert [x.expiry for x in actual.targets] == [date(y,2,5) for y in (2017,2018,2019,2020,2021,2026)]
    assert all(x.quoted_vol == .129775 for x in actual.targets)
    assert max(abs(x.residual_eur_per_gbp) for x in actual.targets) < 2e-16
    assert dict(actual.source_hashes)['ore.xml'] == sha256((ENGINE/'ore.xml').read_bytes()).hexdigest()
    assert dict(actual.source_hashes)['gbp_pin_ore.xml'] == sha256((GBP_PIN/'ore.xml').read_bytes()).hexdigest()


def test_independent_atmf_black_prices_and_clock_distinction(actual):
    from ingot.adapters.minimal_setup_market import build_minimal_setup_eur_closure
    from ingot.adapters.minimal_setup_market import build_minimal_setup_gbp_fx_closure
    eur = build_minimal_setup_eur_closure(ENGINE).market.discount_curves['EUR']
    gbp = build_minimal_setup_gbp_fx_closure(GBP_PIN).gbp1d
    spot = 1/.811938
    assert actual.targets[0].gbpeur_spot == pytest.approx(spot)
    for target in actual.targets:
        t = target.eur_time  # domestic EUR ACT/360 time used by FxEqOptionHelper
        # Recompute both date and helper-time forwards from source curves.
        expiry = ql.Date(target.expiry.day,target.expiry.month,target.expiry.year)
        date_forward = spot*gbp.discount(expiry)/eur.discount(expiry)
        helper_forward = spot*gbp.discount(t)/eur.discount(t)
        assert target.date_forward == pytest.approx(date_forward, abs=1e-14)
        assert target.helper_forward == pytest.approx(helper_forward, abs=1e-14)
        assert target.strike_atmf == pytest.approx(date_forward, abs=1e-14)
        assert date_forward > helper_forward
        std=.129775*sqrt(t)
        d1=(log(helper_forward/date_forward)+std*std/2)/std
        d2=d1-std
        independent=eur.discount(t)*(helper_forward*_cdf(d1)-date_forward*_cdf(d2))
        assert target.target_eur_per_gbp == pytest.approx(independent,abs=2e-15)
    assert actual.targets[0].target_eur_per_gbp == pytest.approx(.06243740605692408,abs=2e-14)


def test_simulation_hash_is_provenance_but_unsupported_fx_terms_reject(tmp_path,actual):
    if not ENGINE.exists() or not GBP_PIN.exists():
        pytest.skip('pinned MinimalSetup source snapshots unavailable')
    for name in ('ore.xml','curveconfig.xml','conventions.xml','todaysmarket.xml',
                 'market_20160205_flat.txt','simulation.xml','pricingengine.xml'):
        (tmp_path/name).write_bytes((ENGINE/name).read_bytes())
    sim=tmp_path/'simulation.xml'
    sim.write_bytes(sim.read_bytes()+b'\n<!-- byte-only provenance change -->\n')
    reformatted=build_minimal_setup_eurgbp_fx_vol(tmp_path,GBP_PIN)
    assert reformatted.source_pair=='EURGBP'
    assert dict(reformatted.source_hashes)['simulation.xml']==sha256(sim.read_bytes()).hexdigest()
    root=ET.parse(sim).getroot()
    model=root.find("./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM[@foreignCcy='GBP']")
    model.find('./CalibrationType').text='MultiStep'
    sim.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    with pytest.raises(UnsupportedInputError,match='FX calibration type differs'):
        build_minimal_setup_eurgbp_fx_vol(tmp_path,GBP_PIN)
    other=tmp_path/'gbp'
    other.mkdir()
    for name in ('ore.xml','curveconfig.xml','conventions.xml','todaysmarket.xml',
                 'market_20160205_flat.txt'):
        (other/name).write_bytes((GBP_PIN/name).read_bytes())
    market=other/'market_20160205_flat.txt'
    market.write_bytes(market.read_bytes()+b'\n# changed\n')
    comment_only=build_minimal_setup_eurgbp_fx_vol(ENGINE,other)
    assert comment_only.targets==actual.targets
    assert dict(comment_only.source_hashes)['gbp_pin_market_20160205_flat.txt'] == sha256(
        market.read_bytes()).hexdigest()
