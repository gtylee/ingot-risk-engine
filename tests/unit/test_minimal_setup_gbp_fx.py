
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from datetime import date
from hashlib import sha256
from math import exp, log
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.minimal_setup_market import build_minimal_setup_gbp_fx_closure

SOURCE=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_pinned_gbp_roles_quotes_and_direct_zero_repricing():
    c=build_minimal_setup_gbp_fx_closure(SOURCE)
    assert c.asof==date(2016,2,5)
    assert c.maturity==date(2017,2,6)
    assert c.gbp_per_eur==0.811938
    assert c.selected_configuration=='default'
    assert dict(c.named_roles)=={
        'discount:GBP':'Yield/GBP/GBP1D',
        'forward:GBP-SONIA':'Yield/GBP/GBP1D',
        'forward:GBP-LIBOR-6M':'Yield/GBP/GBP6M',
        'forward:GBP-LIBOR-3M':'Yield/GBP/GBP6M',
        'fx:EURGBP':'FX/EUR/GBP',
    }
    assert dict(c.quote_values)=={
        'ZERO/RATE/GBP/GBP1D/A365F/1Y':0.025,
        'ZERO/RATE/GBP/GBP6M/A365F/1Y':0.026,
        'FX/RATE/EUR/GBP':0.811938,
    }
    assert dict(c.source_hashes)=={name:sha256((SOURCE/name).read_bytes()).hexdigest()
                                   for name in ('ore.xml','curveconfig.xml','conventions.xml',
                                                'todaysmarket.xml','market_20160205_flat.txt')}
    anchor=ql.Date(5,2,2016)
    maturity=ql.TARGET().advance(anchor,ql.Period(1,ql.Years),ql.Following,False)
    assert maturity==ql.Date(6,2,2017)
    accrual=ql.Actual365Fixed().yearFraction(anchor,maturity)
    for curve,rate,key in ((c.gbp1d,0.025,'ZERO/RATE/GBP/GBP1D/A365F/1Y'),
                           (c.gbp6m,0.026,'ZERO/RATE/GBP/GBP6M/A365F/1Y')):
        assert curve.referenceDate()==anchor
        assert abs(curve.discount(maturity)-exp(-rate*accrual))<1e-15
        assert abs(-log(curve.discount(maturity))/accrual-rate)<1e-15
        assert abs(dict(c.quote_residuals)[key])<1e-15


def test_log_linear_discount_extrapolation_and_proxy_selection():
    c=build_minimal_setup_gbp_fx_closure(SOURCE)
    anchor=ql.Date(5,2,2016); later=ql.Date(6,2,2026)
    t=ql.Actual365Fixed().yearFraction(anchor,later)
    assert abs(c.gbp1d.discount(later)-exp(-0.025*t))<1e-14
    assert abs(c.gbp6m.discount(later)-exp(-0.026*t))<1e-14
    assert c.gbp1d.discount(later)>c.gbp6m.discount(later)
    assert dict(c.named_roles)['forward:GBP-LIBOR-3M']=='Yield/GBP/GBP6M'
    assert dict(c.named_roles)['discount:GBP']!='Yield/GBP/GBP6M'


def test_reprices_changed_quote_and_rejects_unsupported_role(tmp_path):
    for name in ('ore.xml','curveconfig.xml','conventions.xml','todaysmarket.xml','market_20160205_flat.txt'):
        (tmp_path/name).write_bytes((SOURCE/name).read_bytes())
    market=tmp_path/'market_20160205_flat.txt'
    market.write_bytes(market.read_bytes().replace(b'GBP1D/A365F/1Y 0.025',b'GBP1D/A365F/1Y 0.024'))
    changed=build_minimal_setup_gbp_fx_closure(tmp_path)
    assert dict(changed.quote_values)['ZERO/RATE/GBP/GBP1D/A365F/1Y']==0.024
    baseline=build_minimal_setup_gbp_fx_closure(SOURCE)
    changed_maturity=ql.Date.from_date(changed.maturity)
    baseline_maturity=ql.Date.from_date(baseline.maturity)
    assert changed.gbp1d.discount(changed_maturity)!=pytest.approx(
        baseline.gbp1d.discount(baseline_maturity))
    market.write_bytes((SOURCE/'market_20160205_flat.txt').read_bytes())
    today=tmp_path/'todaysmarket.xml'
    today.write_bytes(today.read_bytes().replace(b'GBP-LIBOR-3M">Yield/GBP/GBP6M',
                                               b'GBP-LIBOR-3M">Yield/GBP/GBP1D'))
    with pytest.raises(UnsupportedInputError,match='one separate projection curve'):
        build_minimal_setup_gbp_fx_closure(tmp_path)


def test_ambient_quantlib_date_does_not_move_curve():
    original=ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate=ql.Date(1,1,2025)
        c=build_minimal_setup_gbp_fx_closure(SOURCE)
        assert ql.Settings.instance().evaluationDate==ql.Date(1,1,2025)
        assert c.gbp1d.referenceDate()==ql.Date(5,2,2016)
        assert abs(c.gbp1d.discount(ql.Date(6,2,2026))-exp(-0.025*ql.Actual365Fixed().yearFraction(ql.Date(5,2,2016),ql.Date(6,2,2026))))<1e-14
    finally:
        ql.Settings.instance().evaluationDate=original
