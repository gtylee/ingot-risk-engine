"""Original raw CDS portfolio and native economic node-risk evidence."""
from datetime import date
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_source import credit_curve_from_averages
from ingot.adapters.risk_inputs.ore_market_risk_credit import reprice_market_risk_credit_scope
from ingot.errors import UnsupportedInputError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


@pytest.fixture
def entrypoint(tmp_path):
    examples = tmp_path / "Examples"
    shutil.copytree(FIXTURES / "ore_mpor_predecessor/Examples/Input", examples / "Input")
    folder = examples / "MarketRisk/Input"
    shutil.copytree(FIXTURES / "ore_market_risk_credit", folder)
    return folder / "ore_sensi.xml"


def test_source_cds_and_index_basket_native_node_risk(entrypoint):
    values = {value.pricing.trade_ids[0]: value
              for value in reprice_market_risk_credit_scope(entrypoint)}
    assert set(values) == {"CDS", "INDEX_CDS"}
    # Separate pinned native selective run of the unchanged source trades.
    assert values["CDS"].ordinary_npv == pytest.approx(-7687.966303, abs=1e-6)
    assert values["INDEX_CDS"].ordinary_npv == pytest.approx(9.556999, abs=1e-6)
    assert values["CDS"].pricing.result.base_npv == pytest.approx(-7681.64, abs=.005)
    assert values["INDEX_CDS"].pricing.result.base_npv == pytest.approx(9.62, abs=.005)
    assert all(v.par_gap for v in values.values())
    factors = values["INDEX_CDS"].pricing.result.factors
    credit = {(f.shift.key.qualifier, f.shift.key.coordinate_value("pillar")): f
              for f in factors if f.shift.key.kind == "SURVIVAL_PROBABILITY"}
    assert len(credit) == 33
    for name in ("CPTY_1","CPTY_2","CPTY_3"):
        assert credit[name,"10Y"].delta_pnl == pytest.approx(47.81, abs=.005)
        assert credit[name,"10Y"].gamma_pnl == pytest.approx(-.04, abs=.005)
        assert credit[name,"12Y"].delta_pnl == pytest.approx(7.58, abs=.005)
        assert credit[name,"20Y"].delta_pnl == pytest.approx(0., abs=1e-12)
    for trade, expected_count in (("CDS",23),("INDEX_CDS",46)):
        result = values[trade].pricing.result
        material = sum(max(abs(f.delta_pnl),abs(f.gamma_pnl or 0)) > 1e-6 for f in result.factors)
        material += sum(abs(c.cross_gamma_pnl) > 1e-6 for c in result.crosses)
        assert material == expected_count


def test_credit_basket_requires_underlying_engine(entrypoint):
    path=entrypoint.parent/"pricingengine.xml"
    tree=ET.parse(path)
    tree.getroot().find("Product[@type='IndexCreditDefaultSwap']/EngineParameters/Parameter[@name='Curve']").text="Index"
    tree.write(path)
    with pytest.raises(UnsupportedInputError,match="Underlying"):
        reprice_market_risk_credit_scope(entrypoint)


def test_average_hazard_curve_is_loglinear_not_probability_linear():
    asof=date(2025,1,1)
    dates=tuple(map(ql.Date.from_date,(asof,date(2026,1,1),date(2027,1,1))))
    curve=credit_curve_from_averages(asof,dates,ql.Actual365Fixed(),(.01,.02))
    from math import exp
    assert curve.survivalProbability(dates[1])==pytest.approx(exp(-.01))
    assert curve.survivalProbability(dates[2])==pytest.approx(exp(-.04))
    assert curve.survivalProbability(1.5)==pytest.approx(exp(-.025))
