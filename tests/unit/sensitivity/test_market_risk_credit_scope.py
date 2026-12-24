"""Original raw CDS portfolio and native economic node-risk evidence."""
from datetime import date
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    credit_curve_from_averages, read_credit_risk_source,
)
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


def test_config_inventory_can_bind_distinct_sensitivity_engine_without_contract_pricing(entrypoint):
    sensitivity_engine = entrypoint.parent / "pricingengine_sensitivity.xml"
    shutil.copyfile(entrypoint.parent / "pricingengine.xml", sensitivity_engine)
    tree = ET.parse(entrypoint)
    parameter = tree.getroot().find(
        "./Analytics/Analytic[@type='sensitivity']/Parameter[@name='pricingEnginesFile']")
    if parameter is None:
        parameter = ET.SubElement(
            tree.getroot().find("./Analytics/Analytic[@type='sensitivity']"),
            "Parameter", {"name": "pricingEnginesFile"})
    parameter.text = sensitivity_engine.name
    tree.write(entrypoint)

    with pytest.raises(UnsupportedInputError, match="engine differs"):
        read_credit_risk_source(entrypoint, require_contracts=False)
    configured = read_credit_risk_source(
        entrypoint, require_contracts=False, allow_separate_sensitivity_engine=True)
    assert configured.paths["sensitivityPricingEnginesFile"] == sensitivity_engine.resolve()
    assert any(name == "sensitivityPricingEnginesFile" and digest
               for name, digest in configured.source_sha256)

    with pytest.raises(UnsupportedInputError, match="engine differs"):
        read_credit_risk_source(
            entrypoint, require_contracts=True, allow_separate_sensitivity_engine=True)


def test_average_hazard_curve_is_loglinear_not_probability_linear():
    asof=date(2025,1,1)
    dates=tuple(map(ql.Date.from_date,(asof,date(2026,1,1),date(2027,1,1))))
    curve=credit_curve_from_averages(asof,dates,ql.Actual365Fixed(),(.01,.02))
    from math import exp
    assert curve.survivalProbability(dates[1])==pytest.approx(exp(-.01))
    assert curve.survivalProbability(dates[2])==pytest.approx(exp(-.04))
    assert curve.survivalProbability(1.5)==pytest.approx(exp(-.025))


def test_source_coupled_credit_par_preserves_discount_and_index_dependencies(entrypoint):
    from ingot.adapters.risk_inputs.ore_market_risk_credit_par import build_market_risk_credit_par

    from dataclasses import replace
    from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import reprice_market_risk_rates_fx_scope

    rates=reprice_market_risk_rates_fx_scope(entrypoint)
    credit=reprice_market_risk_credit_scope(entrypoint)
    result = build_market_risk_credit_par(entrypoint,rates=rates,credit=credit)
    assert len(result.raw_keys) == len(result.par_keys) == len(rates.jacobian.raw_keys)+33
    assert result.condition < 1e4
    hashes=dict(rates.source_sha256)
    hashes["portfolio_file"]="0"*64
    stale=replace(rates,source_sha256=tuple(sorted(hashes.items())))
    with pytest.raises(UnsupportedInputError,match="rate-source hashes differ"):
        build_market_risk_credit_par(entrypoint,rates=stale,credit=credit)
    assert result.maximum_linear_residual < 1e-9
    assert dict(result.credit_discount_dependencies) == {"CPTY_1":"USD","CPTY_2":"USD","CPTY_3":"USD"}
    labels = {f"{s.label.ore_type}/{s.label.name}/{s.key.coordinate_value('pillar') or s.key.coordinate_value('tenor')}": s.key
              for s in result.shifts}
    for trade, count in (("CDS", 13), ("INDEX_CDS", 72)):
        assert sum(abs(v) > 1e-6 for v in result.par_delta_pnl[trade].values()) == count
    index=result.par_delta_pnl["INDEX_CDS"]
    assert index[labels["SurvivalProbability/CPTY_1/10Y"]] == pytest.approx(88.53, abs=.005)
    assert index[labels["SurvivalProbability/CPTY_2/12Y"]] == pytest.approx(15.10, abs=.005)
    assert index[labels["DiscountCurve/USD/10Y"]] == pytest.approx(.21, abs=.005)
    assert index[labels["IndexCurve/EUR-EURIBOR-3M/10Y"]] == pytest.approx(.20, abs=.005)
    assert result.par_rates[labels["SurvivalProbability/CPTY_1/10Y"]] == pytest.approx(.006016732735, abs=5e-13)
