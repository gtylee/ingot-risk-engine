"""Raw MarketRisk swaption and source strike-spread sensitivity regression."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_EXAMPLES, RECORDED_EXAMPLES
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.market_risk_swaption_volatility import build_market_risk_swaption_volatility
from ingot.adapters.risk_inputs.market_risk_swaptions import (
    _selected_sensitivity_template, _valid_swaption_engine_row, reprice_market_risk_swaptions,
)
from ingot.sensitivity.types import UnsupportedSensitivityError

SOURCE = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
REFERENCE = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi"


def label(shift):
    key = shift.key
    if key.kind == "SWAPTION_VOLATILITY":
        suffix = "/".join(key.coordinate_value(c) for c in ("expiry", "term", "strike"))
    elif key.kind == "FX_SPOT":
        suffix = "spot"
    else:
        suffix = key.coordinate_value("pillar") or key.coordinate_value("tenor")
    return f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}/{suffix}"


def _engine_row(template):
    parameter = (f'<EngineParameters><Parameter name="SensitivityTemplate">{template}'
                 '</Parameter></EngineParameters>' if template is not None else '<EngineParameters/>')
    return ET.fromstring(
        '<Product type="EuropeanSwaption"><Model>BlackBachelier</Model>'
        '<ModelParameters/><Engine>BlackBachelierSwaptionEngine</Engine>'
        f'{parameter}</Product>')


def test_xml_compatibility_uses_top_level_template_and_direct_api_keeps_local_selector():
    top_level = _engine_row("IR_Analytical")
    local = _engine_row("SwaptionOnly")

    assert _selected_sensitivity_template(
        top_level, local, ore_xml_compatibility=True) == "IR_Analytical"
    assert _selected_sensitivity_template(
        top_level, local, ore_xml_compatibility=False) == "SwaptionOnly"
    assert _selected_sensitivity_template(
        top_level, _engine_row("IR_Analytical"), ore_xml_compatibility=True) == "IR_Analytical"

    missing_top_level = _engine_row(None)
    empty_top_level = _engine_row(" ")
    assert _selected_sensitivity_template(
        missing_top_level, local, ore_xml_compatibility=True) == ""
    assert _selected_sensitivity_template(
        empty_top_level, local, ore_xml_compatibility=True) == ""
    assert _valid_swaption_engine_row(missing_top_level, template_required=False)
    assert _valid_swaption_engine_row(empty_top_level, template_required=False)
    assert not _valid_swaption_engine_row(missing_top_level, template_required=True)
    assert _selected_sensitivity_template(
        missing_top_level, local, ore_xml_compatibility=False) == "SwaptionOnly"
    with pytest.raises(UnsupportedSensitivityError, match="unambiguous"):
        _selected_sensitivity_template(
            missing_top_level, _engine_row(" "), ore_xml_compatibility=False)


def test_default_swaption_template_uses_only_unkeyed_volatility_shifts():
    from ingot.adapters.risk_inputs.market_risk_swaption_volatility import _typed_value

    row = ET.fromstring(
        '<SwaptionVolatility>'
        '<ShiftType>Absolute</ShiftType><ShiftType key="SwaptionOnly">Relative</ShiftType>'
        '<ShiftSize>0.0001</ShiftSize><ShiftSize key="SwaptionOnly">0.005</ShiftSize>'
        '<ShiftScheme>Forward</ShiftScheme><ShiftScheme key="SwaptionOnly">Central</ShiftScheme>'
        '</SwaptionVolatility>')
    assert _typed_value(row, "ShiftType", "") == "absolute"
    assert _typed_value(row, "ShiftSize", "") == "0.0001"
    assert _typed_value(row, "ShiftScheme", "") == "forward"
    assert _typed_value(row, "ShiftType", "SwaptionOnly") == "relative"
    assert _typed_value(row, "ShiftSize", "SwaptionOnly") == "0.005"
    assert _typed_value(row, "ShiftScheme", "SwaptionOnly") == "central"
    keyed_only = ET.fromstring(
        '<SwaptionVolatility><ShiftType key="SwaptionOnly">Relative</ShiftType>'
        '<ShiftSize key="SwaptionOnly">0.005</ShiftSize>'
        '<ShiftScheme key="SwaptionOnly">Central</ShiftScheme></SwaptionVolatility>')
    with pytest.raises(UnsupportedSensitivityError, match="ambiguous"):
        _typed_value(keyed_only, "ShiftType", "")
    empty_key = ET.fromstring(
        '<SwaptionVolatility><ShiftType>Absolute</ShiftType>'
        '<ShiftType key="">Relative</ShiftType><ShiftSize>0.0001</ShiftSize>'
        '<ShiftSize key="">0.005</ShiftSize><ShiftScheme>Forward</ShiftScheme>'
        '<ShiftScheme key="">Central</ShiftScheme></SwaptionVolatility>')
    with pytest.raises(UnsupportedSensitivityError, match="ambiguous"):
        _typed_value(empty_key, "ShiftType", "")


def test_xml_compatibility_has_a_separate_internal_entrypoint(monkeypatch):
    import ingot.adapters.risk_inputs.market_risk_swaptions as adapter

    selected = []
    monkeypatch.setattr(adapter, "_reprice_market_risk_swaptions",
        lambda ore_xml, *, aligned, trade_ids, ore_xml_compatibility:
            selected.append(ore_xml_compatibility) or ore_xml_compatibility)
    path = Path("fixture.xml")

    assert adapter.reprice_market_risk_swaptions(path) is False
    assert adapter._reprice_market_risk_swaptions_from_ore_xml(path) is True
    assert selected == [False, True]


@pytest.mark.parametrize("model,engine", [
    ("Black", "BlackBachelierSwaptionEngine"),
    ("BlackBachelier", "UnsupportedSwaptionEngine"),
])
def test_xml_compatibility_keeps_swaption_engine_guard(model, engine):
    row = _engine_row("IR_Analytical")
    row.find("Model").text = model
    row.find("Engine").text = engine
    assert not _valid_swaption_engine_row(row, template_required=True)


def actual_rows(valuation):
    trade = valuation.trades[0]
    labels = {shift.key: label(shift) for shift in valuation.shifts}
    rows = {(label(f.shift), ""): (f.delta_pnl, f.gamma_pnl)
            for f in trade.repricing.factors}
    rows.update({tuple(sorted(labels[k] for k in c.factors)): (0., c.cross_gamma_pnl)
                 for c in trade.repricing.crosses})
    scenarios = {(tuple(sorted(labels[k] for k in s.factors)), s.direction): s.npv
                 for s in trade.repricing.scenarios}
    return rows, scenarios, {labels[k]: v for k, v in trade.par_delta_pnl.items()}


def compare_rows(valuation, directory, *, par=False):
    trade = valuation.trades[0]
    actual, scenarios, par_deltas = actual_rows(valuation)
    with (directory / "sensitivity.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
    assert len(rows) == 37
    for row in rows:
        key = tuple(sorted((row["Factor_1"], row["Factor_2"]))) if row["Factor_2"] else (row["Factor_1"], "")
        delta, gamma = actual[key]
        assert delta == pytest.approx(float(row["Delta"]), rel=0, abs=.00501)
        assert gamma == pytest.approx(float(row["Gamma"]), rel=0, abs=.00501)
        assert trade.repricing.base_npv == pytest.approx(float(row["Base NPV"]), rel=0, abs=.00501)
    with (directory / "scenario.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
    assert len(rows) >= 622
    for row in rows:
        key = tuple(sorted(row["Factor"].split(":")))
        direction = {"Up": "up", "Down": "down", "Cross": "joint_up"}[row["Up/Down"]]
        assert scenarios[key, direction] == pytest.approx(float(row["Scenario NPV"]), rel=0, abs=.00501)
    if par:
        with (directory / "parsensitivity.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
        assert len(rows) == 29
        for row in rows:
            assert par_deltas[row["Factor_1"]] == pytest.approx(float(row["Delta"]), rel=0, abs=.00501)
        with (directory / "npv.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["#TradeId"] == trade.trade_id]
        assert len(rows) == 1
        assert valuation.pricing_npvs[trade.trade_id] == pytest.approx(float(rows[0]["NPV(Base)"]), rel=0, abs=1e-6)


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE inputs unavailable")
def test_swaption_matrix_relative_hats_on_distinct_simulation_grid():
    scope = build_market_risk_rates_fx_scope(SOURCE)
    vol = build_market_risk_swaption_volatility(scope, "EUR", "IR_Analytical")
    assert vol.simulation_expiries == ("6M", "1Y", "2Y", "3Y", "5Y", "10Y", "12Y", "15Y", "20Y")
    assert len(vol.shifts) == 12 and not vol.native_shift_size_available
    assert all(s.kind == "relative" and s.scheme == "forward" and s.size == .01 for s in vol.shifts)
    key = vol.shifts[-1].key
    nodes = dict(vol.base_nodes)
    nodes[key] *= 1.01
    expiry = vol.source_surface.optionDateFromTenor(ql.Period("10Y"))
    term = ql.Period("10Y")
    base = vol.volatility(expiry, term, 0., vol.base_nodes)
    up = vol.volatility(expiry, term, 0., nodes)
    assert up == pytest.approx(base * 1.01, abs=1e-14)
    expiry = vol.source_surface.optionDateFromTenor(ql.Period("5Y"))
    assert vol.volatility(expiry, term, 0., nodes) == pytest.approx(
        vol.volatility(expiry, term, 0., vol.base_nodes), abs=1e-14)
    with pytest.raises(UnsupportedSensitivityError, match="missing|currency"):
        build_market_risk_swaption_volatility(scope, "CAD", "IR_Analytical")


@pytest.mark.skipif(not SOURCE.is_file(), reason="original ORE inputs unavailable")
@pytest.mark.parametrize("entrypoint", ("ore_sensismile_atm.xml", "ore_sensismile_surface.xml"))
def test_option_only_market_risk_builds_zero_rate_state_and_swaption_strike_factors(entrypoint):
    from tests.fixtures.test_source_roots import PYTHONORE_EXAMPLES
    from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import reprice_market_risk_rates_fx_scope
    from ingot.adapters.risk_inputs.market_risk_swaptions import reprice_market_risk_swaptions

    path = PYTHONORE_EXAMPLES / "MarketRisk/Input" / entrypoint
    aligned = reprice_market_risk_rates_fx_scope(path)
    assert not aligned.trades
    assert aligned.jacobian is None
    assert len(aligned.base_nodes) == 46
    swaption = reprice_market_risk_swaptions(path, aligned=aligned)
    factors = [shift for shift in swaption.shifts if shift.key.kind == "SWAPTION_VOLATILITY"]
    expected = 12 if entrypoint.endswith("atm.xml") else 60
    assert len(factors) == expected
    assert swaption.pricing_npvs["Swaption_CALL"] > 0
    if expected == 60:
        assert [shift.label.index for shift in factors[:15]] == list(range(0, 15))
        assert next(shift for shift in factors if shift.label.index == 11).key.coordinate_value("strike") == "-0.01"
        assert next(shift for shift in factors if shift.label.index == 12).key.coordinate_value("strike") == "ATM"
    else:
        trade = swaption.trades[0]
        assert trade.repricing.base_npv == pytest.approx(417384.56, abs=0.00501)
        atm = next(f for f in trade.repricing.factors
            if f.shift.key.kind == "SWAPTION_VOLATILITY"
            and f.shift.key.coordinate_value("expiry") == "1Y"
            and f.shift.key.coordinate_value("term") == "10Y")
        assert atm.delta_pnl == pytest.approx(5245.67, abs=0.00501)
        assert atm.gamma_pnl == pytest.approx(2.81, abs=0.00501)


@pytest.mark.skipif(not SOURCE.is_file() or not (REFERENCE / "sensitivity.csv").is_file(),
                    reason="original ORE input/reference unavailable")
def test_original_short_european_swaption_native_sensitivity_and_scenarios():
    valuation = reprice_market_risk_swaptions(SOURCE)
    assert len(valuation.trades) == 1
    assert len(valuation.shifts) == 125
    assert len(valuation.reported_shift_overrides) == 12
    assert all(v == 0 for v in valuation.reported_shift_overrides.values())
    assert valuation.pricing_npvs["SWAPTION"] == pytest.approx(-3090531.675961, rel=0, abs=1e-6)
    compare_rows(valuation, REFERENCE)


@pytest.mark.skipif(not (PYTHONORE_EXAMPLES / "MarketRisk/Input/ore_sensismile_surface.xml").is_file(),
                    reason="pinned public SensiSmile source unavailable")
def test_sensismile_uses_configured_cms_smile_center_and_native_cube_clocks():
    source = PYTHONORE_EXAMPLES / "MarketRisk/Input/ore_sensismile_surface.xml"
    valuation = reprice_market_risk_swaptions(source)
    trade = valuation.trades[0]
    assert valuation.pricing_npvs["Swaption_CALL"] == pytest.approx(
        418059.295912, rel=0, abs=1e-6)
    assert trade.repricing.base_npv == pytest.approx(417384.56, rel=0, abs=0.00501)
    key = next(f for f in trade.repricing.factors
        if f.shift.key.kind == "SWAPTION_VOLATILITY"
        and f.shift.key.coordinate_value("expiry") == "1Y"
        and f.shift.key.coordinate_value("term") == "10Y"
        and f.shift.key.coordinate_value("strike") == "-0.01")
    assert key.delta_pnl == pytest.approx(1287.391494, rel=0, abs=1e-6)
    assert key.gamma_pnl == pytest.approx(0.169540, rel=0, abs=1e-6)
