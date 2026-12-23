from __future__ import annotations

from tests.fixtures.test_source_roots import PYTHONORE_ROOT

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.minimal_setup_market import build_minimal_setup_run_market_context
from ingot.adapters.minimal_setup_request import resolve_minimal_setup_request


SOURCE_CASE = PYTHONORE_ROOT / 'Examples/MinimalSetup'
SOURCE_EXAMPLES = SOURCE_CASE.parent


def _copy_case(destination: Path) -> Path:
    examples = destination / "Examples"
    shutil.copytree(SOURCE_CASE, examples / "MinimalSetup")
    shutil.copytree(SOURCE_EXAMPLES / "Input", examples / "Input")
    return examples / "MinimalSetup"


def _request(case: Path):
    source_input = case / "Input"
    return resolve_minimal_setup_request(
        source_input / "ore.xml", working_directory=case)


def test_run_context_builds_each_selected_role_once_with_identical_curve_economics():
    request = _request(SOURCE_CASE)
    role_names = ("pricing", "lgmcalibration", "fxcalibration", "simulation")
    context = build_minimal_setup_run_market_context(request, role_names=role_names)
    context.validate(request)

    assert tuple(context.roles) == role_names
    reference = context.role("pricing")
    for role_name in role_names:
        role = context.role(role_name)
        assert role.role_signature[0] == role_name
        assert role.eur.market.discount_curves["EUR"].nodes() == (
            reference.eur.market.discount_curves["EUR"].nodes())
        assert role.eur.market.forwarding_curves["EUR-EURIBOR-6M"].nodes() == (
            reference.eur.market.forwarding_curves["EUR-EURIBOR-6M"].nodes())
        assert role.eur.market.discount_curves["GBP"].nodes() == (
            reference.eur.market.discount_curves["GBP"].nodes())
        assert role.eur.market.forwarding_curves["GBP-LIBOR-6M"].nodes() == (
            reference.eur.market.forwarding_curves["GBP-LIBOR-6M"].nodes())
        assert dict(role.eur.source_hashes) == dict(role.gbp_fx.source_hashes)


def test_run_context_preserves_an_alternate_selected_market_role(tmp_path):
    case = _copy_case(tmp_path)
    market_path = case / "Input" / "todaysmarket.xml"
    market = ET.parse(market_path)
    root = market.getroot()
    default = root.find("./Configuration[@id='default']")
    assert default is not None
    alternate = deepcopy(default)
    alternate.set("id", "calibration_alias")
    root.append(alternate)
    market.write(market_path, encoding="utf-8", xml_declaration=True)

    ore_path = case / "Input" / "ore.xml"
    ore = ET.parse(ore_path)
    selector = ore.find("./Markets/Parameter[@name='lgmcalibration']")
    assert selector is not None
    selector.text = "calibration_alias"
    ore.write(ore_path, encoding="utf-8", xml_declaration=True)

    request = _request(case)
    context = build_minimal_setup_run_market_context(
        request, role_names=("pricing", "lgmcalibration", "simulation"))
    context.validate(request)
    assert context.role("pricing").eur.resolved_configuration == "default"
    assert context.role("lgmcalibration").eur.resolved_configuration == "calibration_alias"
    assert context.role("pricing").role_signature != context.role("lgmcalibration").role_signature
    assert context.role("pricing").eur.market.discount_curves["EUR"].nodes() == (
        context.role("lgmcalibration").eur.market.discount_curves["EUR"].nodes())


def test_joint_scenario_rejects_distinct_selected_simulation_market(tmp_path):
    case = _copy_case(tmp_path)
    market_path = case / "Input" / "todaysmarket.xml"
    market = ET.parse(market_path)
    root = market.getroot()
    simulation = deepcopy(root.find("./Configuration[@id='default']"))
    assert simulation is not None
    simulation.set("id", "simulation_alias")
    default_curves = ET.SubElement(simulation, "DefaultCurvesId")
    default_curves.text = "simulation_credit"
    root.append(simulation)

    credit = deepcopy(root.find("./DefaultCurves[@id='default']"))
    assert credit is not None
    credit.set("id", "simulation_credit")
    cpty_b = credit.find("./DefaultCurve[@name='CPTY_B']")
    assert cpty_b is not None
    cpty_b.text = "Default/EUR/BANK_SR_EUR"
    root.append(credit)
    market.write(market_path, encoding="utf-8", xml_declaration=True)

    ore_path = case / "Input" / "ore.xml"
    ore = ET.parse(ore_path)
    selector = ore.find("./Markets/Parameter[@name='simulation']")
    assert selector is not None
    selector.text = "simulation_alias"
    ore.write(ore_path, encoding="utf-8", xml_declaration=True)

    with pytest.raises(ValueError, match="equivalent market"):
        _request(case)


def test_run_context_uses_renamed_zero_convention_and_keeps_source_binding(tmp_path):
    case = _copy_case(tmp_path)
    config_path = case / "Input" / "curveconfig.xml"
    config_path.write_bytes(config_path.read_bytes().replace(
        b"EUR-ZERO-CONVENTIONS-TENOR-BASED", b"EUR-ZERO-CONTEXT-RENAMED"))
    conventions_path = case / "Input" / "conventions.xml"
    conventions_path.write_bytes(conventions_path.read_bytes().replace(
        b"EUR-ZERO-CONVENTIONS-TENOR-BASED", b"EUR-ZERO-CONTEXT-RENAMED"))

    request = _request(case)
    context = build_minimal_setup_run_market_context(
        request, role_names=("pricing", "lgmcalibration"))
    context.validate(request)
    eur = context.role("pricing").eur
    assert max(abs(error) for _, error in eur.quote_residuals) < 1e-10
    asof = ql.Date(5, ql.February, 2016)
    spot = ql.TARGET().advance(asof, 2, ql.Days, ql.Following)
    maturity = ql.TARGET().advance(spot, ql.Period(1, ql.Years), ql.Following, False)
    accrual = ql.Actual360().yearFraction(asof, maturity)
    assert eur.market.discount_curves["EUR"].nodes()[-1][1] == pytest.approx(
        1.0 / (1.0 + 0.020 * accrual), abs=1e-14)


def test_selected_market_data_file_price_mutation_changes_live_curve(tmp_path):
    """A freshly resolved referenced quote file must drive the selected market."""
    case = _copy_case(tmp_path)
    request = _request(case)
    before = build_minimal_setup_run_market_context(
        request, role_names=("pricing",))
    source = request.files["market_20160205_flat.txt"]
    original = source.read_text()
    assert "ZERO/RATE/EUR/EUR1D/A360/1Y 0.020" in original
    source.write_text(original.replace(
        "ZERO/RATE/EUR/EUR1D/A360/1Y 0.020",
        "ZERO/RATE/EUR/EUR1D/A360/1Y 0.021", 1))

    changed_request = _request(case)
    after = build_minimal_setup_run_market_context(
        changed_request, role_names=("pricing",))
    before_nodes = before.role("pricing").eur.market.discount_curves["EUR"].nodes()
    after_nodes = after.role("pricing").eur.market.discount_curves["EUR"].nodes()
    assert before_nodes != after_nodes
    assert before_nodes[-1][1] != after_nodes[-1][1]


def test_run_context_rejects_changed_source_bytes(tmp_path):
    case = _copy_case(tmp_path)
    request = _request(case)
    context = build_minimal_setup_run_market_context(
        request, role_names=("pricing", "lgmcalibration"))
    market_path = case / "Input" / "market_20160205_flat.txt"
    market_path.write_bytes(market_path.read_bytes().replace(
        b"EUR1D/A360/1Y 0.020", b"EUR1D/A360/1Y 0.021"))
    with pytest.raises(ValueError, match="source changed"):
        context.validate(request)


def test_run_context_rejects_market_closure_from_different_source_hashes():
    request = _request(SOURCE_CASE)
    context = build_minimal_setup_run_market_context(
        request, role_names=("pricing", "lgmcalibration"))
    source = dict(context.source_sha256)
    source["todaysmarket.xml"] = "0" * 64

    with pytest.raises(ValueError, match="context is incomplete"):
        replace(context, source_sha256=tuple(source.items()))
