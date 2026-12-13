
from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from hashlib import sha256
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_run_validation import UnsupportedRunConfiguration, validate_run_configuration
from ingot.adapters.ore_market_build import compile_source_cashflows
from ingot.pricing import price


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/minimal_eur_swap/Input"


def _run(tmp_path, edit_ore=None, edit_engines=None):
    folder = tmp_path / "Input"
    shutil.copytree(FIXTURE, folder)
    if edit_ore:
        path = folder / "ore.xml"
        tree = ET.parse(path)
        edit_ore(tree.getroot())
        tree.write(path)
    if edit_engines:
        path = folder / "pricingengine.xml"
        tree = ET.parse(path)
        edit_engines(tree.getroot())
        tree.write(path)
    return read_request(folder / "ore.xml")


def test_existing_engine_contract_is_accepted(tmp_path):
    assert _run(tmp_path).portfolio


def test_duplicate_setup_parameter_is_rejected(tmp_path):
    def edit(root):
        ET.SubElement(root.find("Setup"), "Parameter", name="asofDate").text = "2099-01-01"
    with pytest.raises(UnsupportedInputError, match="duplicate parameter"):
        _run(tmp_path, edit_ore=edit)


def test_changed_selected_pricing_engine_is_rejected(tmp_path):
    def edit(root):
        root.find("./Product[@type='Swap']/Engine").text = "AnotherSwapEngine"
    with pytest.raises(UnsupportedInputError, match="unsupported pricing engine"):
        _run(tmp_path, edit_engines=edit)


def test_missing_named_market_selector_uses_ore_default_fallback(tmp_path):
    def edit(root):
        root.find("./Markets/Parameter[@name='simulation']").text = "alternative"
    assert _run(tmp_path, edit_ore=edit).portfolio


def test_original_example51_run_settings_are_accepted_without_editing_source():
    original = NATIVE_ROOT / 'Examples/Legacy/Example_51/Input/ore.xml'
    if not original.is_file():
        pytest.skip("pinned original Example 51 checkout is unavailable")
    raw = original.read_bytes()
    assert sha256(raw).hexdigest() == "f658a50a81789f18c8f3578fee8e8c8732342aa1296aa74a1dfeca1e502f06ca"
    root = ET.fromstring(raw)
    validate_run_configuration(root, original.parent, original.parent.parent / "Output")
    assert sha256(original.read_bytes()).hexdigest() == sha256(raw).hexdigest()


def test_none_and_disable_observation_modes_preserve_supported_pricing(tmp_path):
    baseline = _run(tmp_path / "baseline")
    def with_none(root):
        root.find("./Setup/Parameter[@name='observationModel']").text = "None"
        ET.SubElement(root.find("./Markets"), "Parameter", name="sensitivity").text = "default"
    none = _run(tmp_path / "none", edit_ore=with_none)
    def with_disable(root):
        ET.SubElement(root.find("./Markets"), "Parameter", name="sensitivity").text = "default"
    disable = _run(tmp_path / "disable", edit_ore=with_disable)
    expected_flows = compile_source_cashflows(baseline)
    expected = price(baseline, expected_flows)
    for request in (none, disable):
        flows = compile_source_cashflows(request)
        assert flows == expected_flows
        assert price(request, flows) == expected


def test_active_unsupported_sensitivity_and_observer_still_reject(tmp_path):
    def active(root):
        ET.SubElement(root.find("./Markets"), "Parameter", name="sensitivity").text = "default"
        analytic = ET.SubElement(root.find("./Analytics"), "Analytic", type="sensitivity")
        ET.SubElement(analytic, "Parameter", name="active").text = "Y"
    with pytest.raises(UnsupportedInputError, match="active analytic"):
        _run(tmp_path / "active", edit_ore=active)
    def other_observer(root):
        root.find("./Setup/Parameter[@name='observationModel']").text = "Observer"
    with pytest.raises(UnsupportedInputError, match="observationModel"):
        _run(tmp_path / "observer", edit_ore=other_observer)
    def active_selector(root):
        ET.SubElement(root.find("./Markets"), "Parameter", name="sensitivity").text = "alternative"
    assert _run(tmp_path / "selector", edit_ore=active_selector).portfolio


@pytest.mark.parametrize("edit,match", [
    (lambda root: ET.SubElement(root.find("./Analytics/Analytic[@type='npv']"),
                                "Parameter", name="baseCurrency").__setattr__("text", "USD"),
     "duplicate parameter"),
    (lambda root: root.find("./Analytics/Analytic[@type='cashflow']/Parameter[@name='outputFileName']").__setattr__("text", "npv.csv"),
     "share destination"),
    (lambda root: root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").__setattr__("text", "../npv.csv"),
     "report destination"),
    (lambda root: ET.SubElement(root.find("./Analytics/Analytic[@type='npv']"),
                                "Parameter", name="newPricingOption").__setattr__("text", "Y"),
     "unrepresented active"),
    (lambda root: ET.SubElement(root.find("./Analytics/Analytic[@type='npv']"),
                                "Parameter", name="additionalResults").__setattr__("text", "Y"),
     "unrepresented active"),
    (lambda root: root.find("./Setup/Parameter[@name='outputPath']").__setattr__("text", "Input"),
     "outputPath"),
])
def test_run_configuration_fails_before_pricing(tmp_path, edit, match):
    with pytest.raises(UnsupportedInputError, match=match):
        _run(tmp_path, edit_ore=edit)


def _validate_market_risk_additional_results(tmp_path, flag: str, precision: str = "12"):
    root = ET.parse(FIXTURE / "ore.xml").getroot()
    npv = root.find("./Analytics/Analytic[@type='npv']")
    ET.SubElement(npv, "Parameter", name="additionalResults").text = flag or None
    ET.SubElement(npv, "Parameter", name="additionalResultsReportPrecision").text = precision
    sensitivity = ET.SubElement(root.find("./Analytics"), "Analytic", type="sensitivity")
    ET.SubElement(sensitivity, "Parameter", name="active").text = "Y"
    validate_run_configuration(
        root, FIXTURE, tmp_path / "Output", analytic_scope=frozenset({"npv"}))


@pytest.mark.parametrize("flag", ["", "YES", "TRUE", "1", "N", "FALSE", "0"])
def test_market_risk_npv_additional_results_uses_native_flag_parser(tmp_path, flag):
    _validate_market_risk_additional_results(tmp_path, flag)


@pytest.mark.parametrize("flag", ["maybe", "yes"])
def test_market_risk_npv_additional_results_rejects_native_invalid_flags(tmp_path, flag):
    with pytest.raises(UnsupportedRunConfiguration, match="npv/additionalResults"):
        _validate_market_risk_additional_results(tmp_path, flag)


@pytest.mark.parametrize("precision", ["-1", "1.5", "2147483648"])
def test_market_risk_npv_additional_results_rejects_native_invalid_precision(tmp_path, precision):
    with pytest.raises(UnsupportedRunConfiguration, match="additionalResultsReportPrecision"):
        _validate_market_risk_additional_results(tmp_path, "YES", precision)
