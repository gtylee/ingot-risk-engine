from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import UnsupportedInputError, read_request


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


def test_unrepresented_market_selector_is_rejected(tmp_path):
    def edit(root):
        root.find("./Markets/Parameter[@name='simulation']").text = "alternative"
    with pytest.raises(UnsupportedInputError, match="market selector"):
        _run(tmp_path, edit_ore=edit)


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
    (lambda root: root.find("./Setup/Parameter[@name='outputPath']").__setattr__("text", "Input"),
     "outputPath"),
])
def test_run_configuration_fails_before_pricing(tmp_path, edit, match):
    with pytest.raises(UnsupportedInputError, match=match):
        _run(tmp_path, edit_ore=edit)
