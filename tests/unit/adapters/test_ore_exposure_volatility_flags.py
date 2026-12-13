"""Native simulation-volatility selection must not silently become static."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_exposure_source import (
    ExposureSourceError, inspect_exposure_simulation_source,
)
from ingot.adapters.product_inputs.raw_capfloor import (
    read_capfloor_vol_decay, read_raw_usd_capfloor_case,
)
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.cli import main
from ingot.errors import UnsupportedInputError


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/ore_exposure_model"
ORIGINAL = NATIVE_ROOT / 'Examples'
FAMILIES = ("FxVolatilities", "CapFloorVolatilities")


def _set_flag(path: Path, family: str, value: str | None, *, duplicate=False):
    root = ET.parse(path)
    market = root.find("./Market")
    group = market.find(f"./{family}")
    if group is None:
        # The fixed-rate/FX fixture does not declare a cap/floor surface.
        # Add the relevant native group, with a deterministic decay recipe.
        group = ET.SubElement(market, family)
        ET.SubElement(group, "ReactionToTimeDecay").text = "ConstantVariance"
    for flag in group.findall("Simulate"):
        group.remove(flag)
    if value is not None:
        ET.SubElement(group, "Simulate").text = value
        if duplicate:
            ET.SubElement(group, "Simulate").text = value
    root.write(path, encoding="utf-8")


@pytest.fixture
def source(tmp_path):
    shutil.copytree(FIXTURES, tmp_path / "ore")
    simulation = tmp_path / "ore/Exposure/Input/simulation_lgm_fixed.xml"
    return simulation


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [None, "false", "N", "0"])
def test_static_or_native_default_flag_is_supported(source, family, value):
    _set_flag(source, family, value)
    resolved = inspect_exposure_simulation_source(source)
    resolved.require_supported_rates_fx_path_model()
    assert resolved.fx_volatility_decay == "ForwardVariance"
    model = load_ore_exposure_model(source.parent / "ore_measure_lgm_fixed.xml")
    assert model.model.cross_asset.factor_order == resolved.factor_order


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value,error", [
    ("true", "unsupported"),
    ("Y", "unsupported"),
    ("1", "unsupported"),
    ("not-a-bool", "invalid"),
    ("", "invalid"),
    ("False", "ambiguous"),
])
def test_unsupported_or_malformed_simulation_flag_fails_source_and_model(
    source, family, value, error,
):
    _set_flag(source, family, value, duplicate=error == "ambiguous")
    with pytest.raises(ExposureSourceError, match=f"{family}/Simulate"):
        inspect_exposure_simulation_source(source)
    with pytest.raises(UnsupportedInputError, match=f"{family}/Simulate") as exc:
        load_ore_exposure_model(source.parent / "ore_measure_lgm_fixed.xml")
    assert error in str(exc.value)


@pytest.mark.parametrize("case,family", [
    ("fx", "FxVolatilities"), ("capfloor", "CapFloorVolatilities"),
])
@pytest.mark.skipif(not (ORIGINAL / "Exposure/Input/simulation.xml").is_file(),
                    reason="pinned original ORE source unavailable")
def test_original_ore_cli_rejects_changed_simulated_volatility_before_publication(
    tmp_path, capsys, case, family,
):
    examples = tmp_path / "Examples"
    shutil.copytree(ORIGINAL / "Input", examples / "Input")
    input_dir = examples / "Exposure/Input"
    shutil.copytree(ORIGINAL / "Exposure/Input", input_dir)
    ore_xml = input_dir / f"ore_{case}.xml"
    # Isolate the volatility rejection from the stock effective-calendar guard.
    config = ET.parse(ore_xml)
    setup = config.find("./Setup")
    setup.remove(setup.find("./Parameter[@name='calendarAdjustment']"))
    config.write(ore_xml)
    simulation = input_dir / "simulation.xml"
    assert ET.parse(simulation).findtext(f"./Market/{family}/Simulate") == "false"
    assert inspect_exposure_simulation_source(simulation).fx_volatility_decay == "ConstantVariance"
    _set_flag(simulation, family, "true")

    assert main([str(ore_xml)]) == 255
    assert f"{family}/Simulate=true is unsupported" in capsys.readouterr().out
    assert not (examples / f"Exposure/Output/{case}/xva.csv").exists()
    assert not (examples / f"Exposure/Output/{case}/rawcube.csv").exists()
    if case == "capfloor":
        contract = read_raw_usd_capfloor_case(ore_xml)
        # The supplied-path cap/floor diagnostic has its own source entry.
        with pytest.raises(ExposureSourceError, match="CapFloorVolatilities/Simulate"):
            read_capfloor_vol_decay(contract)
