"""Opt-in real-source unsupported convention mutations must fail closed."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import build_observation_exercise_exposure
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_exercise_ordinary import build_pricing_market_exercise_reports


@pytest.mark.skipif(os.environ.get("INGOT_EXERCISE_CLI") != "1",
                    reason="set INGOT_EXERCISE_CLI=1 for the raw-source convention mutation gate")
@pytest.mark.parametrize("kind,expected",[
    ("index","explicit IborIndex overrides"),
    ("trades","useAtParCouponsTrades=N"),
    ("curves","useAtParCouponsCurves=N"),
])
def test_altered_exercise_source_cannot_report_default_pricing(tmp_path, kind, expected):
    examples = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))
    if not (examples / "Exposure/Input/ore_swaption.xml").exists():
        pytest.skip("raw ORE source unavailable")
    target = tmp_path / "Examples"
    shutil.copytree(examples / "Input", target / "Input")
    shutil.copytree(examples / "Exposure/Input", target / "Exposure/Input")
    entrypoint = target / "Exposure/Input/ore_swaption.xml"
    root = ET.parse(entrypoint)
    setup = root.find("Setup")
    if kind == "index":
        folder = target / "Exposure/Input"
        source = (folder / setup.findtext("Parameter[@name='conventionsFile']")).resolve()
        conventions = ET.parse(source)
        conventions.getroot().append(ET.fromstring(
            "<IborIndex><Id>EUR-EURIBOR-3M</Id><FixingCalendar>TARGET</FixingCalendar>"
            "<DayCounter>A365F</DayCounter><SettlementDays>0</SettlementDays>"
            "<BusinessDayConvention>MF</BusinessDayConvention><EndOfMonth>true</EndOfMonth>"
            "</IborIndex>"))
        conventions.write(source)
    else:
        name = "useAtParCouponsTrades" if kind == "trades" else "useAtParCouponsCurves"
        value = setup.find(f"Parameter[@name='{name}']")
        if value is None:
            value = ET.SubElement(setup,"Parameter",name=name)
        value.text = "N"
        root.write(entrypoint)
    # Both entrypoints must reject rather than publish default-convention values.
    with pytest.raises(ValueError, match=expected):
        build_observation_exercise_exposure(entrypoint, path_count=4)
    assembly = assemble_exposure_market(entrypoint,include_simulation_index_curves=True)
    with pytest.raises(ValueError,match=expected):
        build_pricing_market_exercise_reports(assembly)
    assert not (target / "Exposure/Output").exists()
