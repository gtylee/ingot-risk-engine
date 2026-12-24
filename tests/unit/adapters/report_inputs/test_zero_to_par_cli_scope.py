from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
import pytest

from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
from ingot.adapters.report_inputs.zero_to_par_cli import (
    _deferred_calibration_artifact, _requested_calibration_output_filenames,
    _todays_market_calibration_requested, _validate_zero_to_par_output_destination,
)


def test_zero_to_par_mixed_analytics_fail_before_report_preparation(tmp_path: Path):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ore = input_dir / "ore.xml"
    ore.write_text("""<ORE><Setup><Parameter name="inputPath">Input</Parameter></Setup>
<Analytics><Analytic type="zeroToParShift"><Parameter name="active">Y</Parameter></Analytic>
<Analytic type="npv"><Parameter name="active">Y</Parameter>
<Parameter name="outputFileName">npv.csv</Parameter></Analytic></Analytics></ORE>""")
    root = ET.parse(ore).getroot()

    dispatch = dispatch_ore_capability(ore, root=root)

    assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert dispatch.capability == "zero_to_par_shift"
    assert "only active analytic" in (dispatch.error or "")
    assert dispatch.prepared_result is None


def test_zero_to_par_dispatch_is_selected_only_when_active(tmp_path: Path):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ore = input_dir / "ore.xml"
    ore.write_text("""<ORE><Setup/>
<Analytics><Analytic type="zeroToParShift"><Parameter name="active">N</Parameter></Analytic>
</Analytics></ORE>""")
    root = ET.parse(ore).getroot()

    dispatch = dispatch_ore_capability(ore, root=root)

    assert dispatch.status is EngineCapabilityStatus.NOT_APPLICABLE


def test_zero_to_par_calibration_companion_flag_uses_native_default_and_curves_parameter():
    default = ET.fromstring("<ORE><Analytics/></ORE>")
    assert _todays_market_calibration_requested(default)
    default_artifact = _deferred_calibration_artifact(default)
    assert default_artifact is not None
    assert default_artifact["status"] == "DEFERRED"
    assert default_artifact["requested"] is True
    assert default_artifact["output_files"] == ()
    assert default_artifact["unavailable_native_outputs"] == (
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
    inactive_without_flag = ET.fromstring("""<ORE><Analytics><Analytic type="curves">
      <Parameter name="active">N</Parameter></Analytic></Analytics></ORE>""")
    assert _todays_market_calibration_requested(inactive_without_flag)
    explicit_n = ET.fromstring("""<ORE><Analytics><Analytic type="curves">
      <Parameter name="active">N</Parameter>
      <Parameter name="outputTodaysMarketCalibration">N</Parameter>
      </Analytic></Analytics></ORE>""")
    assert not _todays_market_calibration_requested(explicit_n)
    assert _deferred_calibration_artifact(explicit_n) is None
    explicit_y = ET.fromstring("""<ORE><Analytics><Analytic type="curves">
      <Parameter name="active">N</Parameter>
      <Parameter name="outputTodaysMarketCalibration">Y</Parameter>
      </Analytic></Analytics></ORE>""")
    assert _todays_market_calibration_requested(explicit_y)
    assert _deferred_calibration_artifact(explicit_y)["status"] == "DEFERRED"
    assert _requested_calibration_output_filenames(explicit_y) == (
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
    malformed = ET.fromstring("""<ORE><Analytics><Analytic type="curves">
      <Parameter name="outputTodaysMarketCalibration">sometimes</Parameter>
      </Analytic></Analytics></ORE>""")
    with pytest.raises(ValueError, match="unknown boolean"):
        _todays_market_calibration_requested(malformed)


@pytest.mark.parametrize("filename", [
    "todaysmarketcalibration.csv",
    "todaysmarketcalibration_cashflows.csv",
    "TodaysMarketCalibration.CSV",
    "TODAYSMARKETCALIBRATION_CASHFLOWS.CSV",
])
def test_zero_to_par_rejects_casefold_alias_of_requested_calibration_destinations(filename):
    outputs = ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
    with pytest.raises(ValueError, match="collides with a requested native calibration output"):
        _validate_zero_to_par_output_destination(filename, outputs)


def test_zero_to_par_destination_allows_other_names_and_explicit_native_opt_out():
    _validate_zero_to_par_output_destination(
        "parshifts.csv", ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"))
    _validate_zero_to_par_output_destination("todaysmarketcalibration.csv", ())
    with pytest.raises(ValueError, match="plain filename"):
        _validate_zero_to_par_output_destination("nested/parshifts.csv", ())
