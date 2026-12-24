from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ingot.adapters.original_cli_reports import OriginalCliReportBundle
from ingot.adapters.report_inputs.par_stress_conversion_cli import (
    _calibration_native_outputs, _require_empty_portfolio, _simulation_curve_source,
    _solver_accuracy, _validate_result_name,
)
from ingot.adapters.report_inputs.par_stress_conversion_source_contract import _NATIVE_DEFAULT_ACCURACY
from ingot.cli import _plan_ordinary_publication
from ingot.engine import EngineCapabilityDispatch, EngineCapabilityStatus


def _simulation_xml(*, base="EUR", currency="EUR", index="EUR-ESTER", interpolation="LogLinear",
                    extrapolation="FlatZero", tenors="1D,1Y", curve=""):
    curve_attribute = "" if curve is None else f" curve='{curve}'"
    return ("<Simulation><Market>"
            f"<BaseCurrency>{base}</BaseCurrency><Currencies><Currency>{currency}</Currency></Currencies>"
            f"<YieldCurves><Configuration{curve_attribute}><Tenors>{tenors}</Tenors>"
            f"<Interpolation>{interpolation}</Interpolation><Extrapolation>{extrapolation}</Extrapolation>"
            f"</Configuration></YieldCurves><Indices><Index>{index}</Index></Indices>"
            "</Market></Simulation>")


def _bundle(source, *, deferred):
    return OriginalCliReportBundle(
        "par_stress_conversion", source.resolve(), "a" * 64,
        ("parStressConversion",), {"results.xml": "<StressTesting/>\n"}, False,
        "empty book test", tuple({
            "name": f"native_{index}", "analytic": "parStressConversion",
            "requested": True, "status": "DEFERRED", "output_files": (),
            "unavailable_native_outputs": names,
        } for index, names in enumerate(deferred)),
    )


def test_explicit_empty_portfolio_contract(tmp_path):
    portfolio = tmp_path / "portfolio.xml"
    portfolio.write_text("<Portfolio/>\n", encoding="utf-8")
    _require_empty_portfolio(portfolio)
    portfolio.write_text("<Portfolio><Trade id='not-empty'/></Portfolio>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="explicitly empty Portfolio"):
        _require_empty_portfolio(portfolio)


@pytest.mark.parametrize("control,expected", [(None, True), ("Y", True), ("N", False)])
def test_native_calibration_companions_follow_global_ore_switch(tmp_path, control, expected):
    root = ET.fromstring("<ORE><Analytics><Analytic type='parStressConversion'/></Analytics></ORE>")
    if control is not None:
        curves = ET.SubElement(root.find("./Analytics"), "Analytic", {"type": "curves"})
        ET.SubElement(curves, "Parameter", {"name": "active"}).text = "N"
        ET.SubElement(curves, "Parameter", {"name": "outputTodaysMarketCalibration"}).text = control
    outputs = _calibration_native_outputs(root)
    assert bool(outputs) is expected
    assert outputs == (("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
                       if expected else ())


@pytest.mark.parametrize("log_name,expected_collision", [
    ("./marketdata.csv", True),
    ("./MARKETDATA.CSV", True),
    ("./results.xml", True),
    ("./todaysmarketcalibration.csv", False),
])
def test_par_stress_plan_reserves_only_source_requested_native_outputs(
    tmp_path, log_name, expected_collision,
):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    source = input_dir / "ore.xml"
    source.write_text(f"""<ORE><Setup>
      <Parameter name="inputPath">Input</Parameter>
      <Parameter name="outputPath">Output</Parameter>
      <Parameter name="logFile">{log_name}</Parameter>
    </Setup><Analytics><Analytic type="parStressConversion"/></Analytics></ORE>""",
                      encoding="utf-8")
    bundle = _bundle(source, deferred=(("marketdata.csv", "fixings.csv", "dividends.csv",
                                       "pricingstats.csv", "runtimes.csv"),))
    dispatch = EngineCapabilityDispatch(
        "original_cli_reports", EngineCapabilityStatus.RESOLVED, prepared_result=bundle)
    if expected_collision:
        with pytest.raises(ValueError, match="planned output files collide"):
            _plan_ordinary_publication(source, dispatch, root=ET.parse(source).getroot())
    else:
        plan = _plan_ordinary_publication(source, dispatch, root=ET.parse(source).getroot())
        assert plan.log_path.name == "todaysmarketcalibration.csv"


@pytest.mark.parametrize("name,reserved,needle", [
    ("marketdata.csv", ("marketdata.csv",), "reserved output"),
    ("INGOT_ORIGINAL_REPORT_MANIFEST.JSON", (), "report manifest"),
])
def test_par_stress_result_name_cannot_replace_reserved_native_outputs(name, reserved, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_result_name(name, reserved)


def test_par_stress_request_plan_is_incomplete_and_emits_only_converted_xml(tmp_path):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    source = input_dir / "ore.xml"
    source.write_text("<ORE><Setup><Parameter name='inputPath'>Input</Parameter>"
                      "<Parameter name='outputPath'>Output</Parameter></Setup></ORE>",
                      encoding="utf-8")
    bundle = _bundle(source, deferred=(("marketdata.csv", "fixings.csv", "dividends.csv",
                                       "pricingstats.csv", "runtimes.csv"),))
    assert bundle.complete is False
    assert bundle.publication_names == ("results.xml", "ingot_original_report_manifest.json")
    assert tuple(bundle.reports) == ("results.xml",)
    assert all(item["status"] == "DEFERRED" for item in bundle.artifacts[0:1])


def test_simulation_market_source_binds_exact_supported_eur_curve(tmp_path):
    fixture = (Path(__file__).parents[3] / "fixtures" / "par_stress_conversion_source" / "Input" /
               "ParStress" / "simulation.xml")
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    (input_dir / "simulation.xml").write_bytes(fixture.read_bytes())
    path, interpolation, extrapolation = _simulation_curve_source(
        input_dir, "simulation.xml", currency="EUR", index="EUR-ESTER",
        supported_tenors=("1D", "1W", "2W", "3W", "1M", "1Y", "10Y", "60Y"),
    )
    assert path == (input_dir / "simulation.xml").resolve()
    assert (interpolation, extrapolation) == ("LogLinear", "FlatZero")


@pytest.mark.parametrize("curve", [None, ""])
def test_simulation_market_source_accepts_only_implicit_default_curve_form(tmp_path, curve):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    (input_dir / "simulation.xml").write_text(_simulation_xml(curve=curve), encoding="utf-8")
    _simulation_curve_source(
        input_dir, "simulation.xml", currency="EUR", index="EUR-ESTER",
        supported_tenors=("1D", "1Y"),
    )


@pytest.mark.parametrize("filename,mutation,match", [
    ("../outside.xml", None, "within the selected ORE input directory"),
    ("wrong.xml", "<NotSimulation/>", "Simulation root"),
    ("simulation.xml", _simulation_xml(base="USD", currency="USD", index="USD-LIBOR-3M"),
     "roles do not exactly match"),
    ("simulation.xml", _simulation_xml(interpolation="Linear"), "LogLinear/FlatZero"),
    ("simulation.xml", _simulation_xml(tenors="1D,2Y"),
     "represented by the selected sensitivity axes"),
    ("simulation.xml", _simulation_xml(curve="default"), "implicit default YieldCurves"),
    ("simulation.xml", _simulation_xml().replace(
        "</Market>", "<CurveAlgebra><Rule>x</Rule></CurveAlgebra></Market>"),
     "populated CurveAlgebra"),
    ("simulation.xml", _simulation_xml().replace(
        "</Market>", "<SwapIndices><SwapIndex/></SwapIndices></Market>"),
     "unrepresented subblock"),
    ("simulation.xml", _simulation_xml().replace(
        "<Simulation>", "<Simulation><Parameters/>"),
     "standalone Simulation Market block"),
])
def test_simulation_market_source_rejects_unsafe_or_unrepresented_controls(
    tmp_path, filename, mutation, match,
):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    if mutation is not None:
        (input_dir / filename).write_text(mutation, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        _simulation_curve_source(
            input_dir, filename, currency="EUR", index="EUR-ESTER",
            supported_tenors=("1D", "1W", "2W", "3W", "1M", "1Y", "10Y", "60Y"),
        )


def test_solver_accuracy_uses_native_default_and_finite_positive_values():
    analytic = ET.fromstring("<Analytic type='parStressConversion'/>")
    assert _NATIVE_DEFAULT_ACCURACY == pytest.approx(1e-8)
    assert _solver_accuracy(analytic) == pytest.approx(1e-9)
    ET.SubElement(analytic, "Parameter", {"name": "accuracy"}).text = "1e-9"
    assert _solver_accuracy(analytic) == pytest.approx(1e-9)


def test_solver_accuracy_rejects_valid_unrepresented_value():
    analytic = ET.fromstring(
        "<Analytic type='parStressConversion'><Parameter name='accuracy'>1e-7</Parameter></Analytic>")
    with pytest.raises(ValueError, match="differs from the proven 1e-9"):
        _solver_accuracy(analytic)


@pytest.mark.parametrize("value", ["not-a-number", "nan", "inf", "0", "-1"])
def test_solver_accuracy_rejects_invalid_values(value):
    analytic = ET.fromstring(
        f"<Analytic type='parStressConversion'><Parameter name='accuracy'>{value}</Parameter></Analytic>")
    with pytest.raises(ValueError, match="finite and positive"):
        _solver_accuracy(analytic)


@pytest.mark.parametrize("name", ["lowerBound", "upperBound"])
def test_solver_rejects_unrepresented_bound_controls(name):
    analytic = ET.fromstring(
        f"<Analytic type='parStressConversion'><Parameter name='{name}'>0.1</Parameter></Analytic>")
    with pytest.raises(ValueError, match="does not represent"):
        _solver_accuracy(analytic)
