from datetime import date

import pytest

from ingot.ore_definitions.curves import (
    CurvesRequest,
    UnsupportedCurvesReport,
    _grid,
)


def test_reads_original_ore_xml_parameters_and_fails_closed_on_ambiguous_values():
    xml = """<ORE><Analytics><Analytic type="curves">
      <Parameter name="active">Y</Parameter>
      <Parameter name="configuration">default</Parameter>
      <Parameter name="grid">240,1M</Parameter>
      <Parameter name="outputFileName">raw-curves.csv</Parameter>
      <Parameter name="outputTodaysMarketCalibration">N</Parameter>
      <Parameter name="todaysMarketCalibrationPrecision">12</Parameter>
    </Analytic></Analytics></ORE>"""
    request = CurvesRequest.from_ore_xml(xml)
    assert request.configuration == "default"
    assert request.grid == "240,1M"
    assert request.output_file_name == "raw-curves.csv"
    assert not request.output_todays_market_calibration
    assert request.todays_market_calibration_precision == 12
    native_boolean = CurvesRequest.from_ore_xml(xml.replace(
        "<Parameter name=\"outputTodaysMarketCalibration\">N",
        "<Parameter name=\"outputTodaysMarketCalibration\">true"))
    assert native_boolean.output_todays_market_calibration
    with pytest.raises(UnsupportedCurvesReport, match="duplicate"):
        CurvesRequest.from_ore_xml(xml.replace(
            "</Analytic>", '<Parameter name="grid">12,1M</Parameter></Analytic>'))
    with pytest.raises(UnsupportedCurvesReport, match="Precision"):
        CurvesRequest.from_ore_xml(xml.replace("12</Parameter>", "16</Parameter>"))
    with pytest.raises(UnsupportedCurvesReport, match="invalid ORE XML"):
        CurvesRequest.from_ore_xml("<ORE>")


def test_rejects_unrepresented_parameters_and_inactive_analytic():
    with pytest.raises(UnsupportedCurvesReport, match="not active"):
        CurvesRequest.from_parameters({"configuration": "default", "grid": "2,1M"})
    with pytest.raises(UnsupportedCurvesReport, match="unrepresented curves parameter"):
        CurvesRequest.from_parameters({"active": "Y", "unknown": "Y"})


def test_one_day_working_grid_and_explicit_day_tenors_follow_dategrid_semantics():
    working = CurvesRequest.from_parameters({
        "active": "Y", "grid": "3,1D", "outputTodaysMarketCalibration": "N"})
    explicit = CurvesRequest.from_parameters({
        "active": "Y", "grid": "3,2D", "outputTodaysMarketCalibration": "N"})
    assert _grid(date(2016, 2, 5), working) == (
        ("3D", date(2016, 2, 8)),
        ("4D", date(2016, 2, 9)),
        ("5D", date(2016, 2, 10)),
    )
    assert _grid(date(2016, 2, 5), explicit) == (
        ("2D", date(2016, 2, 8)),
        ("4D", date(2016, 2, 9)),
        ("6D", date(2016, 2, 11)),
    )


def test_rejects_unbounded_or_non_target_grid():
    request = CurvesRequest.from_parameters({
        "active": "Y", "grid": "241,1M", "outputTodaysMarketCalibration": "N"})
    with pytest.raises(UnsupportedCurvesReport, match="exceeds the bounded slice"):
        _grid(date(2016, 2, 5), request)
    non_target = CurvesRequest("default", "2,1M", calendar="US")
    with pytest.raises(UnsupportedCurvesReport, match="bounded uniform TARGET"):
        _grid(date(2016, 2, 5), non_target)


def test_monthly_report_tenor_spelling_matches_native_ore():
    request = CurvesRequest.from_parameters({"active": "Y", "grid": "14,1M"})
    grid = _grid(date(2016, 2, 5), request)
    assert [tenor for tenor, _ in grid[-4:]] == ["11M", "1Y", "1Y1M", "1Y2M"]
