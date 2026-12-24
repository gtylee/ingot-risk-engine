from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs import source_calibration_stage as stage_module
from ingot.adapters.report_inputs import source_calibration_scope as scope_module
from ingot.adapters.report_inputs.source_calibration_scope import (
    PricingCalibrationEvidence,
    resolve_pricing_calibration_scope,
)
from ingot.adapters.report_inputs.source_calibration_stage import (
    render_pricing_scope_calibration_stage,
    stage_pricing_scope_calibration_reports,
)
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME
from ingot.domain import Swap, SwapLeg


@pytest.fixture(autouse=True)
def _resolved_plain_swap(monkeypatch):
    start, end = date(2016, 2, 9), date(2036, 2, 9)
    trade = Swap("SWAP_EUR", "CPTY_A", "CPTY_A", (
        SwapLeg(True, "EUR", 1_000_000, "fixed", start, end, "1Y", "TARGET",
                "MF", "MF", "30/360", fixed_rate=0.01),
        SwapLeg(False, "EUR", 1_000_000, "float", start, end, "6M", "TARGET",
                "MF", "MF", "A360", index="EUR-EURIBOR-6M"),
    ))

    def resolve(path, *, root, **_kwargs):
        sources = {"marketConfigFile": Path(path).parent / "todaysmarket.xml"}
        roles = scope_module.resolve_market_roles(root, sources["marketConfigFile"])
        return SimpleNamespace(portfolio=(trade,)), roles

    monkeypatch.setattr(scope_module, "resolve_pricing_request", resolve)


def _case(tmp_path: Path, *, calibration: str | None = "Y", sensitivity: bool = False) -> Path:
    input_dir = tmp_path / "Input"
    input_dir.mkdir(parents=True)
    (input_dir / "todaysmarket.xml").write_text("""<TodaysMarket>
      <Configuration id="default">
        <DiscountingCurvesId>eur_selected</DiscountingCurvesId>
        <IndexForwardingCurvesId>eur_selected</IndexForwardingCurvesId>
      </Configuration>
      <DiscountingCurves id="eur_selected"><DiscountingCurve currency="EUR">Yield/EUR/EUR1D</DiscountingCurve></DiscountingCurves>
      <IndexForwardingCurves id="eur_selected"><Index name="EUR-EURIBOR-6M">Yield/EUR/EUR6M</Index></IndexForwardingCurves>
    </TodaysMarket>""")
    for name in ("market.txt", "fixings.txt", "curveconfig.xml", "conventions.xml"):
        (input_dir / name).write_text("public test input\n")
    parameter = ("" if calibration is None else
                 f'<Parameter name="outputTodaysMarketCalibration">{calibration}</Parameter>')
    sensitivity_row = ('<Analytic type="sensitivity"><Parameter name="active">Y</Parameter></Analytic>'
                       if sensitivity else "")
    entrypoint = input_dir / "ore.xml"
    entrypoint.write_text(f"""<ORE>
      <Setup><Parameter name="asofDate">2016-02-05</Parameter><Parameter name="inputPath">Input</Parameter>
        <Parameter name="marketDataFile">market.txt</Parameter><Parameter name="fixingDataFile">fixings.txt</Parameter>
        <Parameter name="curveConfigFile">curveconfig.xml</Parameter><Parameter name="conventionsFile">conventions.xml</Parameter>
        <Parameter name="marketConfigFile">todaysmarket.xml</Parameter></Setup>
      <Markets><Parameter name="pricing">eur_swap_only</Parameter></Markets>
      <Analytics><Analytic type="npv"><Parameter name="active">Y</Parameter><Parameter name="outputFileName">npv.csv</Parameter></Analytic>
        <Analytic type="cashflow"><Parameter name="active">Y</Parameter><Parameter name="outputFileName">flows.csv</Parameter></Analytic>{sensitivity_row}
        <Analytic type="curves"><Parameter name="active">N</Parameter>{parameter}</Analytic>
      </Analytics></ORE>""")
    return entrypoint


def test_default_and_explicit_y_stage_both_canonical_files_in_memory(tmp_path, monkeypatch):
    for folder, calibration in (("default", None), ("explicit", "Y")):
        entrypoint = _case(tmp_path / folder, calibration=calibration)
        scope = resolve_pricing_calibration_scope(entrypoint)
        assert scope.supported
        assert scope.calibration_precision == 8
        evidence = PricingCalibrationEvidence(scope, (), (), (), (("oreXml", scope.entrypoint_sha256),))
        monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence", lambda _scope: evidence)
        monkeypatch.setattr(stage_module, "render_yield_calibration_report", lambda *a, **k: "detail csv\n")
        monkeypatch.setattr(stage_module, "render_calibration_cashflows", lambda *a, **k: "helper csv\n")

        result = stage_pricing_scope_calibration_reports(entrypoint)
        assert result.status == "STAGED"
        assert dict(result.files) == {
            MARKET_CALIBRATION_FILENAME: "detail csv\n",
            MARKET_CALIBRATION_CASHFLOWS_FILENAME: "helper csv\n",
        }
        assert dict(result.source_hashes) == {"oreXml": scope.entrypoint_sha256}
        assert not list(entrypoint.parent.glob("todaysmarketcalibration*.csv"))
        with pytest.raises(TypeError):
            result.files["other.csv"] = "x"


def test_n_disables_stage_without_constructing_evidence(tmp_path, monkeypatch):
    entrypoint = _case(tmp_path, calibration="N")
    monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence",
                        lambda _scope: pytest.fail("N must not build companions"))
    result = stage_pricing_scope_calibration_reports(entrypoint)
    assert result.status == "NOT_REQUESTED"
    assert not result.files


@pytest.mark.parametrize("owned", [
    ("todaysmarketcalibration.csv",),
    ("TODAYSMARKETCALIBRATION_CASHFLOWS.CSV",),
])
def test_collision_defers_before_evidence_build(tmp_path, monkeypatch, owned):
    entrypoint = _case(tmp_path)
    monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence",
                        lambda _scope: pytest.fail("collision must be caught before build"))
    result = stage_pricing_scope_calibration_reports(entrypoint, owned_report_names=owned)
    assert result.status == "DEFERRED"
    assert not result.files
    assert "collide" in result.blockers[0]


def test_requested_output_filename_collision_defers_before_build(tmp_path, monkeypatch):
    entrypoint = _case(tmp_path)
    text = entrypoint.read_text().replace(
        '<Analytic type="npv"><Parameter name="active">Y</Parameter><Parameter name="outputFileName">npv.csv</Parameter></Analytic>',
        '<Analytic type="npv"><Parameter name="active">Y</Parameter>'
        '<Parameter name="outputFileName">todaysmarketcalibration.csv</Parameter></Analytic>',
    )
    entrypoint.write_text(text)
    monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence",
                        lambda _scope: pytest.fail("requested filename collision must precede build"))
    result = stage_pricing_scope_calibration_reports(entrypoint)
    assert result.status == "DEFERRED"
    assert not result.files
    assert "todaysmarketcalibration.csv" in result.blockers[0]


def test_active_sensitivity_is_deferred_before_evidence_build(tmp_path, monkeypatch):
    entrypoint = _case(tmp_path, sensitivity=True)
    monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence",
                        lambda _scope: pytest.fail("broad scope must defer before build"))
    result = stage_pricing_scope_calibration_reports(entrypoint)
    assert result.status == "DEFERRED"
    assert not result.files
    assert any("outside the NPV plus cashflow scope" in item for item in result.blockers)


def test_selected_unrepresented_curve_is_deferred_before_evidence_build(tmp_path, monkeypatch):
    entrypoint = _case(tmp_path)
    market = entrypoint.parent / "todaysmarket.xml"
    market.write_text(market.read_text().replace(
        "</Configuration>", "<EquityVolatilitiesId>default</EquityVolatilitiesId></Configuration>",
    ).replace(
        "</TodaysMarket>",
        '<EquityVolatilities id="default"><EquityVolatility name="SPX">EquityVolatility/USD/SPX</EquityVolatility>'
        '</EquityVolatilities></TodaysMarket>',
    ))
    monkeypatch.setattr(stage_module, "build_pricing_scope_yield_evidence",
                        lambda _scope: pytest.fail("unrepresented mapped family must defer before build"))
    result = stage_pricing_scope_calibration_reports(entrypoint)
    assert result.status == "DEFERRED"
    assert not result.files
    assert any("unrepresented sections: EquityVolatilities" in item for item in result.blockers)


def test_render_seam_rechecks_collision_for_prebuilt_evidence(tmp_path, monkeypatch):
    entrypoint = _case(tmp_path)
    scope = resolve_pricing_calibration_scope(entrypoint)
    evidence = PricingCalibrationEvidence(scope, (), (), (), ())
    monkeypatch.setattr(stage_module, "render_yield_calibration_report",
                        lambda *a, **k: pytest.fail("collision must precede rendering"))
    result = render_pricing_scope_calibration_stage(
        scope, evidence, report_names=("npv.csv", "todaysmarketcalibration.csv"),
    )
    assert result.status == "DEFERRED"
    assert not result.files
