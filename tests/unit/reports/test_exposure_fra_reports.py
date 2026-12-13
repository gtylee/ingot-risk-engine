"""Source-bound report rows for the original Exposure FRA request."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
import csv
import shutil
from hashlib import sha256
from io import StringIO
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_fra_reports import render_original_exposure_fra_reports
from ingot.adapters.report_inputs.exposure_fra_types import (
    COMPLETE,
    INACTIVE,
    UNSUPPORTED,
    ExposureFraAnalyticStatus,
    ExposureFraReportBundle,
    ExposureFraReportError,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS


ORIGINAL = NATIVE_ROOT / 'Examples/Exposure/Input/ore_fra.xml'


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned raw FRA source unavailable")
def test_alternate_source_report_base_is_priced_from_raw_market(tmp_path):
    # Retain the relative ORE input graph, but change the report currency
    # and filename; no fixture identity or hard-coded EUR conversion.
    source=ORIGINAL.parents[2]
    target=tmp_path/"Examples"
    shutil.copytree(source/"Input",target/"Input")
    shutil.copytree(ORIGINAL.parent,target/"Exposure/Input")
    input_dir=target/"Exposure/Input"
    root=ET.parse(input_dir/ORIGINAL.name).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']").text="USD"
    altered=input_dir/"renamed.xml"
    ET.ElementTree(root).write(altered,encoding="utf-8",xml_declaration=True)
    bundle=render_original_exposure_fra_reports(altered)
    rows={row["#TradeId"]:row for row in csv.DictReader(StringIO(bundle.reports["npv.csv"]))}
    assert all(row["BaseCurrency"]=="USD" for row in rows.values())
    for row in rows.values():
        if row["NpvCurrency"]=="USD":
            assert row["NPV"]==row["NPV(Base)"]
    flows=list(csv.DictReader(StringIO(bundle.reports["flows.csv"])))
    fra=next(row for row in flows if row["#TradeId"]=="fra1")
    assert fra["BaseCurrency"]=="USD"
    assert float(fra["PresentValue(Base)"])==pytest.approx(
        float(fra["PresentValue"])*float(fra["FXRate(Local-Base)"]),abs=.001)


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned raw FRA source unavailable")
def test_original_fra_reports_are_source_bound_and_reuse_the_priced_market(monkeypatch):
    from ingot.adapters.scenario_inputs import exposure_fra_diagnostic as fra_pricing
    from ingot.adapters.report_inputs import original_curves as curves_report

    original_assemble = fra_pricing.assemble_exposure_market
    assembly_calls = []

    def counted_assemble(*args, **kwargs):
        assembly_calls.append(args[0])
        return original_assemble(*args, **kwargs)

    monkeypatch.setattr(fra_pricing, "assemble_exposure_market", counted_assemble)
    monkeypatch.setattr(curves_report, "assemble_exposure_market", counted_assemble)
    bundle = render_original_exposure_fra_reports(ORIGINAL)
    assert assembly_calls == [ORIGINAL.resolve()]
    assert bundle.source_entrypoint_sha256 == sha256(ORIGINAL.read_bytes()).hexdigest()
    assert bundle.valuation_digest
    assert len(bundle.market_source_sha256) >= 8
    assert set(bundle.reports) == {"npv.csv", "flows.csv", "curves.csv"}
    assert not bundle.requested_analytics_complete

    status = {item.analytic: item for item in bundle.statuses}
    assert status["npv"].status == COMPLETE and status["npv"].row_count == 4
    assert status["cashflow"].status == COMPLETE and status["cashflow"].row_count == 61
    assert status["curves"].status == COMPLETE and status["curves"].row_count == 240
    assert not status["curves"].blockers
    curves_reader = csv.DictReader(StringIO(bundle.reports["curves.csv"]))
    assert tuple(curves_reader.fieldnames[:2]) == ("#Tenor", "Date")
    assert len(curves_reader.fieldnames) == 39  # Grid plus 37 selected curves.
    curve_rows = list(curves_reader)
    assert len(curve_rows) == 240
    assert [curve_rows[i]["#Tenor"] for i in (0, 11, 239)] == ["1M", "1Y", "20Y"]
    assert status["simulation"].status == UNSUPPORTED
    assert "configured stochastic paths" in status["simulation"].blockers[0]
    assert status["xva"].status == UNSUPPORTED
    assert status["initialMargin"].status == INACTIVE

    npv_reader = csv.DictReader(StringIO(bundle.reports["npv.csv"]))
    assert tuple(npv_reader.fieldnames or ()) == NPV_COLUMNS
    npv_rows = list(npv_reader)
    assert [row["#TradeId"] for row in npv_rows] == [
        "averageOIS", "averageOIS1", "averageOIS2", "fra1"]
    by_trade = {row["#TradeId"]: row for row in npv_rows}
    assert float(by_trade["fra1"]["NPV(Base)"]) == pytest.approx(-1_375_389.075484, abs=1e-6)
    assert by_trade["averageOIS"]["NpvCurrency"] == "USD"
    assert by_trade["fra1"]["NpvCurrency"] == "EUR"

    flow_reader = csv.DictReader(StringIO(bundle.reports["flows.csv"]))
    assert tuple(flow_reader.fieldnames or ()) == FLOW_COLUMNS
    flow_rows = list(flow_reader)
    assert len(flow_rows) == 61
    assert [row["#TradeId"] for row in flow_rows[:30]] == ["averageOIS"] * 30
    fra_row = next(row for row in flow_rows if row["#TradeId"] == "fra1")
    assert fra_row["CashflowNo"] == "1"
    assert fra_row["LegNo"] == "0"
    assert fra_row["PayDate"] == "2016-10-28"
    assert fra_row["FlowType"] == "InterestProjected"
    assert fra_row["Currency"] == "EUR"


def test_report_bundle_rejects_unsafe_names_and_missing_unsupported_blocker():
    with pytest.raises(ValueError, match="blocker"):
        ExposureFraAnalyticStatus("curves", True, UNSUPPORTED, "curves.csv", None)
    with pytest.raises(ValueError, match="safe relative paths"):
        ExposureFraReportBundle("a" * 64, {}, "b" * 64, {"../npv.csv": "data"}, ())
