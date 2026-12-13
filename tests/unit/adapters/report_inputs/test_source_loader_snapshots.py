from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.original_cli_reports import OriginalCliReportBundle
from ingot.adapters.report_inputs.source_loader_snapshots import (
    attach_source_loader_snapshots, read_source_loader_snapshots,
)


_MARKET = """<TodaysMarket>
    <Configuration id="default"><EquityCurvesId>selected</EquityCurvesId></Configuration>
    <Configuration id="not_a_valuation_role"><EquityCurvesId>alternate</EquityCurvesId></Configuration>
    <FxSpots><FxSpot pair="USDGBP">FX/USD/GBP</FxSpot>
      <FxSpot pair="AUDNZD">FX/AUD/NZD</FxSpot></FxSpots>
    <BaseCorrelations><BaseCorrelation name="example">BaseCorrelation/test-index</BaseCorrelation></BaseCorrelations>
    <EquityCurves id="selected"><EquityCurve name="day-name">Equity/GBP/day-physical</EquityCurve>
      <EquityCurve name="sample-name">Equity/GBP/sample-physical</EquityCurve></EquityCurves>
    <EquityCurves id="alternate"><EquityCurve name="alternate-name">Equity/USD/alternate-physical</EquityCurve></EquityCurves>
    <EquityCurves><EquityCurve name="unused-name">Equity/GBP/unused-physical</EquityCurve></EquityCurves>
</TodaysMarket>"""

_CURVES = """<CurveConfiguration>
  <EquityCurves>
    <EquityCurve><CurveId>day-physical</CurveId><Currency>GBP</Currency>
      <SpotQuote>EQUITY/PRICE/day-name/GBP</SpotQuote>
      <Quotes><Quote>EQUITY_FWD/PRICE/day-name/GBP/*</Quote></Quotes></EquityCurve>
    <EquityCurve><CurveId>sample-physical</CurveId><Currency>GBP</Currency>
      <SpotQuote>EQUITY/PRICE/sample-name/GBP</SpotQuote></EquityCurve>
    <EquityCurve><CurveId>alternate-physical</CurveId><Currency>USD</Currency>
      <SpotQuote>EQUITY/PRICE/alternate-name/USD</SpotQuote></EquityCurve>
    <EquityCurve><CurveId>unused-physical</CurveId><Currency>GBP</Currency>
      <SpotQuote>EQUITY/PRICE/unused-name/GBP</SpotQuote></EquityCurve>
  </EquityCurves>
  <BaseCorrelations><BaseCorrelation>
    <CurveId>test-index</CurveId><Terms>1D</Terms><DetachmentPoints>0.03</DetachmentPoints>
  </BaseCorrelation></BaseCorrelations>
</CurveConfiguration>"""

_ENTRY = """<ORE><Setup>
  <Parameter name="asofDate">2024-01-31</Parameter><Parameter name="inputPath">Input</Parameter>
  <Parameter name="marketConfigFile">market.xml</Parameter>
  <Parameter name="curveConfigFile">curves.xml</Parameter>
  <Parameter name="marketDataFile">prefix.txt;quotes.txt</Parameter>
  <Parameter name="fixingDataFile">fix.txt,more-fix.txt</Parameter>
  <Parameter name="dividendDataFile">dividends.txt</Parameter>
</Setup><Analytics>
  <Analytic type="npv"><Parameter name="active">Y</Parameter></Analytic>
  <Analytic type="simulation"><Parameter name="active">Y</Parameter></Analytic>
  <Analytic type="xva"><Parameter name="active">Y</Parameter></Analytic>
</Analytics></ORE>"""

_QUOTES = """# outcome selected by the two source tables, not portfolio inputs
20240131 EQUITY/PRICE/alternate-name/USD 19
2024-01-31 EQUITY/PRICE/unused-name/GBP 250
20240131,EQUITY/PRICE/day-name/GBP,56.0
20240131 EQUITY_FWD/PRICE/day-name/GBP/3M 57
20240131 EQUITY_FWD/PRICE/day-name/GBP/6M 58
20240130 EQUITY_FWD/PRICE/day-name/GBP/3M 3
20240131 EQUITY/PRICE/sample-name/GBP -0.0
20240131 FX/RATE/GBP/USD 1.25
20240131 FX/RATE/GBP/USD 1.5
20240131 FX/RATE/NZD/AUD 0.91
20240131 INDEX_CDS_TRANCHE/BASE_CORRELATION/test-index/1D/0.03 0.25
"""
_PREFIX = """2024-01-31 FX/RATE/USD/GBP .8
20240131 CDS_INDEX/BASE_CORRELATION/test-index/1D/0.03 .14
"""
_FIX = """2024-01-31 X-INDEX .31
2024-01-30 Z-INDEX -.25
2024-01-28 A-INDEX .29
2024-02-01 X-INDEX .42
"""
_DIV = """# duplicate pay date/value must not replace the first ex-date row
2024-01-30 sample-name 3.
2024-02-02 day-name .25 2024-02-07 2024-02-04
2024-01-30 sample-name 99. 2024-02-16
2024-02-04 alternate-name 8.
2024-01-27 unused-name 1.
2024-01-29 missing-name 10.
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    inputs = tmp_path / "Input"
    inputs.mkdir()
    for name, text in (
        ("ore.xml", _ENTRY), ("market.xml", _MARKET), ("curves.xml", _CURVES),
        ("quotes.txt", _QUOTES), ("prefix.txt", _PREFIX), ("fix.txt", _FIX),
        ("more-fix.txt", "2024-01-28 A-INDEX .99\n"), ("dividends.txt", _DIV),
    ):
        (inputs / name).write_text(text)
    return inputs / "ore.xml"


def _change(source: Path, setups: dict[str, str]) -> None:
    tree = ET.parse(source)
    for name, text in setups.items():
        params = tree.getroot().find("Setup")
        node = params.find(f'Parameter[@name="{name}"]')
        if node is None:
            node = ET.SubElement(params, "Parameter", name=name)
        node.text = text
    tree.write(source, encoding="utf-8")


@pytest.mark.parametrize("load_mode", ["Y", "N"])
def test_loader_inventory_scope_orientations_order_and_raw_dividends(source, load_mode):
    _change(source, {"entireMarket": load_mode})
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert snapshots["marketdata.csv"].text == (
        "#datumDate,datumId,datumValue\n"
        "2024-01-31,EQUITY/PRICE/alternate-name/USD,19.0000000000\n"
        "2024-01-31,EQUITY/PRICE/day-name/GBP,56.0000000000\n"
        "2024-01-31,EQUITY/PRICE/sample-name/GBP,-0.0000000000\n"
        "2024-01-31,EQUITY_FWD/PRICE/day-name/GBP/3M,57.0000000000\n"
        "2024-01-31,EQUITY_FWD/PRICE/day-name/GBP/6M,58.0000000000\n"
        "2024-01-31,FX/RATE/GBP/USD,1.2500000000\n"
        "2024-01-31,FX/RATE/NZD/AUD,0.9100000000\n"
        "2024-01-31,INDEX_CDS_TRANCHE/BASE_CORRELATION/test-index/1D/0.03,0.1400000000\n"
    )
    assert snapshots["fixings.csv"].text == (
        "#fixingDate,fixingId,fixingValue\n"
        "2024-01-28,A-INDEX,0.2900000000\n"
        "2024-01-31,X-INDEX,0.3100000000\n"
        "2024-01-30,Z-INDEX,-0.2500000000\n"
    )
    assert snapshots["dividends.csv"].text == (
        "#dividendExDate,equityId,dividendRate,dividendPaymentDate\n"
        "2024-02-02,day-name,0.2500000000,2024-02-07\n"
        "2024-01-30,sample-name,3.0000000000,2024-01-30\n"
    )


@pytest.mark.parametrize(("controls", "contains_today", "contains_future"), [
    ({"implyTodaysFixings": "Y"}, False, False),
    ({"implyTodaysFixings": "Y", "fixingCutOffDate": "2024-02-01"}, False, False),
    ({"implyTodaysFixings": "Y", "fixingCutoff": "2024-02-01"}, True, True),
])
def test_loader_fixing_cutoff_is_not_runtime_cutoff(source, controls, contains_today, contains_future):
    _change(source, controls)
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not blocked
    fixings = snapshots["fixings.csv"].text
    assert ("2024-01-31,X-INDEX," in fixings) is contains_today
    assert ("2024-02-01,X-INDEX," in fixings) is contains_future


def test_loader_empty_dividend_is_only_emitted_for_proved_empty_selection(source):
    _change(source, {"dividendDataFile": ""})
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert snapshots["dividends.csv"].rows == 0
    assert snapshots["dividends.csv"].text == "#dividendExDate,equityId,dividendRate,dividendPaymentDate\n"


@pytest.mark.parametrize("controls", [
    {"marketDataLoaderInput": "recorded.bin"},
    {"marketDataLoaderOutput": "recorded.bin"},
    {"allFixings": "N"}, {"eomInflationFixings": "Y"},
    {"useMarketDataFixings": "Y"}, {"entireMarket": "bad"}, {"implyTodaysFixings": "yes"},
])
def test_unrepresented_loader_policy_has_no_fake_inventory(source, controls):
    _change(source, controls)
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}


def test_unrepresented_matched_wildcard_row_does_not_publish_short_market_inventory(source):
    with (source.parent / "quotes.txt").open("a") as f:
        f.write("20240131 EQUITY_FWD/PRICE/day-name/GBP/not-an-expiry 50\n")
    snapshots, blocked = read_source_loader_snapshots(source)
    assert set(snapshots) == {"fixings.csv", "dividends.csv"}
    assert "unrepresented ORE loader quote name" in blocked["marketdata.csv"]


def test_snapshot_receipts_do_not_promote_or_overwrite_prior_report(source):
    named = ("npv", "simulation", "xva")
    rows = tuple(dict(name=a, analytic=a, requested=True, status="COMPLETE", output_files=())
                 for a in named)
    existing = OriginalCliReportBundle(
        capability="exposure_linear_lgm_original", entrypoint=source,
        source_sha256=sha256(source.read_bytes()).hexdigest(), requested_analytics=named,
        reports={"npv.csv": "old report", "marketdata.csv": "configured unrelated report"},
        complete=False, scope="prior scope", artifacts=rows,
    )
    result = attach_source_loader_snapshots(existing)
    assert not result.complete
    assert result.core_analytics_complete
    assert result.reports["npv.csv"] == "old report"
    assert result.reports["marketdata.csv"] == "configured unrelated report"
    assert result.artifacts[:len(rows)] == existing.artifacts
    loader = next(row for row in result.artifacts if row["name"] == "loader_marketdata")
    assert loader["status"] == "UNSUPPORTED"
    assert loader["output_files"] == ()
    assert "collides" in loader["blockers"][0]
    assert result.artifacts[-1]["source_sha256"][0]["sha256"] == existing.source_sha256

    _change(source, {"fixingCutoff": "2024-01-31"})
    result = attach_source_loader_snapshots(existing)
    assert all(row["status"] == "UNSUPPORTED" for row in result.artifacts[-3:])


def test_valid_dormant_fx_smile_blocks_only_its_implicit_loader_snapshot(source):
    _change(source, {"referenceDataFile": "empty-ref.xml"})
    (source.parent / "empty-ref.xml").write_text("<ReferenceData/>")
    mapping_path = source.parent / "market.xml"
    map_tree = ET.parse(mapping_path)
    role = map_tree.find('./Configuration[@id="not_a_valuation_role"]')
    ET.SubElement(role, "FxVolatilitiesId").text = "smiles"
    group = ET.SubElement(map_tree.getroot(), "FxVolatilities", id="smiles")
    ET.SubElement(group, "FxVolatility", pair="GBPUSD").text = "FXVolatility/GBP/USD/smile"
    map_tree.write(mapping_path, encoding="utf-8")

    curve_path = source.parent / "curves.xml"
    curve_tree = ET.parse(curve_path)
    group = ET.SubElement(curve_tree.getroot(), "FXVolatilities")
    group.append(ET.fromstring(
        "<FXVolatility><CurveId>smile</CurveId><CurveDescription>FX smile</CurveDescription>"
        "<Dimension>Smile</Dimension><Expiries>1M</Expiries><FXSpotID>FX/GBP/USD</FXSpotID>"
        "<FXForeignCurveID>Yield/USD/foreign</FXForeignCurveID>"
        "<FXDomesticCurveID>Yield/GBP/domestic</FXDomesticCurveID>"
        "<SmileType>VannaVolga</SmileType><SmileDelta>25</SmileDelta></FXVolatility>"
    ))
    curve_tree.write(curve_path, encoding="utf-8")
    with (source.parent / "quotes.txt").open("a") as f:
        f.write("20240131 FX_OPTION/RATE_LNVOL/GBP/USD/1M/25BF .003\n")
        f.write("20240131 FX_OPTION/RATE_LNVOL/GBP/USD/1M/25RR .01\n")

    analytics = ("npv", "simulation", "xva")
    prior = OriginalCliReportBundle(
        capability="exposure_linear_lgm_original", entrypoint=source,
        source_sha256=sha256(source.read_bytes()).hexdigest(), requested_analytics=analytics,
        reports={"npv.csv": "economic report"}, complete=True, scope="original price scope",
        artifacts=tuple(dict(name=a, analytic=a, requested=True, status="COMPLETE") for a in analytics),
    )
    result = attach_source_loader_snapshots(prior)
    assert result.core_analytics_complete
    assert not result.complete
    assert set(result.reports) == {"npv.csv", "fixings.csv", "dividends.csv"}
    assert result.reports["npv.csv"] == prior.reports["npv.csv"]
    assert result.artifacts[:len(analytics)] == prior.artifacts
    assert result.artifacts[-3]["unavailable_native_outputs"] == ("marketdata.csv",)
    assert "ATM FX volatility" in result.artifacts[-3]["blockers"][0]


@pytest.mark.parametrize("missing", [True, False])
def test_invalid_common_todays_market_suppresses_all_three_snapshots(source, missing):
    path = source.parent / "market.xml"
    if missing:
        path.unlink()
    else:
        path.write_text("<TodaysMarket><Configuration>")
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert len(set(blocked.values())) == 1


@pytest.mark.parametrize("setting", ["marketDataFile", "fixingDataFile", "dividendDataFile", "curveConfigFile"])
def test_named_missing_common_loader_inputs_abort_all_snapshots(source, setting):
    _change(source, {setting: "missing-file"})
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all("regular raw file" in error for error in blocked.values())


@pytest.mark.parametrize("curve_xml", ["<CurveConfiguration>", "<SomethingElse/>",
    "<CurveConfiguration><FXSpots><FXSpot/></FXSpots></CurveConfiguration>"])
def test_malformed_common_curve_document_aborts_all_snapshots(source, curve_xml):
    (source.parent / "curves.xml").write_text(curve_xml)
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}


@pytest.mark.parametrize(("raw_file", "row"), [
    ("quotes.txt", "2024-02-01 FX/RATE/GBP/USD invalid"),
    ("fix.txt", "2024-02-01 FUTURE-FIXING invalid"),
    ("fix.txt", "2024-02-01,FUTURE-FIXING,7.25,"),
    ("dividends.txt", "2024-01-30 unselected-equity invalid"),
    ("dividends.txt", "2024-01-30 unselected-equity .25 unreadable-date"),
    ("dividends.txt", "2024-01-30 unselected-equity .25 2024-02-03 bad-announcement-date"),
])
def test_structurally_bad_records_are_fatal_even_outside_eligibility(source, raw_file, row):
    with (source.parent / raw_file).open("a") as f:
        f.write(f"{row}\n")
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all(raw_file in error for error in blocked.values())


def test_omitted_csv_sources_genuinely_have_empty_inventories(source):
    _change(source, {"marketDataFile": "", "fixingDataFile": "", "dividendDataFile": ""})
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert set(snapshots) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all(row.rows == 0 and row.text.startswith("#") for row in snapshots.values())


def test_loading_does_not_treat_valid_but_ineligible_rows_as_fatal(source):
    with (source.parent / "quotes.txt").open("a") as f:
        f.write("2024-02-01 INVALID/DATUM/FAMILY 7.25\n")
        f.write("2024-02-01 FX/RATE/GBP/USD NaN\n")
    with (source.parent / "fix.txt").open("a") as f:
        f.write("2024-02-01 FUTURE-FIXING 5.25suffix\n")
        f.write("2024-01-31 LOADER-FIXING 7.25suffix\n")
    with (source.parent / "dividends.txt").open("a") as f:
        f.write("2024-02-10,day-name,7.25,\n")
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert "FUTURE-FIXING" not in snapshots["fixings.csv"].text
    assert "2024-01-31,LOADER-FIXING,7.2500000000\n" in snapshots["fixings.csv"].text
    assert "2024-02-10,day-name,7.2500000000,2024-02-10\n" in snapshots["dividends.csv"].text
    assert "INVALID" not in snapshots["marketdata.csv"].text
    assert "NaN" not in snapshots["marketdata.csv"].text


@pytest.mark.parametrize(("reference_xml", "diagnostic"), [
    (None, "regular raw file"),
    ("<ReferenceData>", "no element found"),
    ("<OtherRoot/>", "ReferenceData root"),
    ("<ReferenceData><ReferenceDatum id='example' validFrom='bad'/></ReferenceData>", "nonempty reference data"),
    ("<ReferenceData><ReferenceDatum id='example'/></ReferenceData>", "nonempty reference data"),
])
def test_common_reference_inventory_must_be_resolved_before_any_snapshot(source, reference_xml, diagnostic):
    _change(source, {"referenceDataFile": "references.xml"})
    if reference_xml is not None:
        (source.parent / "references.xml").write_text(reference_xml)
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all(diagnostic in error for error in blocked.values())


def test_verified_empty_reference_file_adds_only_source_evidence(source):
    before, blocked = read_source_loader_snapshots(source)
    assert not blocked
    ref = source.parent / "references.xml"
    ref.write_text("<ReferenceData/>")
    _change(source, {"referenceDataFile": ref.name})
    after, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert {name: r.text for name, r in before.items()} == {name: r.text for name, r in after.items()}
    for row in after.values():
        assert any(part.path == ref and part.sha256 == sha256(ref.read_bytes()).hexdigest()
                   for part in row.sources)


@pytest.mark.parametrize(("field", "value"), [
    ("fixingCutOffDate", "bad-date"),
    ("fixingCutOffDate", "2024-02-30"),
    ("eomInflationFixings", "no"),
    ("useMarketDataFixings", "no"),
])
def test_invalid_common_runtime_controls_block_every_loader_snapshot(source, field, value):
    _change(source, {field: value})
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all(field in error for error in blocked.values())


@pytest.mark.parametrize("field", ["fixingCutOffDate", "eomInflationFixings", "useMarketDataFixings"])
def test_common_runtime_controls_require_unique_scalar_setup_fields(source, field):
    _change(source, {field: "2024-01-31" if field == "fixingCutOffDate" else "N"})
    tree = ET.parse(source)
    ET.SubElement(tree.find("Setup"), "Parameter", name=field).text = "N"
    tree.write(source, encoding="utf-8")
    snapshots, blocked = read_source_loader_snapshots(source)
    assert not snapshots
    assert set(blocked) == {"marketdata.csv", "fixings.csv", "dividends.csv"}
    assert all("ambiguous loader Setup" in error for error in blocked.values())


@pytest.mark.parametrize("false_flag", ["N", "NO", "FALSE", "False", "false", "0", ""])
def test_native_false_runtime_policy_controls_keep_raw_snapshot_bytes(source, false_flag):
    before, blocked = read_source_loader_snapshots(source)
    assert not blocked
    _change(source, {"eomInflationFixings": false_flag, "useMarketDataFixings": false_flag,
                     "fixingCutOffDate": "20240201"})
    after, blocked = read_source_loader_snapshots(source)
    assert not blocked
    assert {name: row.text for name, row in before.items()} == {name: row.text for name, row in after.items()}
