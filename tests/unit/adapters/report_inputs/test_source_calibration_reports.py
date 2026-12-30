"""A raw-only companion is evidence, not a synthetic completion of ORE reports."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

import csv
import json
import os
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.source_calibration_reports import (
    CALIBRATION_COVERAGE_FILENAME, SCOPED_CALIBRATION_FILENAME,
    SCOPED_HELPER_CASHFLOWS_FILENAME, build_requested_source_calibration_reports,
)
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME

EXAMPLES = Path(os.environ.get("INGOT_ORE_EXAMPLES", NATIVE_ROOT / 'Examples'))


@pytest.fixture(scope="module")
def raw_source(tmp_path_factory):
    source = EXAMPLES / "Exposure/Input/ore_fx.xml"
    if not source.exists():
        pytest.skip("pinned raw source unavailable")
    examples = tmp_path_factory.mktemp("source-calibration") / "Examples"
    shutil.copytree(EXAMPLES / "Input", examples / "Input")
    target = examples / "Exposure/Input"
    target.mkdir(parents=True)
    shutil.copy2(source, target)
    return target / source.name


def test_disabled_calibration_never_reads_market_files(tmp_path):
    source = tmp_path / "ore.xml"
    source.write_text("""
    <ORE><Analytics><Analytic type="curves"><Parameter name="active">Y</Parameter>
    <Parameter name="outputTodaysMarketCalibration">N</Parameter>
    </Analytic></Analytics></ORE>
    """)
    assert build_requested_source_calibration_reports(source) is None


def test_raw_calibration_scoped_rates_and_complete_helper_ledgers(raw_source):
    result = build_requested_source_calibration_reports(raw_source)
    assert result is not None and not result.complete
    assert set(result.files) == {SCOPED_CALIBRATION_FILENAME,
                                 SCOPED_HELPER_CASHFLOWS_FILENAME,
                                 CALIBRATION_COVERAGE_FILENAME}
    manifest = json.loads(result.files[CALIBRATION_COVERAGE_FILENAME])
    assert "inflationCurve" in manifest["excluded_market_object_families"]
    assert "irVol" in manifest["excluded_market_object_families"]
    assert all(row["quote_status"] == "COMPUTED" for row in result.coverage)
    quotes = list(csv.DictReader(result.files[SCOPED_CALIBRATION_FILENAME].splitlines()))
    cashflows = list(csv.DictReader(result.files[SCOPED_HELPER_CASHFLOWS_FILENAME].splitlines()))
    assert len(quotes) == 2694
    assert len(cashflows) == 19027
    assert len({row["MarketObjectId"] for row in quotes}) == 24
    assert len({(row["MarketObjectId"], row["ResultId"], row["ResultKey1"],
                 row["ResultKey2"]) for row in quotes}) == len(quotes)
    for row in cashflows:
        assert float(row["PresentValue"]) == pytest.approx(
            float(row["Amount"]) * float(row["DiscountFactor"]), abs=0.0002)
    complete = {row["reference"].split("/")[-1] for row in result.coverage
                if row["cashflows_status"] == "COMPUTED"}
    assert {row["MarketObjectId"] for row in cashflows} <= complete
    assert all(row["cashflows_status"] == "COMPUTED" for row in result.coverage)
    assert manifest["cashflow_report_complete"] is False  # inflation ledgers excluded
    assert not (raw_source.parent.parent / "Output").exists()


def test_source_coverage_report_uses_original_native_ledger_schema():
    # Fresh native ORE is an optional independent test oracle, never read by
    # run() or any builder. Raw-only correctness is tested separately above.
    original = EXAMPLES / "Exposure/Input/ore_fx.xml"
    native_output = os.environ.get("INGOT_CALIBRATION_NATIVE_OUTPUT")
    if not native_output:
        pytest.skip("set INGOT_CALIBRATION_NATIVE_OUTPUT to freshly generated independent ORE reports")
    native = Path(native_output)
    if not original.exists() or not (native / MARKET_CALIBRATION_FILENAME).exists():
        pytest.skip("fresh independently generated ORE baseline unavailable")
    result = build_requested_source_calibration_reports(original)
    for scoped, full, key_fields in (
            (SCOPED_CALIBRATION_FILENAME, MARKET_CALIBRATION_FILENAME, 7),
            (SCOPED_HELPER_CASHFLOWS_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME, 8)):
        actual = list(csv.reader(result.files[scoped].splitlines()))
        with (native / full).open() as stream:
            expected = list(csv.reader(stream))
        ids = {row[1] for row in actual[1:]}
        assert actual[0] == expected[0]
        expected = [r for r in expected[1:] if r[0] == "yieldCurve" and r[1] in ids]
        assert len(actual) - 1 == len(expected)
        # Native market object traversal order can vary with the requesting
        # analytic; compare exact semantic keys, not incidental map ordering.
        by_key = {tuple(row[:key_fields]): row for row in expected}
        actual_keys = {tuple(row[:key_fields]) for row in actual[1:]}
        assert len(by_key) == len(expected) == len(actual_keys)
        assert set(by_key) == actual_keys
        for row in actual[1:]:
            ref = by_key[tuple(row[:key_fields])]
            assert len(row) == len(ref)
            for a, b in zip(row, ref):
                if a == b:
                    continue
                assert float(a) == pytest.approx(float(b), abs=1e-6, rel=0.0)


@pytest.mark.parametrize(("setup", "diagnostic"), [
    ("<Setup/>", "missing curveConfigFile"),
    ("", "one ORE Setup block is required"),
])
def test_lowercase_active_calibration_not_silently_ignored(tmp_path, setup, diagnostic):
    source = tmp_path / "ore.xml"
    source.write_text(f"""
    <ORE>{setup}<Analytics><Analytic type="curves"><Parameter name="active"> y </Parameter>
    <Parameter name="outputTodaysMarketCalibration">true</Parameter>
    </Analytic></Analytics></ORE>
    """)
    # No raw market files were supplied; this is an active requested report,
    # not an unrequested route that can quietly return None.
    # An absent Setup cannot bind input and output directories; with a
    # present Setup, absence of the market source remains the diagnostic.
    with pytest.raises(ValueError, match=diagnostic):
        build_requested_source_calibration_reports(source)


def _complete_curves_bundle(tmp_path, flag="true"):
    from ingot.adapters.original_cli_reports import OriginalCliReportBundle

    source = tmp_path / "ore.xml"
    source.write_text(f"""
    <ORE><Analytics><Analytic type="curves"><Parameter name="active"> y </Parameter>
    <Parameter name="outputTodaysMarketCalibration">{flag}</Parameter>
    </Analytic></Analytics></ORE>
    """)
    return OriginalCliReportBundle("curve_test", source.resolve(), "a"*64, ("curves",),
        {"curves.csv": "already computed"}, True, "test complete curves")


@pytest.mark.parametrize("returns_none", [True, False])
def test_requested_companion_failure_preserves_computed_files_but_blocks_complete(
        tmp_path, monkeypatch, returns_none):
    from ingot.adapters.report_inputs import source_calibration_publication as publication
    bundle = _complete_curves_bundle(tmp_path)

    def fail(_):
        if returns_none:
            return None
        raise ValueError("missing raw helper")

    monkeypatch.setattr(publication, "build_requested_source_calibration_reports", fail)
    result = publication.attach_source_calibration_reports(bundle)
    assert dict(result.reports) == dict(bundle.reports)
    assert not result.complete
    row = result.artifacts[-1]
    assert row["analytic"] == "curves" and row["requested"] is True
    assert row["status"] == "UNSUPPORTED" and row["blockers"]
    assert set(row["unavailable_native_outputs"]) == {
        MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME,
    }


def test_explicitly_disabled_companion_does_not_call_builder(tmp_path, monkeypatch):
    from ingot.adapters.report_inputs import source_calibration_publication as publication
    bundle = _complete_curves_bundle(tmp_path, "false")

    def fail(_):
        pytest.fail("inactive calibration companion must not call the builder")

    monkeypatch.setattr(publication, "build_requested_source_calibration_reports", fail)
    assert publication.attach_source_calibration_reports(bundle) is bundle


@pytest.mark.parametrize(("switch", "status"), [
    ("Y", "DEFERRED"), (" true ", "DEFERRED"), ("N", None),
    ("wrong", "UNSUPPORTED"), (None, None),
])
def test_linear_exposure_defers_explicit_native_calibration_without_curves(
        tmp_path, monkeypatch, switch, status):
    from ingot.adapters.original_cli_reports import OriginalCliReportBundle
    from ingot.adapters.report_inputs import source_calibration_publication as publication

    source = tmp_path / "ore.xml"
    flag = ("" if switch is None else
            f'<Parameter name="outputTodaysMarketCalibration">{switch}</Parameter>')
    source.write_text(f"""
    <ORE><Analytics><Analytic type="curves"><Parameter name="active">N</Parameter>
    {flag}</Analytic></Analytics></ORE>
    """)
    bundle = OriginalCliReportBundle(
        "exposure_linear_lgm_original", source, "a"*64, ("npv", "xva"),
        {"npv.csv": "pricing", "xva.csv": "exposure"}, True, "linear exposure",
        tuple({"name": name, "analytic": name, "status": "COMPLETE"}
              for name in ("npv", "xva")),
    )

    def fail(_):
        pytest.fail("must not build or publish an unverified calibration inventory")

    monkeypatch.setattr(publication, "build_requested_source_calibration_reports", fail)
    result = publication.attach_source_calibration_reports(bundle)
    assert dict(result.reports) == dict(bundle.reports)
    assert result.core_analytics_complete
    if status is None:
        assert result is bundle
    else:
        assert not result.complete
        artifact = result.artifacts[-1]
        assert artifact["name"] == "market_calibration"
        assert artifact["status"] == status
        assert artifact["output_files"] == ()
        assert set(artifact["unavailable_native_outputs"]) == {
            MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME,
        }


def test_special_helper_capture_uses_segment_roles_not_curve_names(raw_source, tmp_path):
    """Rename actual selected curve IDs without changing their helper economics.

    This specifically tests report capture from resolved live curves. It does
    not assert the legacy selected-market bootstrap can yet build renamed
    compounded/resettable recipes.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    from ingot.adapters.ore_market_selection import resolve_pricing_configuration
    from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements
    from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
    from ingot.adapters.report_inputs.source_calibration_build import _ordinary_evidence, _segment_evidence_builder
    from ingot.adapters.report_inputs.source_calibration_resettable import resettable_calibration_evidence
    from ingot.adapters.report_inputs.source_calibration_reports import _bound_sources
    from ingot.adapters.report_inputs.source_calibration_yield import YieldReportSelection

    _, asof, paths = _bound_sources(raw_source, raw_source.read_bytes())
    role = resolve_pricing_configuration(paths["marketConfigFile"], "default")
    empty = frozenset()
    selected = build_selected_exposure_market(paths, asof, {"pricing": role},
        ExposurePortfolioRequirements(empty,empty,empty,empty,empty,False), ())
    original_tree = ET.parse(paths["curveConfigFile"])
    conventions = ET.parse(paths["conventionsFile"]).getroot()
    renamed_ids = {"USD6M": "renamed-compounded-projection",
                   "USD-IN-EUR": "renamed-resettable-discount"}
    renamed_tree = ET.parse(paths["curveConfigFile"])
    for node in renamed_tree.getroot().iter():
        if node.text in renamed_ids:
            node.text = renamed_ids[node.text]
    renamed_file = tmp_path / "renamed-config.xml"
    renamed_tree.write(renamed_file)
    new_paths = dict(paths, curveConfigFile=renamed_file)
    renamed_curves = {ref.rsplit("/",1)[0] + "/" + renamed_ids.get(ref.rsplit("/",1)[-1],
                      ref.rsplit("/",1)[-1]): curve for ref, curve in selected.curves.items()}
    renamed_market = SimpleNamespace(curves=renamed_curves, spots=selected.spots, blockers={})

    def definition(tree, key):
        return next(node for node in tree.getroot().findall("./YieldCurves/YieldCurve")
                    if node.findtext("CurveId") == key)

    for old, new in renamed_ids.items():
        ref = f"Yield/USD/{old}"
        selection = YieldReportSelection("YieldCurves", old, ref)
        evidence = _ordinary_evidence(selection, paths, asof, selected,
            definition(original_tree, old), conventions)
        new_selection = replace(selection, market_key=new, reference=f"Yield/USD/{new}")
        actual = _ordinary_evidence(new_selection, new_paths, asof, renamed_market,
            definition(renamed_tree, new), conventions)
        assert actual.curve is evidence.curve
        assert actual.pillars == evidence.pillars
        assert actual.cashflows
        assert actual.cashflows == tuple(replace(group, curve_id=new) for group in evidence.cashflows)


        # A source quote mutation cannot be hidden by relabelling selected
        # curve evidence. Repricing the same live object must fail closed.
        key = evidence.pillars[-1].quote_key
        lines = paths["marketDataFile"].read_text().splitlines()
        changed = 0
        for i, line in enumerate(lines):
            fields = line.split()
            if len(fields) == 3 and fields[1] == key:
                fields[2] = str(float(fields[2]) + 1e-4)
                lines[i] = " ".join(fields)
                changed += 1
        assert changed == 1
        changed_market = tmp_path / (new + "-market.txt")
        changed_market.write_text("\n".join(lines) + "\n")
        builder = _segment_evidence_builder(definition(renamed_tree, new), conventions)
        kwargs = dict(reference=new_selection.reference, curve=actual.curve, asof=asof,
            paths=dict(new_paths, marketDataFile=changed_market), available_curves=renamed_curves,
            capture_cashflows=False)
        if builder is resettable_calibration_evidence:
            kwargs["selected_spots"] = selected.spots
        with pytest.raises(ValueError, match="does not reprice"):
            builder(**kwargs)
