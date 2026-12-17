import math
from datetime import date

import pytest
from pathlib import Path
import importlib.util
import json
import xml.etree.ElementTree as ET

from ingot.validation.fast import (
    CaseSpec, CapabilityResult, EngineSpec, MetricComparison, Provenance,
    TimingResult, Status, bond_price, compare_numeric, fx_forward, h_function,
    numeraire, zeta_function, REPORT_SCHEMAS,
)
from ingot.reports.ore_csv_schema import NPV_COLUMNS
from ingot.simulation import LGM1F, LGMParams
from ingot.validation.compare import ComparisonError, compare_csv
_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/compare_pythonore.py"
_SPEC = importlib.util.spec_from_file_location("compare_pythonore", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
compare_report, guard_input_tree = _MODULE.compare_report, _MODULE.guard_input_tree
_BENCH_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/benchmark_pythonore.py"
_BENCH_SPEC = importlib.util.spec_from_file_location("benchmark_pythonore", _BENCH_SCRIPT)
_BENCH = importlib.util.module_from_spec(_BENCH_SPEC)
_BENCH_SPEC.loader.exec_module(_BENCH)


def test_analytic_lgm_functions_have_independent_closed_form_targets():
    assert h_function(0) == 0
    assert h_function(1) == pytest.approx(1 - math.exp(-1), abs=1e-15)
    model = LGM1F(LGMParams.constant(.2, .03))
    expected = .2**2 * 3
    assert zeta_function(.2, 3) == pytest.approx(expected)
    assert model.zeta(3) == pytest.approx(expected)
    assert zeta_function(.2, 3, scaling=1.1) == pytest.approx(expected / 1.1**2)


def test_bond_numeraire_and_fx_carry_identities():
    p = bond_price(.98, .7, .01, .002)
    assert numeraire(.98, .7, .01, .002) * p == pytest.approx(1)
    assert fx_forward(1.2, .95, .98) == pytest.approx(1.2*.98/.95)


def test_numeric_gate_uses_declared_tolerance_and_identity():
    result = compare_numeric("NPV", 100.0, 100.0 + 1e-9, unit="EUR", identity={"trade": "T1"})
    assert result.status == Status.PASS
    assert result.identity == {"trade": "T1"}
    assert compare_numeric("NPV", 100, 100.1, unit="EUR", identity={}).status == Status.FAIL


def test_versioned_records_are_constructible():
    assert CaseSpec("x").version == EngineSpec("e", "1").version == 1
    assert CapabilityResult("fx", Status.UNSUPPORTED).status is Status.UNSUPPORTED
    assert MetricComparison("x", Status.PASS, 1, 1, 0, 1e-12, "EUR", {}).version == 1
    assert Provenance("x", "e", "1", "abc", "hash", (), {}, {}, {}).version == 1
    assert TimingResult("compute", Status.PASS, (), None, None, None, {}, {}).version == 1


def test_csv_contract_rejects_missing_duplicate_value_and_schema_mutations(tmp_path):
    ref = tmp_path / "ref.csv"
    got = tmp_path / "got.csv"
    header = ",".join(REPORT_SCHEMAS["npv"].columns)
    def row(trade_id, currency="EUR", npv="1.0"):
        values = {c: "" for c in REPORT_SCHEMAS["npv"].columns}
        values.update({"#TradeId": str(trade_id), "TradeType": "Swap", "Maturity": "2030-01-01",
                       "MaturityTime": "4.0", "NPV": npv, "NpvCurrency": currency,
                       "NPV(Base)": npv, "BaseCurrency": "EUR", "Notional": "1000",
                       "NotionalCurrency": currency, "Notional(Base)": "1000",
                       "NettingSet": "NS1", "CounterParty": "CP1"})
        return ",".join(values[c] for c in REPORT_SCHEMAS["npv"].columns)
    ref.write_text(header+"\n"+row(101)+"\n"+row(202,"USD","2.0")+"\n")
    got.write_text(header+"\n"+row(101)+"\n"+row(202,"USD","2.0")+"\n")
    compare_report(ref, got, "NPV")
    compare_report(ref, got, "npv")
    for candidate in (
        header+"\n"+row(101)+"\n",
        header+"\n"+row(101)+"\n"+row(101)+"\n"+row(202,"USD","2.0")+"\n",
        header+"\n"+row(101)+"\n"+row(303,"USD","2.0")+"\n",
        header+"\n"+row(101,"GBP")+"\n"+row(202,"USD","2.0")+"\n",
        header+",UndeclaredNumeric\n"+row(101)+",1\n"+row(202,"USD","2.0")+",2\n",
    ):
        got.write_text(candidate)
        with pytest.raises(ComparisonError):
            compare_report(ref, got, "NPV")


def test_csv_contract_rejects_row_order_and_undeclared_analytic(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    header = ",".join(REPORT_SCHEMAS["npv"].columns)
    def row(trade_id, currency, npv):
        return ",".join({"#TradeId": str(trade_id), "TradeType": "Swap", "Maturity": "2030-01-01",
                         "MaturityTime": "4.0", "NPV": str(npv), "NpvCurrency": currency,
                         "NPV(Base)": str(npv), "BaseCurrency": "EUR", "Notional": "1000",
                         "NotionalCurrency": currency, "Notional(Base)": "1000",
                         "NettingSet": "NS1", "CounterParty": "CP1"}[c]
                         for c in REPORT_SCHEMAS["npv"].columns)
    a.write_text(header+"\n"+row(101,"EUR",1)+"\n"+row(202,"USD",2)+"\n")
    b.write_text(header+"\n"+row(202,"USD",2)+"\n"+row(101,"EUR",1)+"\n")
    # Identity based comparison is order independent while preserving row keys.
    compare_report(a, b, "NPV")
    with pytest.raises(NotImplementedError):
        compare_report(a, b, "SurpriseAnalytic")


def test_flow_contract_checks_numeric_cashflow_keys_and_multiplicity(tmp_path):
    schema = REPORT_SCHEMAS["cashflow"]
    def row(cashflow_no):
        values = {c: "#N/A" for c in schema.columns}
        values.update({"#TradeId": "17", "Type": "Swap", "CashflowNo": str(cashflow_no), "LegNo": "1",
                       "PayDate": "2027-01-01", "FlowType": "Interest", "Amount": "1.0000",
                       "Currency": "EUR", "Coupon": "0.02", "Accrual": "0.5",
                       "AccrualStartDate": "2026-07-01", "AccrualEndDate": "2027-01-01",
                       "AccruedAmount": "0", "fixingDate": "2026-06-29", "fixingValue": "0.02",
                       "Notional": "100", "DiscountFactor": "0.98", "PresentValue": "0.98",
                       "FXRate(Local-Base)": "1", "PresentValue(Base)": "0.98", "BaseCurrency": "EUR"})
        return ",".join(values[c] for c in schema.columns)
    header = ",".join(schema.columns)
    left, right = tmp_path / "left.csv", tmp_path / "right.csv"
    left.write_text(header + "\n" + row(10) + "\n")
    right.write_text(header + "\n" + row(10) + "\n")
    compare_report(left, right, "cashflow")
    right.write_text(header + "\n" + row(11) + "\n")
    with pytest.raises(ComparisonError):
        compare_report(left, right, "cashflow")
    right.write_text(header + "\n" + row(10) + "\n" + row(10) + "\n")
    with pytest.raises(ComparisonError):
        compare_report(left, right, "cashflow")


def test_aggregate_severity_is_order_independent_and_fail_closed():
    statuses = ["UNSUPPORTED", "PASS", "FAIL", "DIAGNOSTIC_ONLY"]
    for order in (statuses, list(reversed(statuses)), [statuses[i] for i in (1, 3, 0, 2)]):
        assert _MODULE.aggregate_status(order) == "FAIL"
    assert _MODULE.aggregate_status(["PASS", "UNSUPPORTED"]) == "UNSUPPORTED"
    assert _MODULE.aggregate_status([]) == "FAIL"


def test_report_gate_rejects_empty_expected_reports(tmp_path):
    schema = REPORT_SCHEMAS["npv"]
    header = ",".join(schema.columns) + "\n"
    left, right = tmp_path / "left.csv", tmp_path / "right.csv"
    left.write_text(header)
    right.write_text(header)
    with pytest.raises(ComparisonError, match="report is empty"):
        compare_report(left, right, "NPV")


def test_report_schemas_are_complete_and_versioned_from_serializer():
    from ingot.reports.ore_csv_schema import FLOW_COLUMNS
    assert REPORT_SCHEMAS["npv"].columns == NPV_COLUMNS
    assert REPORT_SCHEMAS["cashflow"].columns == FLOW_COLUMNS
    for schema in REPORT_SCHEMAS.values():
        assert schema.version == 1
        assert set(schema.keys).isdisjoint(schema.numeric)
        assert set(schema.integer_fields).issubset(schema.columns)
        assert set(schema.integer_fields).isdisjoint(schema.numeric)
        typed = set(schema.typed_value or ())
        assert (set(schema.keys) | set(schema.numeric) | typed
                | set(schema.integer_fields)
                | set(schema.to_dict()["exact_fields"]) == set(schema.columns))
        assert all(field.atol >= 0 and field.rtol >= 0 for field in schema.numeric.values())


def test_input_guard_rejects_path_escape(tmp_path):
    root = tmp_path / "run"
    (root / "Input").mkdir(parents=True)
    (root / "Input/ore.xml").write_text(
        '<ORE><Setup><Parameter name="marketDataFile">../../../etc/passwd</Parameter></Setup></ORE>')
    with pytest.raises(ValueError, match="unsafe Setup"):
        guard_input_tree(root)


def test_input_guard_confines_configured_input_and_output_roots(tmp_path):
    root = tmp_path / "run"
    (root / "Input").mkdir(parents=True)
    (root / "Input/quotes.csv").write_text("quote,value\n")
    ore = root / "Input/ore.xml"
    ore.write_text(
        '<ORE><Setup><Parameter name="inputPath">Input</Parameter>'
        '<Parameter name="outputPath">Output/reports</Parameter>'
        '<Parameter name="marketDataFile">quotes.csv</Parameter></Setup></ORE>')
    dependencies = guard_input_tree(root)
    assert {d["parameter"]: d["path"] for d in dependencies}["inputPath"] == "Input"
    assert {d["parameter"]: d["path"] for d in dependencies}["outputPath"] == "Output/reports"

    for name, value in (("inputPath", "../outside"), ("outputPath", "../outside")):
        ore.write_text(
            '<ORE><Setup><Parameter name="inputPath">Input</Parameter>'
            '<Parameter name="outputPath">Output</Parameter>'
            f'<Parameter name="{name}">{value}</Parameter></Setup></ORE>')
        with pytest.raises(ValueError, match=f"Setup/{name}"):
            guard_input_tree(root)


def test_generated_report_lookup_rejects_symlink_and_unsafe_name(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "npv.csv").write_text("a\n1\n")
    assert _MODULE.find_file(reports, "npv.csv").is_file()
    with pytest.raises(ValueError, match="invalid generated report filename"):
        _MODULE.find_file(reports, "../npv.csv")
    (reports / "alias.csv").symlink_to(reports / "npv.csv")
    with pytest.raises(ValueError, match="symlinks"):
        _MODULE.find_file(reports, "npv.csv")


def test_benchmark_grid_uses_canonical_curve_clock_and_exact_dates():
    spec = _BENCH._workload_spec(1000, 60, 10)
    dates, times = _BENCH._calendar_model_grid(60)
    curve = _BENCH._continuous_curve_for_workload(spec)
    assert tuple(spec["calendar_dates"]) == tuple(d.isoformat() for d in dates)
    assert tuple(spec["model_times_years"]) == times
    assert tuple(curve.time_from_date(d) for d in dates) == times
    assert spec["workload"]["conditional_bond_queries"] == 10
    assert json.loads(json.dumps(spec)) == spec


def test_raw_eur_component_manifest_is_closed_and_verified():
    import hashlib
    from ingot.adapters.scenario_inputs.orchestration import price_raw_eur_swap_scenarios

    repo = Path(__file__).resolve().parents[3]
    manifest = json.loads((repo / "tests/fixtures/fast_validation/raw_eur_component_manifest.json").read_text())
    assert manifest["source_commit"] == "41459e964020be3fbddb5470dde0b05f6cceb7ed"
    entry = repo / manifest["entrypoint"]
    files = {item["path"]: item for item in manifest["files"]}
    assert manifest["entrypoint"] in files
    for relative, item in files.items():
        assert hashlib.sha256((repo / relative).read_bytes()).hexdigest() == item["sha256"]

    ore = ET.parse(entry).getroot()
    setup = {item.get("name"): (item.text or "").strip()
             for item in ore.findall("./Setup/Parameter")}
    declared = {value for key, value in setup.items()
                if key.lower().endswith("file") and key != "logFile" and value}
    assert declared == {Path(item["path"]).name for item in manifest["files"]
                        if item["path"] != manifest["entrypoint"]}

    claims = manifest["verified_components"]
    result = price_raw_eur_swap_scenarios(
        entry,
        model_params=LGMParams.constant(0.0, .03),
        observation_dates=(date.fromisoformat(claims["asof_date"]), date(2031, 1, 7)),
        path_count=4,
        seed=17,
        run_id="raw-eur-component-manifest",
    )
    assert result.market_snapshot.asof == date.fromisoformat(claims["asof_date"])
    assert result.market_snapshot.base_currency == claims["base_currency"]
    assert dict(result.market_snapshot.currency_discount_curves) == claims["discount_curves"]
    assert dict(result.market_snapshot.index_forward_curves) == claims["index_forward_curves"]
    assert dict(result.market_snapshot.quote_values) == {
        item["quote_id"]: item["value"] for item in claims["quote_values"]
    }
    assert {quote for quote, _ in result.market_snapshot.curve_quotes["EUR6M"]} == {
        item["quote_id"] for item in claims["quote_values"]
    }
    assert (result.market_snapshot.currency_discount_curves["EUR"]
            == result.market_snapshot.index_forward_curves["EUR-EURIBOR-6M"]
            == claims["discount_and_index_share_curve_id"])
    assert result.trade_id == claims["portfolio"]["trade_id"]
    assert {spec.currency for spec in result.specs} == {claims["portfolio"]["fixed_currency"]}
    assert any(spec.fixed_rate is not None for spec in result.specs)
    assert {spec.index for spec in result.specs if spec.index is not None} == {
        claims["portfolio"]["floating_index"]
    }
    assert len(result.market_snapshot.currency_discount_curves) == 1
    assert len(result.specs) > 10
    actual_fixings = {
        (trade_id, leg_no, cashflow_no): value
        for (trade_id, leg_no, cashflow_no), value in result.observed_fixings.items()
    }
    expected_fixings = {
        (item["trade_id"], item["leg_no"], item["cashflow_no"]): item["value"]
        for item in claims["observed_fixings"]
    }
    assert actual_fixings == expected_fixings
    assert result.paths.identity.run_id == "raw-eur-component-manifest"
    assert math.isfinite(result.npv_t0)


def test_staging_rejects_symlinks(tmp_path):
    source=tmp_path/"source"; (source/"Input").mkdir(parents=True)
    (source/"Input/ore.xml").write_text("<ORE />")
    (source/"Input/linked.xml").symlink_to(source/"Input/ore.xml")
    with pytest.raises(ValueError, match="symlinks"):
        _MODULE.stage(source,tmp_path/"stage")


def test_ported_pythonore_raw_fixture_manifest_and_xml_are_complete():
    root = Path(__file__).resolve().parents[2] / "fixtures/fast_validation/pythonore_ported"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["source_commit"] == "e2dff507ce68d30a8f23aa067f4a7112270bf635"
    assert manifest["upstream_ore_commit"] == "bf423b2bfe863914618ff8062a28c58038a0d0ab"
    assert len(manifest["cases"]) == 6
    imports=[x for x in manifest["files"] if x["source_class"]=="pythonore_import"]
    assert len(imports)==46
    assert sum(x["upstream_ore_match"] for x in imports)==46
    assert len(manifest["unresolved_modified_files"])==7
    for case in manifest["cases"]:
        case_root = root / case["case_id"]
        if case["dependency_closed"]:
            assert (case_root / case["entrypoint"]).is_file()
            assert case["classification"] == "imported_seed"
        else:
            assert case["classification"] == "partial_source_reference"
            assert not (case_root / case["original_entrypoint"]).exists()
        assert case["runnable_in_fast_harness"] is False
        for xml in case_root.rglob("*.xml"):
            ET.parse(xml)
        assert not any("ExpectedOutput" in p.parts or "OreReference" in p.parts
                       for p in case_root.rglob("*"))
        if case["dependency_closed"]:
            guard_input_tree(case_root, case["entrypoint"])
    for file_record in manifest["files"]:
        path=root/file_record["path"]
        import hashlib
        assert hashlib.sha256(path.read_bytes()).hexdigest()==file_record["sha256"]


def test_synthetic_eur_request_rejects_unsupported_active_analytics(tmp_path):
    import shutil
    from ingot.adapters.ore_input import read_request
    from ingot.errors import UnsupportedInputError

    repo = Path(__file__).resolve().parents[3]
    fixtures = repo / "tests/fixtures/fast_validation"
    manifest = json.loads((fixtures / "raw_eur_component_manifest.json").read_text())
    entry = repo / manifest["entrypoint"]
    staged = tmp_path / "Input"
    shutil.copytree(entry.parent, staged)
    request = staged / entry.name
    configuration = ET.parse(request)
    analytics = configuration.getroot().find("Analytics")
    assert analytics is not None
    curves = ET.SubElement(analytics, "Analytic", type="curves")
    ET.SubElement(curves, "Parameter", name="active").text = "Y"
    configuration.write(request)

    with pytest.raises(UnsupportedInputError,
                       match="active analytic 'curves' is outside the initial pricing slice"):
        read_request(request)


def test_unresolved_fixture_files_are_excluded_from_archive_and_sdist():
    repo = Path(__file__).resolve().parents[3]
    fixture_root = repo / "tests/fixtures/fast_validation/pythonore_ported"
    manifest = json.loads((fixture_root / "manifest.json").read_text())
    paths = {f"tests/fixtures/fast_validation/pythonore_ported/{item['path']}"
             for item in manifest["unresolved_modified_files"]}
    archive_rules = set((repo / ".gitattributes").read_text().splitlines())
    sdist_rules = set((repo / "MANIFEST.in").read_text().splitlines())
    assert len(paths) == 7
    assert all(not (repo / path).exists() for path in paths)
    assert archive_rules == {f"{path} export-ignore" for path in paths}
    assert sdist_rules == {f"exclude {path}" for path in paths}
