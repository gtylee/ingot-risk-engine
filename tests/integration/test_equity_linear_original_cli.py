"""Public raw-XML INGOT versus a frozen and optionally fresh native ORE oracle."""
from __future__ import annotations

from copy import deepcopy
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_INPUT = _ROOT / "tests/fixtures/ore_equity_linear"
_GOLDEN = _ROOT / "tests/oracle_records/equity_linear"
_MANIFEST = json.loads((_GOLDEN / "manifest.json").read_text())
_FILES = {
    "npv.csv": (("#TradeId",), 3),
    "flows.csv": (("#TradeId", "LegNo", "CashflowNo", "PayDate", "FlowType"), 3),
    "sensitivity.csv": (("#TradeId", "IsPar", "Factor_1", "Factor_2"), 15),
    "scenario.csv": (("#TradeId", "Factor", "Up/Down"), 30),
    "sensitivity_config.csv": (("#Key",), 13),
}


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _stage(case: Path, *, holdout: bool = False) -> None:
    shutil.copytree(_INPUT / "Input", case / "Input")
    if holdout:
        for file in (_INPUT / "holdout").iterdir():
            shutil.copyfile(file, case / "Input" / file.name)
    assert not (case / "Output").exists()
    assert not (case / "ExpectedOutput").exists()


def _ingot(case: Path):
    # Test a fresh process on raw inputs only, not the in-process bundle builder.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore.xml"], cwd=case, env=env,
        capture_output=True, text=True, check=False, timeout=30)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _keyed(path: Path, keys: tuple[str, ...]):
    rows = _rows(path)
    identified = {tuple(row[name] for name in keys): row for row in rows}
    assert len(identified) == len(rows)
    return tuple(rows[0]), identified


def _compare_reports(output: Path, golden: Path, *, counts: dict[str, int] | None = None):
    tol = _MANIFEST["absolute_tolerances"]
    counts = counts or {}
    mappings = {
        "npv.csv": {name: tol["npv"] for name in (
            "MaturityTime", "NPV", "NPV(Base)", "Notional", "Notional(Base)")},
        "flows.csv": {
            "Amount": tol["cashflow_amount"], "DiscountFactor": tol["cashflow_df"],
            "PresentValue": tol["cashflow_pv"], "PresentValue(Base)": tol["cashflow_pv"],
            "FXRate(Local-Base)": tol["cashflow_df"],
        },
        "sensitivity.csv": {
            **{name: tol["scenario_npv_delta_gamma"] for name in (
                "Base NPV", "Delta", "Gamma", "Base NPV(Trade)", "Delta(Trade)", "Gamma(Trade)")},
            "ShiftSize_1": tol["shift_amount"], "ShiftSize_2": tol["shift_amount"],
        },
        "scenario.csv": {
            **{name: tol["scenario_npv_delta_gamma"] for name in ("Base NPV", "Scenario NPV", "Difference")},
            "ShiftSize_1": tol["shift_amount"],
        },
        "sensitivity_config.csv": {"BaseValue": tol["shift_amount"], "ShiftSize": tol["shift_amount"]},
    }
    for report, (key, count) in _FILES.items():
        fields, actual = _keyed(output / report, key)
        expected_fields, expected = _keyed(golden / report, key)
        assert fields == expected_fields
        assert actual.keys() == expected.keys()
        assert len(actual) == counts.get(report, count)
        for identity, row in actual.items():
            for field, value in row.items():
                target = expected[identity][field]
                if field in mappings[report] and value != "#N/A" and target != "#N/A":
                    assert float(value) == pytest.approx(float(target), abs=mappings[report][field], rel=0), (
                        report, identity, field, value, target)
                else:
                    assert value == target, (report, identity, field, value, target)


def test_native_equity_fixture_and_reports_are_frozen():
    for directory, group in ((_INPUT, "inputs"), (_GOLDEN, "reports")):
        assert {name: _sha(directory / name) for name in _MANIFEST[group]} == _MANIFEST[group]


@pytest.mark.parametrize("holdout", [False, True], ids=("six-month", "different-market-one-year"))
def test_ordinary_raw_equity_cli_matches_pinned_engine(tmp_path, holdout):
    _stage(tmp_path, holdout=holdout)
    result = _ingot(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "Output"
    _compare_reports(output, _GOLDEN / "holdout" if holdout else _GOLDEN)
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["capability"] == "equity_linear_deterministic"
    assert manifest["complete"] is True and manifest["core_analytics_complete"] is True
    assert set(manifest["requested_analytics"]) == {"npv", "sensitivity", "cashflow"}
    assert set(manifest["computed_report_files"]) == set(_FILES)

    # Locks in the economic distinctions, not just the number of populated rows.
    rows = _rows(output / "sensitivity.csv")
    for prefix in ("EquitySpot", "DividendYield", "EquityVolatility"):
        active = [row for row in rows if row["Factor_1"].startswith(prefix + "/")]
        assert active and sum(float(row["Delta"]) for row in active) != 0.0
        assert {row["#TradeId"] for row in active} == (
            {"CALL", "PUT"} if prefix == "EquityVolatility" else {"CALL", "PUT", "FWD-SHORT"})
    assert all(row["#TradeId"] != "FWD-SHORT" for row in _rows(output / "flows.csv"))
    premium = next(row for row in _rows(output / "flows.csv") if row["FlowType"] == "Premium")
    assert (premium["#TradeId"], premium["PayDate"], float(premium["Amount"])) == (
        "CALL", "2025-03-04", -123.45)


@pytest.mark.parametrize(("file", "before", "after", "message"), [
    ("ore.xml", '<Parameter name="sensitivity">default', '<Parameter name="sensitivity">wrong',
     "explicit sensitivity market configuration"),
    ("pricingengine.xml", "AnalyticEuropeanEngine", "BaroneAdesiWhaleyApproximationEngine",
     "unsupported pricing engine"),
    ("portfolio.xml", "<Settlement>Cash</Settlement>", "<Settlement>Physical</Settlement>",
     "cash settlement"),
    ("portfolio.xml", "<Style>European</Style>", "<Style>european</Style>",
     "requires native European style"),
    ("sensitivity.xml", "<ShiftScheme>Forward", "<ShiftScheme>forward",
     "requires native forward absolute spelling"),
    ("portfolio.xml", "<StrikeCurrency>USD</StrikeCurrency>", "<StrikeCurrency>GBP</StrikeCurrency>",
     "same-currency strike"),
    ("portfolio.xml", "<PayDate>2025-03-04</PayDate>", "<PayDate>2025-03-05</PayDate>",
     "exact maturity and premium nodes"),
    ("portfolio.xml", "<PayDate>2025-03-04</PayDate>", "<PayDate>2025-02-04</PayDate>",
     "premium date must be future"),
    ("curveconfig.xml", "<Dimension>ATM</Dimension>", "<Dimension>Smile</Dimension>",
     "ATM lognormal vol"),
    ("todaysmarket.xml", "Yield/USD/EQ-CARRY-USD", "Yield/USD/PAY-USD",
     "separate confirmed forecast and payment roles"),
    ("todaysmarket.xml", "<TodaysMarket>",
     '<TodaysMarket><IndexForwardingCurves id="different"><Index name="EQ-CARRY-USD">Yield/USD/PAY-USD</Index>'
     '</IndexForwardingCurves><Configuration id="default"><IndexForwardingCurvesId>different</IndexForwardingCurvesId></Configuration>',
     "ambiguous index forwarding alias"),
    ("simulation.xml", "<SimulateDividendYield>true", "<SimulateDividendYield>false",
     "requires explicit dividend and ATM-vol nodes"),
])
def test_outside_equity_scope_fails_before_any_economic_report(tmp_path, file, before, after, message):
    _stage(tmp_path)
    raw = tmp_path / "Input" / file
    text = raw.read_text()
    assert before in text
    raw.write_text(text.replace(before, after, 1))
    result = _ingot(tmp_path)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert not any((tmp_path / "Output" / name).exists() for name in _FILES)


def test_equity_curve_bucket_labels_use_native_period_spelling(tmp_path):
    _stage(tmp_path)
    for file in ("simulation.xml", "sensitivity.xml"):
        path = tmp_path / "Input" / file
        path.write_text(path.read_text().replace(">1M,6M,1Y,2Y<", ">01M,06M,01Y,02Y<"))
    result = _ingot(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    _compare_reports(tmp_path / "Output", _GOLDEN)


def test_base_pricing_does_not_require_sensitivity_files(tmp_path):
    _stage(tmp_path)
    source = tmp_path / "Input/ore.xml"
    tree = ET.parse(source)
    tree.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = "N"
    tree.write(source, encoding="unicode")
    for name in ("simulation.xml", "sensitivity.xml"):
        (tmp_path / "Input" / name).unlink()
    result = _ingot(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("npv.csv", "flows.csv"):
        assert (tmp_path / "Output" / name).read_bytes() == (_GOLDEN / name).read_bytes()
    assert not (tmp_path / "Output/sensitivity.csv").exists()


def _perturb(case: Path, quote_id: str, bump: float) -> None:
    path = case / "Input/marketdata.txt"
    raw = [line.split() for line in path.read_text().splitlines()]
    matching = [row for row in raw if row[1] == quote_id]
    assert len(matching) == 1
    matching[0][2] = format(float(matching[0][2]) + bump, ".10f")
    path.write_text("".join(" ".join(row) + "\n" for row in raw))


def _local_npvs(output: Path) -> dict[str, float]:
    return {row["#TradeId"]: float(row["NPV"]) for row in _rows(output / "npv.csv")}


_PERTURBATIONS = (
    ("ZERO/RATE/USD/PAY-USD/A365/1M", 0.004, {"CALL"}),
    ("ZERO/RATE/USD/PAY-USD/A365/6M", 0.004, {"CALL", "FWD-SHORT", "PUT"}),
    ("ZERO/RATE/USD/EQ-CARRY-USD/A365/6M", 0.003, {"CALL", "FWD-SHORT", "PUT"}),
    ("EQUITY_DIVIDEND/RATE/ACME/USD/1Y", 0.002, {"CALL", "FWD-SHORT", "PUT"}),
    ("EQUITY_OPTION/RATE_LNVOL/ACME/USD/6M/ATMF", 0.03, {"CALL", "PUT"}),
    ("EQUITY/PRICE/ACME/USD", 1.25, {"CALL", "FWD-SHORT", "PUT"}),
)


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1", reason="fresh native ORE opt-in")
def test_fresh_native_equity_and_independent_raw_role_perturbations(tmp_path):
    executable = Path(os.environ["INGOT_ORE_EXECUTABLE"])
    assert _sha(executable) == _MANIFEST["oracle_executable_sha256"]
    base = _local_npvs(_GOLDEN)
    for index, perturbation in enumerate((None, None, *_PERTURBATIONS)):
        holdout = index == 1
        native = tmp_path / f"native{index}"
        ingot = tmp_path / f"ingot{index}"
        _stage(native, holdout=holdout)
        _stage(ingot, holdout=holdout)
        if perturbation is not None:
            quote_id, shift, expected = perturbation
            _perturb(native, quote_id, shift)
            _perturb(ingot, quote_id, shift)
        subprocess.run([str(executable), "Input/ore.xml"], cwd=native, check=True,
                       capture_output=True, text=True, timeout=30)
        result = _ingot(ingot)
        assert result.returncode == 0, result.stdout + result.stderr
        output = ingot / "Output"
        native_output = native / "Output"
        if perturbation is None:
            frozen = _GOLDEN / "holdout" if holdout else _GOLDEN
            for report in _FILES:
                assert (native_output / report).read_bytes() == (frozen / report).read_bytes()
            _compare_reports(output, native_output)
        else:
            reference = _local_npvs(native_output)
            assert set(reference) == set(base)
            assert {key for key in reference if abs(reference[key] - base[key]) > 1e-5} == expected
            assert _local_npvs(output) == pytest.approx(reference, abs=_MANIFEST["absolute_tolerances"]["npv"], rel=0)


_NAMESPACE = _MANIFEST["namespace_replay"]
_SOL_ROW_COUNTS = {"flows.csv": 4, "sensitivity.csv": 16, "scenario.csv": 32}


def _stage_namespace(case: Path, arm: str) -> None:
    _stage(case)
    for overlay in (_INPUT / "sol_holdout").iterdir():
        shutil.copyfile(overlay, case / "Input" / overlay.name)
    if arm in {"non_index_alias", "index_alias", "index_alias_ordinary_only"}:
        alias = _NAMESPACE["non_index_alias" if arm == "non_index_alias" else "index_alias"]
        for file in ("curveconfig.xml", "marketdata.txt", "todaysmarket.xml", "simulation.xml", "sensitivity.xml"):
            path = case / "Input" / file
            path.write_text(path.read_text().replace("EQ-CARRY-USD", alias))
    if arm.endswith("_ordinary_only"):
        source = case / "Input/ore.xml"
        tree = ET.parse(source)
        tree.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = "N"
        tree.write(source, encoding="unicode")
    if arm == "mapped_forecast_spec":
        source = case / "Input/todaysmarket.xml"
        root = ET.parse(source).getroot()
        additions = ET.SubElement(root, "IndexForwardingCurves", id="default")
        ET.SubElement(additions, "Index", name="USD-SOFR").text = "Yield/USD/EQ-CARRY-USD"
        ET.ElementTree(root).write(source, encoding="unicode")
    if "_yield_" in arm:
        _stage_yield_aliases(case, arm)


def _stage_yield_aliases(case: Path, arm: str) -> None:
    """Make only source selector edits, with the economic forecast unchanged."""
    source = case / "Input/todaysmarket.xml"
    tree = ET.parse(source)
    root = tree.getroot()
    default = root.find("./YieldCurves[@id='default']")
    forecast = "Yield/USD/EQ-CARRY-USD"
    if arm.startswith("extra_yield_alias"):
        alias = "ZZZ_ALIAS" if arm.endswith("_late") else "AAA_ALIAS"
        ET.SubElement(default, "YieldCurve", name=alias).text = forecast
    else:
        selected = deepcopy(default)
        selected.set("id", "desk-yields")
        root.append(selected)
        configuration = ET.SubElement(root, "Configuration", id="desk")
        ET.SubElement(configuration, "YieldCurvesId").text = "desk-yields"
        if arm != "duplicate_unused_yield_section":
            entry = case / "Input/ore.xml"
            run = ET.parse(entry)
            for parameter in run.findall("./Markets/Parameter"):
                parameter.text = "desk"
            run.write(entry, encoding="unicode")
        if arm in {"duplicate_selected_yield_alias", "duplicate_unused_yield_section"}:
            ET.SubElement(selected, "YieldCurve", name="AAA_ALIAS").text = forecast
        if arm == "duplicate_default_yield_alias_shadowed":
            ET.SubElement(default, "YieldCurve", name="AAA_ALIAS").text = forecast
            ET.SubElement(selected, "YieldCurve", name="AAA_ALIAS").text = "Yield/USD/PAY-USD"
    tree.write(source, encoding="unicode")


_YIELD_ALIAS_REQUIRED = {
    "extra_yield_alias_early": "default",
    "extra_yield_alias_late": "default",
    "duplicate_selected_yield_alias": "desk",
    "duplicate_default_yield_alias_shadowed": "default",
}


@pytest.mark.parametrize("arm", tuple(_NAMESPACE["native_report_rows"]))
def test_equity_forecast_namespace_preserves_ordinary_pricing_or_fails_closed(tmp_path, arm):
    _stage_namespace(tmp_path, arm)
    result = _ingot(tmp_path)
    output = tmp_path / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    golden = _GOLDEN / "sol_holdout"
    failures = {
        "index_alias": "index namespace",
        "mapped_forecast_spec": "also mapped as an index",
        **{case: f"in configuration {config!r}: expected only"
           for case, config in _YIELD_ALIAS_REQUIRED.items()},
    }
    if arm in failures:
        expected = failures[arm]
        assert result.returncode != 0 and expected in result.stdout + result.stderr
        assert manifest["complete"] is False and manifest["core_analytics_complete"] is False
        assert not any((output / report).exists() for report in _FILES)
        return

    assert result.returncode == 0, result.stdout + result.stderr
    assert manifest["complete"] is True and manifest["core_analytics_complete"] is True
    for report in ("npv.csv", "flows.csv"):
        assert (output / report).read_bytes() == (golden / report).read_bytes()
    if arm.endswith("_ordinary_only"):
        assert set(manifest["computed_report_files"]) == {"npv.csv", "flows.csv"}
        return
    if arm == "non_index_alias":
        golden = tmp_path / "expected"
        shutil.copytree(_GOLDEN / "sol_holdout", golden)
        for report in ("sensitivity.csv", "scenario.csv", "sensitivity_config.csv"):
            path = golden / report
            path.write_text(path.read_text().replace("EQ-CARRY-USD", _NAMESPACE["non_index_alias"]))
    _compare_reports(output, golden, counts=_SOL_ROW_COUNTS)


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1", reason="fresh native ORE opt-in")
@pytest.mark.parametrize(("arm", "counts"), tuple(_NAMESPACE["native_report_rows"].items()))
def test_fresh_native_forecast_namespace_receipt(tmp_path, arm, counts):
    executable = Path(os.environ["INGOT_ORE_EXECUTABLE"])
    assert _sha(executable) == _MANIFEST["oracle_executable_sha256"]
    _stage_namespace(tmp_path, arm)
    subprocess.run([str(executable), "Input/ore.xml"], cwd=tmp_path, check=True,
                   capture_output=True, text=True, timeout=30)
    output = tmp_path / "Output"
    frozen = _GOLDEN / "sol_holdout"
    for report, count in zip(_NAMESPACE["report_order"], counts, strict=True):
        path = output / report
        if count is None:
            assert not path.exists()
            continue
        assert len(_rows(path)) == count
        if (report in {"npv.csv", "flows.csv"}
                or arm in {"sol_holdout", "extra_yield_alias_late", "unique_selected_yield_alias",
                           "duplicate_selected_yield_alias", "duplicate_unused_yield_section"}):
            assert path.read_bytes() == (frozen / report).read_bytes()
        elif arm == "index_alias":
            assert path.read_bytes() == (_GOLDEN / "index_namespace" / report).read_bytes()
        elif arm == "non_index_alias":
            assert path.read_text() == (frozen / report).read_text().replace(
                "EQ-CARRY-USD", _NAMESPACE["non_index_alias"])
