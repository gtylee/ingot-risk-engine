"""Run ordinary equity partition against independent pinned ORE from raw public files."""
from __future__ import annotations

import csv
from io import StringIO
from math import ulp
import os
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.market_risk_equity_ordinary import (
    price_market_risk_ordinary_equity_options,
)
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report

from tests.integration.test_native_market_risk_equity import _archive_raw, _SOURCE


_REPORT_FILES = (
    ("npv", ("#TradeId",)),
    ("flows", ("#TradeId", "CashflowNo", "LegNo", "PayDate", "FlowType")),
)
_ORIGINAL = ("EquityOption1", "EquityOption2")


def _series(report, keys, *, selected):
    rows = [row for row in csv.DictReader(report) if row["#TradeId"] in selected]
    indexed = {tuple(row[field] for field in keys): row for row in rows}
    assert len(rows) == len(indexed)
    return indexed


def _native_comparison(result, native, selected):
    rendered = {
        "npv": render_ore_npv_report(result.npv, number_format=OreNpvNumberFormat.SOURCE_FIXED),
        "flows": render_ore_cashflow_report(result.cashflows, number_format=OreCashflowNumberFormat.SOURCE_FIXED),
    }
    for report, key in _REPORT_FILES:
        with (native / f"{report}.csv").open(newline="", encoding="utf-8-sig") as source:
            expected = _series(source, key, selected=selected)
        actual = _series(StringIO(rendered[report]), key, selected=selected)
        assert actual.keys() == expected.keys()
        for identity in expected:
            for column, value in expected[identity].items():
                if column in {"PresentValue", "PresentValue(Base)"}:
                    # Independent C++ and QL Python curve solutions can differ by
                    # several ULPs at millions of local/base currency units. All
                    # printed coordinates and non-PV columns must match exactly.
                    reference = float(value)
                    assert abs(float(actual[identity][column]) - reference) <= 8 * ulp(max(abs(reference), 1.0))
                else:
                    assert actual[identity][column] == value


def _configure(case, arm):
    portfolio = case / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio)
    root = tree.getroot()
    selected = _ORIGINAL
    if arm in {"call", "put"}:
        selected = (_ORIGINAL[0 if arm == "put" else 1],)
        root[:] = [node for node in root if node.get("id") in selected]
    elif arm == "renamed":
        selected = ("option-renamed-put", "option-renamed-call")
        for row in root:
            old = row.get("id")
            if old in _ORIGINAL:
                row.set("id", selected[_ORIGINAL.index(old)])
        root[:] = reversed(root)
    elif arm == "holdout":
        market = case.parent / "Input/market_20160205.txt"
        source = market.read_text()
        for quote, level in (("FTSE/GBP", "7450.25"), ("SPX/USD", "2400.75")):
            key = f"EQUITY_FWD/PRICE/{quote}/6M"
            lines = source.splitlines(keepends=True)
            indices = [i for i, line in enumerate(lines) if key in line and line.split()[0] == "20160205"]
            assert len(indices) == 1
            index, = indices
            fields = lines[index].split()
            lines[index] = f"{fields[0]} {fields[1]} {level}\n"
            source = "".join(lines)
        market.write_text(source)
        ftse = next(node for node in root if node.get("id") == _ORIGINAL[0])
        ftse.find("./EquityOptionData/OptionData/PremiumPayDate").text = "11/09/2019"
    if arm != "original":
        tree.write(portfolio, encoding="utf-8")
        entrypoint = case / "Input/ore_sensi.xml"
        config = ET.parse(entrypoint)
        for analytic in ("sensitivity", "curves"):
            config.find(f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='active']").text = "N"
        config.write(entrypoint, encoding="utf-8")
    return selected


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh pinned ORE MarketRisk ordinary comparison is opt-in")
def test_mixed_equity_rows_and_terms_only_controls_against_fresh_native(tmp_path):
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE",
        str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"),
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    raw = tmp_path / "raw"
    _archive_raw(raw)
    by_arm = {}
    for arm in ("original", "put", "call", "renamed", "holdout"):
        untouched = tmp_path / arm
        shutil.copytree(raw, untouched)
        case = untouched / "Examples/MarketRisk"
        selected = _configure(case, arm)

        oracle = tmp_path / f"ore-{arm}"
        shutil.copytree(untouched, oracle)
        native_case = oracle / "Examples/MarketRisk"
        subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                       capture_output=True, text=True, check=True, timeout=120)
        assert not (case / "Output").exists()
        result = price_market_risk_ordinary_equity_options(
            case / "Input/ore_sensi.xml", trade_ids=selected if arm not in {"put", "call"} else None)
        assert {row.trade_id for row in result.npv} == set(selected)
        assert len(result.cashflows) == ({"put": 2, "call": 1}.get(arm, 3))
        _native_comparison(result, native_case / "Output/Sensi", selected)
        assert not (case / "Output").exists()
        by_arm[arm] = result

    original = by_arm["original"]
    assert original.npv == (*by_arm["put"].npv, *by_arm["call"].npv)
    assert original.cashflows == (*by_arm["put"].cashflows, *by_arm["call"].cashflows)
    assert by_arm["holdout"].npv[1].npv_local > 0.0
    assert any(row.flow_type == "Premium" and row.payment_date.year == 2019
               for row in by_arm["holdout"].cashflows)
