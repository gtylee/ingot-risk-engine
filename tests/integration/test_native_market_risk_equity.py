"""Fresh native comparison for original European equity option risk.

The original quoted forward is intentionally preserved: the resulting
portfolio is degenerate, so this is not evidence of nonzero equity risk.
A separate independent QuantLib test verifies nondegenerate Black bumps.
"""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from io import BytesIO, StringIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.ore_market_risk_equity import reprice_market_risk_equity_scope
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_par_reports, render_native_rate_fx_scenarios,
    render_native_rate_fx_sensitivities, render_native_risk_factor_configuration,
)


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_TRADES = ("EquityOption1", "EquityOption2")
_REPORT_TOLERANCE = 0.005001  # native default precision is two decimals
_PUBLICATION_THRESHOLD = 1e-6


def _archive_raw(destination: Path) -> None:
    exists = subprocess.run(
        ["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
        check=False, capture_output=True,
    )
    if exists.returncode != 0:
        pytest.skip(f"pinned ORE source {_COMMIT} is unavailable")
    raw = subprocess.run(
        ["git", "-C", str(_SOURCE), "archive", _COMMIT,
         "Examples/Input", "Examples/MarketRisk/Input"],
        check=True, capture_output=True,
    )
    destination.mkdir()
    with tarfile.open(fileobj=BytesIO(raw.stdout), mode="r:") as archive:
        archive.extractall(destination, filter="data")


def _scope_native(case: Path) -> None:
    portfolio = case / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio)
    root = tree.getroot()
    assert set(_TRADES) == {row.get("id") for row in root if row.get("id") in _TRADES}
    for row in list(root):
        if row.get("id") not in _TRADES:
            root.remove(row)
    tree.write(portfolio, encoding="utf-8")
    entrypoint = case / "Input/ore_sensi.xml"
    tree = ET.parse(entrypoint)
    # Keep original sensitivity model, par control, market selector,
    # instruments and shifts. Avoid unrelated curves reporting.
    tree.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    tree.write(entrypoint, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))




@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective fresh native equity risk comparison is opt-in")
def test_original_equity_options_against_fresh_native(tmp_path):
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE",
        str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"),
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    ingot_tree = tmp_path / "ingot"
    _archive_raw(ingot_tree)
    native_tree = tmp_path / "native"
    shutil.copytree(ingot_tree, native_tree)
    native_case = native_tree / "Examples/MarketRisk"
    ingot_case = ingot_tree / "Examples/MarketRisk"
    _scope_native(native_case)
    assert not (ingot_case / "Output").exists()
    assert not (ingot_case / "ExpectedOutput").exists()
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=120)
    output = native_case / "Output/Sensi"
    values = reprice_market_risk_equity_scope(ingot_case / "Input/ore_sensi.xml")
    assert tuple(v.terms.contract.trade_id for v in values) == _TRADES
    assert len(values[0].source.excluded_trades) == 22
    assert len(values[0].source.source_sha256) == 10
    trades = tuple(NativeRateFxTradeRisk(t.trade_id, t.trade_currency, t.base_to_trade,
                                         t.repricing, t.par_delta_pnl)
                   for t in (v.pricing for v in values))
    ccy = values[0].source.request.context.base_currency
    threshold = values[0].source.threshold
    for filename, report, count in (
        ("sensitivity.csv", render_native_rate_fx_sensitivities(trades, ccy, threshold, par=False), 3),
        ("parsensitivity.csv", render_native_rate_fx_sensitivities(trades, ccy, threshold, par=True), 8),
        ("scenario.csv", render_native_rate_fx_scenarios(trades, threshold), 6),
    ):
        native = _rows(output / filename)
        candidate = list(csv.DictReader(StringIO(report)))
        assert len(candidate) == len(native) == count
        assert candidate == native
    native_npv = {row["#TradeId"]: float(row["NPV(Base)"]) for row in _rows(output / "npv.csv")}
    for valuation in values:
        assert valuation.ordinary_npv == pytest.approx(
            native_npv[valuation.terms.contract.trade_id], abs=1e-6, rel=0)
        assert valuation.dividend_rate > 10.
        assert not valuation.equity_spec.dividend_simulated
        assert len(valuation.equity_spec.shifts) == 13
    assert values[1].pricing.repricing.base_npv == 0.0
    assert values[1].jacobian is None

    # The only nonzero par rate block in the original equity scope is the
    # configured GBP discount matrix. Compare its entire 16x16 quote matrix.
    selected = values[0]
    par_reports = render_native_rate_fx_par_reports(
        selected.jacobian, selected.par_rates, selected.shifts, include_matrices=True)
    assert list(csv.DictReader(StringIO(par_reports["scenario_par_rates"]))) == _rows(
        output / "scenario_par_rates.csv")
    for filename, keys, column, tolerance in (
        ("jacobi", ("#ParFactor", "RawFactor"), "ParSensitivity", 5e-11),
        ("jacobi_inverse", ("#RawFactor(z)", "ParFactor(c)"), "dz/dc", 1e-9),
    ):
        native = {tuple(row[k] for k in keys): float(row[column]) for row in _rows(output / (filename + ".csv"))}
        candidate = {tuple(row[k] for k in keys): float(row[column])
                     for row in csv.DictReader(StringIO(par_reports[filename]))}
        assert max(abs(candidate.get(key, 0) - native.get(key, 0))
                   for key in set(candidate) | set(native)) < tolerance

    # All selected equity spot/ATM configuration factors and shifts retain
    # source-native labels/values even when their P&L is identically zero.
    native_cfg = {row["#Key"]: row for row in _rows(output / "sensitivity_config.csv")}
    for v in values:
        candidate = list(csv.DictReader(StringIO(render_native_risk_factor_configuration(
            v.pricing.repricing, v.base_nodes))))
        equity = [row for row in candidate if row["#Key"].startswith(("EquitySpot/", "EquityVolatility/"))]
        assert len(equity) == 13
        assert all(row == native_cfg[row["#Key"]] for row in equity)
    assert not (ingot_case / "Output").exists()
