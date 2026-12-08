"""Selective fresh native comparison for the original rates MarketRisk slice.

Native and INGOT run from separate raw-input copies, and no archived output
is available to the INGOT request. The native request changes only portfolio
selection and two analytic controls unrelated to raw node risk.
"""
from __future__ import annotations

import csv
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.market_risk_scope import reprice_market_risk_rates_scope
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import ore_index_zero_rate
from ingot.adapters.risk_inputs.ore_sensitivity_market import ore_discount_zero_rate


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", "/Users/gordonlee/Documents/Engine"))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_TRADES = ("SWAP_EUR", "SWAP_EUR_12Y")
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
    assert _TRADES == tuple(row.get("id") for row in root if row.get("id") in _TRADES)
    for row in list(root):
        if row.get("id") not in _TRADES:
            root.remove(row)
    tree.write(portfolio, encoding="utf-8")
    entrypoint = case / "Input/ore_sensi.xml"
    tree = ET.parse(entrypoint)
    # Keep original sensitivity model, market selector, instruments and shifts.
    # Avoid work on unrelated curves reporting and par/Jacobian output.
    tree.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    tree.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='parSensitivity']").text = "N"
    tree.write(entrypoint, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="set INGOT_NATIVE_ORACLE=1 for a selective fresh native risk comparison")
def test_original_market_risk_rates_against_fresh_native(tmp_path):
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
    native = _rows(output / "sensitivity.csv")
    configuration = {row["Factor"]: row for row in _rows(output / "sensitivity_config.csv")}

    for trade in _TRADES:
        # Read the unchanged original entrypoint and select only the trade
        # explicitly. Never pass a native output to this valuation.
        valuation = reprice_market_risk_rates_scope(
            ingot_case / "Input/ore_sensi.xml", trade_ids=(trade,))
        result = valuation.pricing.result
        raw = {row["Factor_1"]: row for row in native
               if row["#TradeId"] == trade and not row["Factor_2"]}
        cross = {frozenset((row["Factor_1"], row["Factor_2"])): row
                 for row in native if row["#TradeId"] == trade and row["Factor_2"]}
        assert raw and cross
        assert set(float(row["Base NPV"]) for row in (*raw.values(), *cross.values())) == {
            float(next(iter(raw.values()))["Base NPV"])}
        assert result.base_npv == pytest.approx(float(next(iter(raw.values()))["Base NPV"]),
                                               abs=_REPORT_TOLERANCE, rel=0)
        labels = {}
        assert len(result.factors) == 32
        for factor in result.factors:
            shift = factor.shift
            discount = shift.key.kind == "DISCOUNT_CURVE"
            name = shift.key.qualifier
            tenor = shift.key.coordinate_value("pillar" if discount else "tenor")
            label = f"{shift.label.ore_type}/{name}/{shift.label.index}/{tenor}"
            labels[shift.key] = label
            rate = (ore_discount_zero_rate if discount else ore_index_zero_rate)(
                valuation.sensitivity_market, name, tenor)
            assert rate == pytest.approx(float(configuration[label]["BaseValue"]),
                                         abs=5.1e-9, rel=0)
            assert factor.actual_shift == pytest.approx(float(configuration[label]["ShiftSize"]),
                                                        abs=5e-9, rel=0)
            assert factor.gamma_pnl is not None
            if label not in raw:
                assert abs(factor.delta_pnl) <= _PUBLICATION_THRESHOLD
                assert abs(factor.gamma_pnl) <= _PUBLICATION_THRESHOLD
                continue
            row = raw.pop(label)
            assert factor.delta_pnl == pytest.approx(float(row["Delta"]), abs=_REPORT_TOLERANCE, rel=0)
            assert factor.gamma_pnl == pytest.approx(float(row["Gamma"]), abs=_REPORT_TOLERANCE, rel=0)
        assert not raw, "unmatched native raw-node rows"
        assert len(result.crosses) == 496
        for item in result.crosses:
            key = frozenset(labels[factor] for factor in item.factors)
            if key not in cross:
                assert abs(item.cross_gamma_pnl) <= _PUBLICATION_THRESHOLD
                continue
            row = cross.pop(key)
            assert item.cross_gamma_pnl == pytest.approx(float(row["Gamma"]),
                                                         abs=_REPORT_TOLERANCE, rel=0)
        assert not cross, "unmatched native cross-gamma rows"
