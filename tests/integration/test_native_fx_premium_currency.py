"""Native regression for bought-currency FX option premiums."""
from __future__ import annotations

from tests.fixtures.test_source_roots import PYTHONORE_ROOT

import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


ORACLE = Path(os.environ.get(
    "INGOT_ORE_EXECUTABLE",
    os.environ.get("INGOT_PINNED_ENGINE_SOURCE", "/Users/gordonlee/Documents/Engine")
    + "/build/apple-make-relwithdebinfo-arm64/App/ore",
))


@pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not ORACLE.is_file(),
    reason="fresh native ORE FX premium regression is opt-in",
)
def test_eur_premium_npv_and_cashflow_reconcile_with_fresh_native_ore(tmp_path):
    source = PYTHONORE_ROOT / "Examples"
    candidate_root, native_root = tmp_path / "Candidate", tmp_path / "Native"
    for root in (candidate_root, native_root):
        examples = root / "Examples"
        shutil.copytree(source / "Input", examples / "Input")
        shutil.copytree(source / "Exposure/Input", examples / "Exposure/Input")
        portfolio = examples / "Exposure/Input/portfolio_fx.xml"
        tree = ET.parse(portfolio)
        trade = next(node for node in tree.getroot().findall("./Trade")
                     if node.get("id") == "FX_CALL_OPTION_EURUSD_10Y")
        option = trade.find("./FxOptionData/OptionData")
        premiums = ET.SubElement(option, "Premiums")
        premium = ET.SubElement(premiums, "Premium")
        ET.SubElement(premium, "Amount").text = "10000"
        ET.SubElement(premium, "Currency").text = "EUR"
        ET.SubElement(premium, "PayDate").text = "2016-03-01"
        tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    native_case = native_root / "Examples/Exposure"
    native = subprocess.run(
        [str(ORACLE), "Input/ore_fx.xml"], cwd=native_case,
        capture_output=True, text=True, check=False,
    )
    assert native.returncode == 0, native.stdout + native.stderr

    candidate_case = candidate_root / "Examples/Exposure"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore_fx.xml"], cwd=candidate_case,
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 255, result.stdout + result.stderr

    def read_rows(root: Path, report: str):
        with (root / "Examples/Exposure/Output/fx" / report).open(newline="") as stream:
            return list(csv.DictReader(stream))

    npv_rows = [read_rows(root, "npv.csv") for root in (native_root, candidate_root)]
    flow_rows = [read_rows(root, "flows.csv") for root in (native_root, candidate_root)]
    option_npv = [next(row for row in rows if row["#TradeId"] == "FX_CALL_OPTION_EURUSD_10Y")
                  for rows in npv_rows]
    assert float(option_npv[0]["NPV"]) == pytest.approx(277527.893996, abs=1e-6)
    assert float(option_npv[1]["NPV"]) == pytest.approx(float(option_npv[0]["NPV"]), abs=1e-6)
    assert float(option_npv[1]["NPV(Base)"]) == pytest.approx(
        float(option_npv[0]["NPV(Base)"]), abs=1e-6)
    for rows, npv in zip(flow_rows, option_npv, strict=True):
        option_flows = [row for row in rows if row["#TradeId"] == "FX_CALL_OPTION_EURUSD_10Y"]
        premium = next(row for row in option_flows if row["FlowType"] == "Premium")
        assert premium["Currency"] == "EUR"
        assert float(premium["PresentValue"]) == pytest.approx(-10001.04978364, abs=1e-8)
        assert sum(float(row["PresentValue(Base)"]) for row in option_flows) == pytest.approx(
            float(npv["NPV(Base)"],), abs=1e-6)


@pytest.mark.parametrize("scenario", ("short", "same_day", "expired_future_premium"))
@pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not ORACLE.is_file(),
    reason="fresh native ORE FX lifecycle regressions are opt-in",
)
def test_native_fx_option_position_and_premium_lifecycle(tmp_path, scenario):
    source = PYTHONORE_ROOT / "Examples"
    roots = (tmp_path / "Candidate", tmp_path / "Native")
    target_id = ("FX_CALL_MATURING" if scenario == "expired_future_premium"
                 else "FX_CALL_OPTION_EURUSD_10Y")
    for root in roots:
        examples = root / "Examples"
        shutil.copytree(source / "Input", examples / "Input")
        shutil.copytree(source / "Exposure/Input", examples / "Exposure/Input")
        portfolio = examples / "Exposure/Input/portfolio_fx.xml"
        tree = ET.parse(portfolio)
        trade = next(node for node in tree.getroot().findall("./Trade")
                     if node.get("id") == target_id)
        option = trade.find("./FxOptionData/OptionData")
        if scenario == "short":
            option.find("./LongShort").text = "Short"
        else:
            premiums = ET.SubElement(option, "Premiums")
            premium = ET.SubElement(premiums, "Premium")
            ET.SubElement(premium, "Amount").text = "10000"
            ET.SubElement(premium, "Currency").text = "EUR"
            pay_date = ("2016-02-05" if scenario == "same_day" else "2016-03-01")
            ET.SubElement(premium, "PayDate").text = pay_date
        tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    native_case = roots[1] / "Examples/Exposure"
    native = subprocess.run(
        [str(ORACLE), "Input/ore_fx.xml"], cwd=native_case,
        capture_output=True, text=True, check=False,
    )
    assert native.returncode == 0, native.stdout + native.stderr

    candidate_case = roots[0] / "Examples/Exposure"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    candidate = subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore_fx.xml"], cwd=candidate_case,
        env=env, capture_output=True, text=True, check=False,
    )
    assert candidate.returncode == 255, candidate.stdout + candidate.stderr

    def rows(root: Path, filename: str):
        with (root / "Examples/Exposure/Output/fx" / filename).open(newline="") as stream:
            return list(csv.DictReader(stream))

    npv_rows = [rows(root, "npv.csv") for root in roots]
    flow_rows = [rows(root, "flows.csv") for root in roots]
    option_npvs = [next(row for row in items if row["#TradeId"] == target_id)
                   for items in npv_rows]
    assert option_npvs[1]["Maturity"] == option_npvs[0]["Maturity"]
    assert float(option_npvs[1]["NPV"]) == pytest.approx(
        float(option_npvs[0]["NPV"]), abs=1e-6)
    assert float(option_npvs[1]["NPV(Base)"]) == pytest.approx(
        float(option_npvs[0]["NPV(Base)"],), abs=1e-6)

    native_option_flows = [row for row in flow_rows[0] if row["#TradeId"] == target_id]
    candidate_option_flows = [row for row in flow_rows[1] if row["#TradeId"] == target_id]
    for items, npv in zip((native_option_flows, candidate_option_flows), option_npvs, strict=True):
        assert sum(float(row["PresentValue(Base)"]) for row in items) == pytest.approx(
            float(npv["NPV(Base)"]), abs=1e-6)
    assert sum(float(row["PresentValue(Base)"]) for row in candidate_option_flows) == pytest.approx(
        float(option_npvs[1]["NPV(Base)"]), abs=1e-6)
    if scenario == "short":
        assert float(option_npvs[0]["NPV(Base)"]) < 0
    elif scenario == "same_day":
        assert all(row["FlowType"] != "Premium" for row in native_option_flows)
        assert all(row["FlowType"] != "Premium" for row in candidate_option_flows)
    else:
        assert option_npvs[0]["Maturity"] == "2016-03-01"
        for items in (native_option_flows, candidate_option_flows):
            premium = next(row for row in items if row["FlowType"] == "Premium")
            assert premium["PayDate"] == "2016-03-01"
            assert float(premium["PresentValue(Base)"]) == pytest.approx(
                -10001.04978364, abs=1e-8)


@pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not ORACLE.is_file(),
    reason="fresh native ORE FX XVA lifecycle regression is opt-in",
)
def test_native_lgm_xva_retains_expired_fx_option_with_unpaid_premium(tmp_path):
    from datetime import date

    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
        build_original_exposure_linear_lgm_xva,
    )

    source = PYTHONORE_ROOT / "Examples"
    candidate_root, native_root = tmp_path / "Candidate", tmp_path / "Native"
    payment_date = "2016-05-06"
    for root in (candidate_root, native_root):
        examples = root / "Examples"
        shutil.copytree(source / "Input", examples / "Input")
        shutil.copytree(source / "Exposure/Input", examples / "Exposure/Input")
        portfolio = examples / "Exposure/Input/portfolio_fx.xml"
        tree = ET.parse(portfolio)
        trade = next(node for node in tree.getroot().findall("./Trade")
                     if node.get("id") == "FX_CALL_MATURING")
        option = trade.find("./FxOptionData/OptionData")
        premiums = ET.SubElement(option, "Premiums")
        premium = ET.SubElement(premiums, "Premium")
        ET.SubElement(premium, "Amount").text = "10000"
        ET.SubElement(premium, "Currency").text = "EUR"
        ET.SubElement(premium, "PayDate").text = payment_date
        tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    native_case = native_root / "Examples/Exposure"
    native = subprocess.run(
        [str(ORACLE), "Input/ore_fx.xml"], cwd=native_case,
        capture_output=True, text=True, check=False,
    )
    assert native.returncode == 0, native.stdout + native.stderr

    candidate_case = candidate_root / "Examples/Exposure"
    run = build_original_exposure_linear_lgm_xva(
        candidate_case / "Input/ore_fx.xml", path_count=8)
    trade_id = "FX_CALL_MATURING"
    payment = date.fromisoformat(payment_date)
    assert trade_id in run.raw_cube.trade_ids
    assert trade_id not in run.excluded_expired_trades
    assert run.maturity_by_trade[trade_id] == payment
    profile = run.profiles_by_trade[trade_id]
    trade_index = run.raw_cube.trade_ids.index(trade_id)
    initial_marks = run.raw_cube.marks.array[trade_index, :, 0]
    assert all(value == pytest.approx(-10005.74008307, abs=1e-8)
               for value in initial_marks)
    assert round(profile.ene[0]) == 10006
    assert profile.ene[run.raw_cube.dates.index(payment)] == 0.0
    assert trade_id in run.adjustments_by_trade

    native_output = native_case / "Output/fx"
    native_trade = native_output / f"exposure_trade_{trade_id}.csv"
    assert native_trade.is_file()
    with native_trade.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    t0 = next(row for row in rows if row.get("Date") == "2016-02-05")
    assert float(t0["ENE"]) == pytest.approx(10006.0, abs=1.0)
    with (native_output / "xva.csv").open(newline="") as stream:
        xva_rows = list(csv.DictReader(stream))
    assert any(row["#TradeId"] == trade_id for row in xva_rows)
    net_row = next(row for row in xva_rows
                   if row["NettingSetId"] == "CPTY_A" and not row["#TradeId"])
    assert float(net_row["CVA"]) > 0
