"""Fresh source-only original MarketRisk CPI/YY swap and direct scenario parity."""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from datetime import date
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from xml.etree import ElementTree as ET

import pytest
import numpy as np

from ingot.adapters.market_inputs.ore_inflation_market import build_source_inflation_portfolio
from ingot.adapters.risk_inputs.ore_market_risk_inflation import reprice_market_risk_inflation_scope
from ingot.adapters.risk_inputs.ore_inflation_sensitivity import (
    build_source_inflation_risk_market, price_source_inflation_direct_risk,
)


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_IDS = {"CPI_Swap", "YearOnYear_Swap"}


def _rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective fresh native comparison is opt-in")
def test_original_raw_inflation_pricing_and_direct_risk_against_native(tmp_path):
    executable = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
        _SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"))).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    available = subprocess.run(["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
                               capture_output=True, check=False)
    if available.returncode:
        pytest.skip("pinned ORE source unavailable")
    archive = subprocess.run(["git", "-C", str(_SOURCE), "archive", _COMMIT,
                              "Examples/Input", "Examples/MarketRisk/Input"],
                             check=True, capture_output=True).stdout
    candidate_tree = tmp_path / "candidate"
    candidate_tree.mkdir()
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tar:
        tar.extractall(candidate_tree, filter="data")
    native_tree = tmp_path / "native"
    shutil.copytree(candidate_tree, native_tree)
    candidate = candidate_tree / "Examples/MarketRisk"
    native = native_tree / "Examples/MarketRisk"
    portfolio_path = native / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio_path)
    for trade in list(tree.getroot()):
        if trade.get("id") not in _IDS:
            tree.getroot().remove(trade)
    assert {t.get("id") for t in tree.getroot()} == _IDS
    tree.write(portfolio_path, encoding="utf-8")
    native_entry = native / "Input/ore_sensi.xml"
    tree = ET.parse(native_entry)
    tree.find("./Setup/Parameter[@name='outputPath']").text = "Output/Inflation"
    curves = tree.find("./Analytics/Analytic[@type='curves']")
    ET.SubElement(curves, "Parameter", name="outputTodaysMarketCalibration").text = "Y"
    tree.write(native_entry, encoding="utf-8")
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native, timeout=120,
                   capture_output=True, text=True, check=True)
    native_output = native / "Output/Inflation"

    unchanged = candidate / "Input/ore_sensi.xml"
    initial = build_source_inflation_portfolio(unchanged)
    assert set(t.contract.trade_id for t in initial.trades) == _IDS
    assert len(initial.curves) == 3
    assert max(c.max_abs_quote_residual for c in initial.curves.values()) < 1e-11
    assert sum(len(c.quote_residuals) for c in initial.curves.values()) == 46
    native_npv = {r["#TradeId"]:r for r in _rows(native_output/"npv.csv")}
    native_flows = {(r["#TradeId"], int(r["LegNo"])+1, int(r["CashflowNo"])):r
                    for r in _rows(native_output/"flows.csv")}
    assert len(native_flows) == 30
    for row in _rows(native_output/"todaysmarketcalibration.csv"):
        if row["#MarketObjectType"] != "inflationCurve" or row["ResultId"] not in {"zeroRate","yoyRate"}:
            continue
        curve_id = row["MarketObjectId"]
        source = next((c.curve for c in initial.curves.values() if c.curve.curve_id.rsplit("/",1)[1]==curve_id), None)
        if source is not None:
            assert dict(source.knots)[date.fromisoformat(row["ResultKey1"])] == pytest.approx(
                float(row["ResultValue"]), rel=0, abs=5.1e-9)
    seen = set()
    for trade in initial.trades:
        value = trade.price()
        expected = native_npv[value.trade_id]
        assert value.currency == expected["NpvCurrency"]
        assert value.npv == pytest.approx(float(expected["NPV"]), rel=0, abs=5.1e-7)
        assert value.npv*trade.local_to_base_fx == pytest.approx(float(expected["NPV(Base)"]), rel=0, abs=5.1e-7)
        for flow in value.cashflows:
            key = (flow.trade_id, flow.leg_number, flow.coupon_number)
            seen.add(key)
            expected = native_flows[key]
            assert flow.payment_date.isoformat() == expected["PayDate"]
            assert flow.accrual_start.isoformat() == expected["AccrualStartDate"]
            assert flow.accrual_end.isoformat() == expected["AccrualEndDate"]
            assert flow.fixing_date.isoformat() == expected["fixingDate"]
            assert flow.flow_type == expected["FlowType"]
            assert flow.currency == expected["Currency"]
            for actual, field, tolerance in (
                (flow.signed_amount,"Amount",5.1e-5), (flow.signed_npv,"PresentValue",1e-6),
                (flow.coupon_rate,"Coupon",5.1e-11), (flow.accrual_fraction,"Accrual",5.1e-11),
                (flow.fixing_value,"fixingValue",5.1e-10), (flow.discount_factor,"DiscountFactor",5.1e-10),
            ):
                assert actual == pytest.approx(float(expected[field]), rel=0, abs=tolerance)
    assert seen == set(native_flows)

    risk = build_source_inflation_risk_market(unchanged)
    assert risk.aligned_pillars
    results = price_source_inflation_direct_risk(risk)
    assert len(results) == 89
    values = {(r.trade_id,r.factor):r for r in results}
    expected = {(r["#TradeId"], r["Factor_1"]):r for r in _rows(native_output/"sensitivity.csv")
                if not r["Factor_2"]}
    assert len(expected) == 45 and set(expected) <= set(values)
    for key, row in expected.items():
        actual = values[key]
        assert actual.base_npv == pytest.approx(float(row["Base NPV"]), rel=0, abs=.005001)
        assert actual.shift_size == pytest.approx(float(row["ShiftSize_1"]), rel=0, abs=5.1e-7)
        assert actual.delta == pytest.approx(float(row["Delta"]), rel=0, abs=.005001)
        assert actual.gamma == pytest.approx(float(row["Gamma"]), rel=0, abs=.005001)
    for key in set(values)-set(expected):
        actual = values[key]
        assert abs(actual.delta) <= 1e-6 and abs(actual.gamma) <= 1e-6
    scenarios = [r for r in _rows(native_output/"scenario.csv") if r["Up/Down"] in {"Up","Down"}]
    assert len(scenarios) == 90
    for row in scenarios:
        result = values[row["#TradeId"],row["Factor"]]
        actual = result.up_npv if row["Up/Down"] == "Up" else result.down_npv
        assert actual == pytest.approx(float(row["Scenario NPV"]), rel=0, abs=.005001)
        assert actual-result.base_npv == pytest.approx(float(row["Difference"]), rel=0, abs=.005001)
    # Full prepared risk uses the original cross filter, including proven
    # invariant index factors, and actual source par helpers (not invented
    # identity blocks). Compare publication sets, full inverse and raw matrix.
    complete = reprice_market_risk_inflation_scope(unchanged)
    assert len(complete.axes.shifts)==137 and len(complete.par.raw_keys)==136
    assert complete.par.raw_keys==complete.par.par_keys
    assert complete.par.condition==pytest.approx(39.4030992,rel=0,abs=1e-6)
    assert complete.par.maximum_linear_residual<1e-7
    raw_names={shift.key:f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}"
               for shift in complete.axes.shifts}
    names={key:f"{raw_names[key]}/{key.coordinate_value('pillar') or key.coordinate_value('tenor') or 'spot'}"
           for key in raw_names}
    config={row["#Key"]:row for row in _rows(native_output/"sensitivity_config.csv")}
    for shift in complete.axes.shifts:
        row=config[raw_names[shift.key]]
        raw=complete.axes.base_nodes[shift.key]
        step=shift.size*raw if shift.kind=="relative" else shift.size
        assert raw==pytest.approx(float(row["BaseValue"]),rel=0,abs=5.1e-9)
        assert step==pytest.approx(float(row["ShiftSize"]),rel=0,abs=5.1e-9)
        assert names[shift.key]==row["Factor"]

    par_rates={row["#ParKey"]:row for row in _rows(native_output/"scenario_par_rates.csv")}
    assert len(par_rates)==136 and set(par_rates)=={raw_names[k] for k in complete.par.par_rates}
    par_shift={shift.key:shift.size for shift in complete.par.shifts}
    for key,value in complete.par.par_rates.items():
        row=par_rates[raw_names[key]]
        assert value==pytest.approx(float(row["BaseParRate"]),rel=0,abs=5.1e-13)
        assert value+par_shift[key]==pytest.approx(float(row["ScenarioParRate"]),rel=0,abs=5.1e-13)

    direct_jacobian={(row["RawFactor"],row["#ParFactor"]):float(row["ParSensitivity"])
                     for row in _rows(native_output/"jacobi.csv")}
    inverse_jacobian={(row["#RawFactor(z)"],row["ParFactor(c)"]):float(row["dz/dc"])
                      for row in _rows(native_output/"jacobi_inverse.csv")}
    matrix=np.asarray(complete.par.values)
    inverse=np.linalg.inv(matrix).T  # Native file stores raw-by-par inverse.
    axes_keys={(raw_names[raw],raw_names[par]) for raw in complete.par.raw_keys for par in complete.par.par_keys}
    assert set(direct_jacobian)<=axes_keys and set(inverse_jacobian)<=axes_keys
    for i,raw in enumerate(complete.par.raw_keys):
        for j,par in enumerate(complete.par.par_keys):
            key=(raw_names[raw],raw_names[par])
            assert matrix[i,j]==pytest.approx(direct_jacobian.get(key,0),rel=0,abs=5e-12)
            assert inverse[i,j]==pytest.approx(inverse_jacobian.get(key,0),rel=0,abs=2e-9)
    yoy=next(dep for dep in complete.par.dependencies
             if all(key.kind=="YOY_INFLATION_CURVE" for key in dep.par_keys))
    assert {"DISCOUNT_CURVE","YOY_INFLATION_CURVE"}=={k.kind for k in yoy.raw_keys}
    zc=next(dep for dep in complete.par.dependencies
            if all(key.kind=="ZERO_INFLATION_CURVE" for key in dep.par_keys))
    assert {k.kind for k in zc.raw_keys}=={"ZERO_INFLATION_CURVE"}

    threshold=1e-6  # Original source outputSensitivityThreshold.
    raw_expected={(row["#TradeId"],frozenset(filter(None,(row["Factor_1"],row["Factor_2"])))):row
                  for row in _rows(native_output/"sensitivity.csv")}
    par_expected={(row["#TradeId"],row["Factor_1"]):row for row in _rows(native_output/"parsensitivity.csv")}
    scenario_expected={(row["#TradeId"],frozenset(row["Factor"].split(":")),row["Up/Down"]):row
                       for row in _rows(native_output/"scenario.csv")}
    raw_actual,par_actual,scenario_actual={},{},{}
    for trade in complete.trades:
        for factor in trade.repricing.factors:
            if abs(factor.delta_pnl)>threshold or abs(factor.gamma_pnl or 0)>threshold:
                raw_actual[trade.trade_id,frozenset((names[factor.shift.key],))]=(factor.delta_pnl,factor.gamma_pnl)
        for cross in trade.repricing.crosses:
            if abs(cross.cross_gamma_pnl)>threshold:
                raw_actual[trade.trade_id,frozenset(names[k] for k in cross.factors)]=(0.,cross.cross_gamma_pnl)
        for key,delta in trade.par_delta_pnl.items():
            if abs(delta)>threshold:
                par_actual[trade.trade_id,names[key]]=delta
        for scenario in trade.repricing.scenarios:
            if scenario.factors and abs(scenario.npv-trade.repricing.base_npv)>threshold:
                direction={"up":"Up","down":"Down","joint_up":"Cross"}[scenario.direction]
                scenario_actual[trade.trade_id,frozenset(names[k] for k in scenario.factors),direction]=(scenario.npv,trade.repricing.base_npv)
    assert len(raw_actual)==95 and set(raw_actual)==set(raw_expected)
    assert len(par_actual)==49 and set(par_actual)==set(par_expected)
    assert len(scenario_actual)==1234 and set(scenario_actual)==set(scenario_expected)
    for key,(delta,gamma) in raw_actual.items():
        assert delta==pytest.approx(float(raw_expected[key]["Delta"]),rel=0,abs=.005001)
        assert gamma==pytest.approx(float(raw_expected[key]["Gamma"]),rel=0,abs=.005001)
    for key,delta in par_actual.items():
        assert delta==pytest.approx(float(par_expected[key]["Delta"]),rel=0,abs=.005001)
    for key,(npv,base) in scenario_actual.items():
        row=scenario_expected[key]
        assert npv==pytest.approx(float(row["Scenario NPV"]),rel=0,abs=.005001)
        assert npv-base==pytest.approx(float(row["Difference"]),rel=0,abs=.005001)
    assert sum(len(t.source_invariant_keys) for t in complete.trades)==48
    assert not (candidate/"Output").exists()
