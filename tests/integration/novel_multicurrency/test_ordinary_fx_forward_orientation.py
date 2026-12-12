"""Fresh raw ORE orientation cases; the reverse position keeps its real cashflows."""
from pathlib import Path
from xml.etree import ElementTree as ET
from shutil import copytree
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from .cases import ORACLE, _forward, _load, _named, _set, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="independent native ORE CLI comparison is opt-in")


def _case(original_sources, dst, *, scenario):
    examples = dst / "Examples"
    copytree(original_sources / "Input", examples / "Input")
    raw = examples / "Exposure/Input"
    copytree(original_sources / "Exposure/Input", raw)
    portfolio = _load(raw / "portfolio_fx.xml")
    forward = portfolio.find("Trade[@id='FXFWD_EURUSD_10Y']")
    option = _named(portfolio.find("Trade[@id='FX_CALL_OPTION_EURUSD_10Y']"),
                    "vanilla", "CPTY_B")
    _set(option, "FxOptionData/OptionData/ExerciseDates/ExerciseDate", "2018-03-06")
    legs = [
        _forward(forward, "receiveEUR", "CPTY_A", ("EUR", 675_000),
                 ("USD", 745_000), "2017-06-10"),
        _forward(forward, "receiveUSD", "CPTY_A", ("USD", 745_000),
                 ("EUR", 675_000), "2017-06-10"),
        _forward(forward, "reverse-live", "CPTY_B", ("USD", 1_073_000),
                 ("EUR", 993_000), "2017-09-08"),
        _forward(forward, "reverse-paid-today", "CPTY_B", ("USD", 1_100),
                 ("EUR", 975), "2016-02-05"),
    ]
    book = ET.Element("Portfolio")
    book.extend(legs)
    if scenario != "forward-only":
        book.append(option)
    if scenario == "mixed-ccs":
        ccs_book = _load(raw / "portfolio_ccs.xml")
        ccs = _named(ccs_book.find("Trade[@id='XCCY_Swap_EUR_USD']"), "extra-ccs", "CPTY_A")
        book.append(ccs)
    ET.ElementTree(book).write(raw / "portfolio_fx.xml")
    model = ET.parse(raw / "simulation.xml")
    for key, value in (("Samples", 32), ("Seed", 367), ("Grid", "10,3M")):
        _set(model.getroot(), "Parameters/" + key, value)
    model.write(raw / "simulation.xml")
    config = ET.parse(raw / "ore_fx.xml")
    _set(config.getroot(), "Analytics/Analytic[@type='curves']/Parameter[@name='active']", "N")
    xva = config.find("Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="dva").text = "Y"
    ET.SubElement(xva, "Parameter", name="dvaName").text = "CPTY_B"
    if scenario == "forward-only":
        ordinary = config.find("Analytics/Analytic[@type='npv']")
        for key in ("additionalResults", "additionalResultsReportPrecision"):
            ordinary.remove(ordinary.find(f"Parameter[@name='{key}']"))
    config.write(raw / "ore_fx.xml")
    return raw.parent


def _run(root, native):
    cmd = [str(ORACLE)] if native else [sys.executable, "-m", "ingot"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    return subprocess.run([*cmd, "Input/ore_fx.xml"], cwd=root, env=env,
                          capture_output=True, text=True, check=False)


def _rows(output, filename, *axes):
    with (output / filename).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[key] for key in axes): row for row in rows}
    assert len(rows) == len(result)
    return result


def test_true_reverse_physical_fx_in_ordinary_option_book(original_sources, tmp_path):
    a = _case(original_sources, tmp_path / "new", scenario="supported")
    b = _case(original_sources, tmp_path / "native", scenario="supported")
    native = _run(b, True)
    assert native.returncode == 0, native.stdout + native.stderr
    ours = _run(a, False)
    assert ours.returncode == 0, ours.stdout + ours.stderr
    a, b = (root / "Output/fx" for root in (a, b))
    npv = [_rows(root, "npv.csv", "#TradeId") for root in (a, b)]
    a_npv, b_npv = npv
    assert a_npv.keys() == b_npv.keys()
    assert ("reverse-paid-today",) not in a_npv
    assert a_npv[("receiveUSD",)]["NpvCurrency"] == "EUR"
    assert a_npv[("receiveEUR",)]["NpvCurrency"] == "USD"
    assert float(a_npv[("receiveUSD",)]["NPV(Base)"]) == -float(a_npv[("receiveEUR",)]["NPV(Base)"])
    for k in a_npv:
        for cell in ("Maturity", "NpvCurrency", "NotionalCurrency"):
            assert a_npv[k][cell] == b_npv[k][cell]
        for cell in ("NPV", "NPV(Base)"):
            assert float(a_npv[k][cell]) == pytest.approx(float(b_npv[k][cell]), abs=1e-6)
    a_flows, b_flows = [_rows(root, "flows.csv", "#TradeId", "LegNo", "CashflowNo") for root in (a, b)]
    assert a_flows.keys() == b_flows.keys()
    for leg, sign, ccy in (("0", 1, "USD"), ("1", -1, "EUR")):
        k = ("receiveUSD", leg, "1")
        assert a_flows[k]["Currency"] == b_flows[k]["Currency"] == ccy
        assert a_flows[k]["PayDate"] == b_flows[k]["PayDate"] == "2017-06-12"
        assert float(a_flows[k]["Amount"]) * sign > 0
        assert a_flows[k]["Amount"] == b_flows[k]["Amount"]

    for filename in ("rawcube.csv", "netcube.csv"):
        ac, bc = [_rows(root, filename, "#Id", "DateIndex", "Sample", "Depth") for root in (a, b)]
        assert ac.keys() == bc.keys()
        for k in ac:
            x, y = float(ac[k]["Value"]), float(bc[k]["Value"])
            assert (ac[k]["Date"], ac[k]["NettingSet"]) == (bc[k]["Date"], bc[k]["NettingSet"])
            assert abs(x - y) <= 0.000051 + abs(float(np.spacing(np.float32(y))))
            if filename == "netcube.csv" and k[0] == "CPTY_A":
                assert x == 0.0
            if filename == "rawcube.csv" and k[0] == "receiveEUR":
                assert x == -float(ac[("receiveUSD", *k[1:])]["Value"])
    for filename in ("exposure_trade_receiveEUR.csv", "exposure_trade_receiveUSD.csv",
                     "exposure_trade_reverse-live.csv", "exposure_nettingset_CPTY_A.csv",
                     "exposure_nettingset_CPTY_B.csv", "xva.csv"):
        assert (a / filename).read_bytes() == (b / filename).read_bytes()
    zero = _rows(a, "xva.csv", "#TradeId", "NettingSetId")[("", "CPTY_A")]
    assert zero["CVA"] == zero["DVA"] == "0.00"


@pytest.mark.parametrize("scenario", ["forward-only", "mixed-ccs"])
def test_no_new_complete_xva_projection_for_other_families(original_sources, tmp_path, scenario):
    case = _case(original_sources, tmp_path, scenario=scenario)
    result = _run(case, False)
    assert result.returncode != 0
    out = case / "Output/fx"
    assert not any((out / name).exists() for name in ("rawcube.csv", "netcube.csv", "xva.csv"))
    if (out / "ingot_original_report_manifest.json").is_file():
        status = json.loads((out / "ingot_original_report_manifest.json").read_text())
        assert not status["core_analytics_complete"]
