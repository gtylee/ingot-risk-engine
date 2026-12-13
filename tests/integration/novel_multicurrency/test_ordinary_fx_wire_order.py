"""Unsorted native FX table publication with small negative marks."""
from shutil import copytree
from xml.etree import ElementTree as ET
import csv
import os

import numpy as np
import pytest

from .cases import _forward, original_sources
from .test_ordinary_fx_forward_orientation import _case, _run

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="independent native ORE CLI comparison is opt-in")


def _rows(root, name):
    with (root / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_native_shuffled_trade_order_and_zero_text(original_sources, tmp_path):
    case = _case(original_sources, tmp_path / "wire", scenario="supported")
    entry = case / "Input/portfolio_fx.xml"
    xml = ET.parse(entry)
    original = {row.get("id"): row for row in xml.findall("Trade")}
    tiny = _forward(original["reverse-live"], "10-tiny", "CPTY_C",
                    ("USD", 0.000140), ("EUR", 0.000140), "2017-06-10")
    option = original["vanilla"]
    options = option.find("FxOptionData/OptionData")
    premium = ET.SubElement(ET.SubElement(options, "Premiums"), "Premium")
    for name, value in (("Amount", "14.25"), ("Currency", "USD"), ("PayDate", "2016-05-06")):
        ET.SubElement(premium, name).text = value
    root = ET.Element("Portfolio")
    root.extend([option, original["reverse-live"], tiny, original["receiveUSD"],
                 original["reverse-paid-today"], original["receiveEUR"]])
    ET.ElementTree(root).write(entry)
    source = tmp_path / "native"
    copytree(tmp_path / "wire", source)
    pinned = source / "Examples/Exposure"
    native = _run(pinned, True)
    assert native.returncode == 0, native.stdout + native.stderr
    candidate = _run(case, False)
    assert candidate.returncode == 0, candidate.stdout + candidate.stderr
    a, b = (r / "Output/fx" for r in (case, pinned))

    npv, oracle = (_rows(r, "npv.csv") for r in (a, b))
    assert [row["#TradeId"] for row in npv] == [row["#TradeId"] for row in oracle]
    assert [row["#TradeId"] for row in npv] == [
        "10-tiny", "receiveEUR", "receiveUSD", "reverse-live", "vanilla"]
    flows, oracle_flows = (_rows(r, "flows.csv") for r in (a, b))
    columns = ("#TradeId", "LegNo", "CashflowNo", "PayDate", "FlowType", "Currency")
    assert [tuple(row[col] for col in columns) for row in flows] == [
        tuple(row[col] for col in columns) for row in oracle_flows]
    option_flows = [row for row in flows if row["#TradeId"] == "vanilla"]
    assert [row["FlowType"] for row in option_flows] == ["ExpectedFlow", "Premium"]
    assert option_flows[0]["PayDate"] > option_flows[1]["PayDate"]

    changed_zero_controls = {"rawcube.csv": "10-tiny", "netcube.csv": "CPTY_C"}
    for name, key in changed_zero_controls.items():
        actual, expected = (_rows(r, name) for r in (a, b))
        axes = ("#Id", "DateIndex", "Date", "Sample", "Depth", "NettingSet")
        assert [tuple(row[c] for c in axes) for row in actual] == [
            tuple(row[c] for c in axes) for row in expected]
        for x, y in zip(actual, expected, strict=True):
            z = float(y["Value"])
            assert abs(float(x["Value"]) - z) <= 0.000051 + abs(float(np.spacing(np.float32(z))))
            if z == 0.0 and float(x["Value"]) == 0.0:
                assert x["Value"] == y["Value"] == "0.0000"
        assert any(row["#Id"] == key and row["Value"] == "0.0000" for row in actual)

    assert (a / "xva.csv").read_bytes() == (b / "xva.csv").read_bytes()
    assert (a / "exposure_nettingset_CPTY_C.csv").read_bytes() == (
        b / "exposure_nettingset_CPTY_C.csv").read_bytes()
