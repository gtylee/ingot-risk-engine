"""Pinned-source, real-CLI alternate credit controls for the regular CCS grid."""
from copy import deepcopy
import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from .active_mixed_stress_cases import stage_active_mixed
from .cases import FLOW_KEYS, FLOW_TOL, _execute, _funding, _matching_cells, _raw_hashes, _stage, original_sources
from .test_static_xva_market_roles import _configure_alternate_credit


pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")

_SHARED = "xois_eur"
_ALTERNATE = "xois_credit_alt"


def _set_roles(case, *, pricing, simulation):
    source = case / "Input/ore.xml"
    tree = ET.parse(source)
    for role, selector in (("pricing", pricing), ("simulation", simulation)):
        tree.find(f"./Markets/Parameter[@name='{role}']").text = selector
    tree.write(source, encoding="utf-8", xml_declaration=True)


def _source(original, root, scope):
    if scope == "inactive":
        case = _stage(original, root, "ccs", _funding(original),
                      analytics=("npv", "cashflow", "simulation", "xva"), seed=42)
        path = case / "Input/simulation_ccs.xml"
        tree = ET.parse(path)
        tree.find("./Parameters/Samples").text = "8"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return case
    case, _ = stage_active_mixed(original, root, variant="swaps16", samples=4)
    path = case / "Input/ore.xml"
    tree = ET.parse(path)
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    for name, value in (("dva", "Y"), ("dvaName", "BANK"), ("fva", "Y"),
                        ("fvaBorrowingCurve", "BANK_EUR_BORROW"), ("fvaLendingCurve", "BANK_EUR_LEND")):
        node = xva.find(f"Parameter[@name='{name}']")
        if node is None:
            node = ET.SubElement(xva, "Parameter", name=name)
        node.text = value
    tree.write(path, encoding="utf-8", xml_declaration=True)
    if scope == "active_zero":
        path = case / "Input/netting.xml"
        tree = ET.parse(path)
        for node in tree.findall("./NettingSet/CSADetails/MarginPeriodOfRisk"):
            node.text = "0W"
        tree.write(path, encoding="utf-8", xml_declaration=True)
    return case


def _variant(case, *, intervention):
    if intervention == "own_cds_discount":
        curve_file = case.parent / "Input/curveconfig.xml"
        curves = ET.parse(curve_file)
        defaults = curves.find("DefaultCurves")
        clone = deepcopy(defaults.find("DefaultCurve[CurveId='BANK_SR_USD']"))
        assert clone.findtext("Type") == "SpreadCDS"
        assert clone.findtext("DiscountCurve") == "Yield/USD/USD3M"
        clone.find("CurveId").text = "BANK_CDS_DISCOUNT_ALT"
        clone.find("DiscountCurve").text = "Yield/USD/USD-IN-EUR"
        defaults.append(clone)
        curves.write(curve_file, encoding="utf-8", xml_declaration=True)

        market_file = case.parent / "Input/todaysmarket.xml"
        market = ET.parse(market_file)
        tree = market.getroot()
        yields = tree.find("YieldCurves[@id='xois_eur']")
        ET.SubElement(yields, "YieldCurve", name="BANK_CDS_DISCOUNT").text = "Yield/USD/USD-IN-EUR"
        configuration = deepcopy(tree.find(f"Configuration[@id='{_SHARED}']"))
        configuration.set("id", _ALTERNATE)
        ET.SubElement(configuration, "DefaultCurvesId").text = "own_credit_alt"
        tree.insert(0, configuration)
        mapped = ET.SubElement(tree, "DefaultCurves", id="own_credit_alt")
        ET.SubElement(mapped, "DefaultCurve", name="BANK").text = "Default/USD/BANK_CDS_DISCOUNT_ALT"
        market.write(market_file, encoding="utf-8", xml_declaration=True)
        return

    _configure_alternate_credit(case, configuration=_SHARED, obligor="CPTY_A",
                                 alternate_configuration=_ALTERNATE)
    if intervention == "recovery":
        file = case.parent / "Input/market_20160205.txt"
        rows = file.read_text().splitlines()
        observed = {}
        for row in rows:
            parts = row.partition("#")[0].split()
            if len(parts) == 3 and parts[0] == "20160205" and "/CPTY_A/" in parts[1]:
                observed[parts[1]] = parts[2]
        count = 0
        for index, row in enumerate(rows):
            parts = row.split()
            if len(parts) == 3 and parts[0] == "20160205" and "/CPTY_A_ALT/" in parts[1]:
                original = parts[1].replace("/CPTY_A_ALT/", "/CPTY_A/")
                value = "0.6" if original.startswith("RECOVERY_RATE/") else observed[original]
                rows[index] = " ".join((*parts[:2], value))
                count += 1
        assert count > 1
        file.write_text("\n".join(rows) + "\n")


def _net_xva(output, net):
    with (output / "xva.csv").open(newline="") as stream:
        return next(row for row in csv.DictReader(stream) if row["#TradeId"] == "" and row["NettingSetId"] == net)


@pytest.mark.parametrize(("scope", "intervention", "expected"), [
    ("inactive", "hazard", (9068.23, 17716.72)),
    ("inactive", "recovery", (9068.23, 6045.49)),
    ("active_zero", "hazard", (31.90, 62.36)),
    ("active_positive", "hazard", (32.15, 62.86)),
    ("active_zero", "own_cds_discount", (483.72, 483.43)),
])
def test_ccs_regular_grid_uses_simulation_credit_on_same_draws(original_sources, tmp_path, scope,
                                                                intervention, expected):
    root = tmp_path / "raw"
    raw = _source(original_sources, root, scope)
    _variant(raw, intervention=intervention)
    controls = {"shared": (_SHARED, _SHARED), "pricing": (_ALTERNATE, _SHARED),
                "simulation": (_SHARED, _ALTERNATE)}
    reports, bytes_by_engine, baseline = {}, {}, None
    for arm, (pricing, simulation) in controls.items():
        _set_roles(raw, pricing=pricing, simulation=simulation)
        inputs = _raw_hashes(raw)
        if baseline is None:
            baseline = inputs
        else:
            assert {path for path, value in inputs.items() if value != baseline[path]} == {"Examples/Case/Input/ore.xml"}
        by_engine = {}
        for owner in ("native", "ingot"):
            work = tmp_path / arm / owner
            shutil.copytree(root, work)
            case = work / raw.relative_to(root)
            assert _raw_hashes(case) == inputs
            result = _execute(case, native=owner == "native")
            assert result.returncode == 0, result.stdout + result.stderr
            assert _raw_hashes(case) == inputs
            by_engine[owner] = case
            output = case / "Output"
            net = "CPTY_A" if scope == "inactive" else "A-EUR-CSA"
            reports[arm, owner] = _net_xva(output, net)
            invariant = tuple((output / file).read_bytes() for file in (
                "rawcube.csv", "netcube.csv", "npv.csv", "flows.csv",
                f"exposure_nettingset_{net}.csv"))
            assert invariant == bytes_by_engine.setdefault(owner, invariant)
            if owner == "ingot":
                manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
                assert manifest["complete"] and manifest["core_analytics_complete"]
                assert manifest["capability"] == "exposure_ccs_original"
        actual, native = by_engine["ingot"], by_engine["native"]
        assert (actual / "Output/xva.csv").read_bytes() == (native / "Output/xva.csv").read_bytes()
        if arm == "shared":
            flows, _ = _matching_cells(actual, native, "flows.csv", FLOW_KEYS, {
                **FLOW_TOL, "Amount": .000101, "Notional": .000101, "AccruedAmount": .000101,
                "PresentValue": 1e-6, "PresentValue(Base)": 1e-6,
            })
            assert any(float(row["Amount"]) < 0 for row in flows.values())
            assert any(float(row["Amount"]) > 0 for row in flows.values())
            with ((actual / "Output/rawcube.csv").open(newline="") as got,
                  (native / "Output/rawcube.csv").open(newline="") as want):
                for left, right in zip(csv.DictReader(got), csv.DictReader(want), strict=True):
                    assert {k: v for k, v in left.items() if k != "Value"} == {
                        k: v for k, v in right.items() if k != "Value"}
                    assert left["Depth"] == "0"
                    reference = float(right["Value"])
                    assert abs(float(left["Value"]) - reference) <= abs(float(np.spacing(np.float32(reference)))) + .000101
    shared, pricing, simulation = (reports[arm, "ingot"] for arm in controls)
    assert pricing == shared
    target = "DVA" if intervention == "own_cds_discount" else "CVA"
    assert tuple(float(result[target]) for result in (shared, simulation)) == expected
    if target == "DVA":
        assert shared["CVA"] == simulation["CVA"]
    elif scope != "inactive":
        assert shared["DVA"] == simulation["DVA"]
        assert shared["FBA"] != simulation["FBA"] and shared["FCA"] != simulation["FCA"]


def test_ccs_missing_simulation_credit_does_not_borrow_pricing_curve(original_sources, tmp_path):
    case = _source(original_sources, tmp_path, "inactive")
    _variant(case, intervention="hazard")
    _set_roles(case, pricing=_ALTERNATE, simulation=_SHARED)
    path = case.parent / "Input/todaysmarket.xml"
    doc = ET.parse(path)
    section = doc.find("DefaultCurves[@id='default']")
    section.remove(section.find("DefaultCurve[@name='CPTY_A']"))
    doc.write(path, encoding="utf-8", xml_declaration=True)
    result = _execute(case)
    assert result.returncode != 0
    out = case / "Output"
    m = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert not m["complete"] and "missing a requested default curve" in json.dumps(m["artifacts"])
    assert not (out / "xva.csv").exists()
    assert (out / "npv.csv").is_file() and (out / "flows.csv").is_file()
