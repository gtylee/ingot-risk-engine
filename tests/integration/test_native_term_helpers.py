"""Independent native source term-helper policy proof (opt-in)."""
import csv
import os
from pathlib import Path
from shutil import copytree
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market.build import build_market_from_snapshot

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                               reason="independent native ORE executable is opt-in")
ROOT = Path(__file__).resolve().parents[1]
ORACLE = Path(os.environ.get("INGOT_ORE_EXECUTABLE",
    ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ORE"))


def _stage(case, *, at_par, coupon_type=None, prefix_stub=False, loaded_today=False):
    dst = case / "Input"
    copytree(ROOT / "fixtures/eur_ois_bootstrap/Input", dst)
    config = ET.parse(dst / "curveconfig.xml")
    target = config.getroot().find("./YieldCurves/YieldCurve[CurveId='EUR6M']")
    target.find("DiscountCurve").text = "EUR1D"
    segments = target.find("Segments")
    for existing in tuple(segments):
        segments.remove(existing)
    prefix_quotes = {}
    if prefix_stub:
        for kind, convention, key, value in (
                ("Deposit", "EUR-EURIBOR-CONVENTIONS", "MM/RATE/EUR/2D/6M", .02),
                ("FRA", "EUR-6M-FRA-CONVENTIONS", "FRA/RATE/EUR/3M/6M", .025)):
            prefix_segment = ET.SubElement(segments, "Simple")
            ET.SubElement(prefix_segment, "Type").text = kind
            ET.SubElement(prefix_segment, "Conventions").text = convention
            ET.SubElement(ET.SubElement(prefix_segment, "Quotes"), "Quote").text = key
            prefix_quotes[key] = value
    segment = ET.SubElement(segments, "Simple")
    ET.SubElement(segment, "Type").text = "Swap"
    ET.SubElement(segment, "Conventions").text = "EUR-6M-SWAP-CONVENTIONS"
    ET.SubElement(segment, "PillarChoice").text = "LastRelevantDate" if at_par else "MaturityDate"
    ET.SubElement(segment, "DuplicatePillarPolicy").text = "KeepLast"
    quotes = ET.SubElement(segment, "Quotes")
    market = dst / "market_20160205_flat.txt"
    new_quotes = {
        "IR_SWAP/RATE/EUR/2D/6M/1Y": .027,
        "IR_SWAP/RATE/EUR/5D/6M/1Y": .03,
        "IR_SWAP/RATE/EUR/5D/6M/5Y": .045,
        "IR_SWAP/RATE/EUR/5D/6M/10Y": .05,
    }
    if prefix_stub:
        new_quotes["IR_SWAP/RATE/EUR/5D/6M/15M"] = .033
        new_quotes = dict(sorted(new_quotes.items(), key=lambda item: (
            item[0].split("/")[-1] not in {"1Y", "15M"}, item[0].split("/")[-1] == "15M", item[0])))
    for key in new_quotes:
        ET.SubElement(quotes, "Quote").text = key
    config.write(dst / "curveconfig.xml")
    conv = ET.parse(dst / "conventions.xml")
    swap = conv.getroot().find("./Swap[Id='EUR-6M-SWAP-CONVENTIONS']")
    swap.remove(swap.find("FixedCalendar"))
    swap.remove(swap.find("FixedConvention"))
    if coupon_type:
        ET.SubElement(swap, "FloatFrequency").text = "Annual"
        ET.SubElement(swap, "SubPeriodsCouponType").text = coupon_type
    conv.write(dst / "conventions.xml")
    market.write_text(market.read_text() + "\n" + "\n".join(
        f"20160205 {key} {value}" for key, value in (prefix_quotes | new_quotes).items()) + "\n")
    if loaded_today:
        (dst / "fixings_20160205.txt").write_text("20160205 EUR-EURIBOR-6M 0.12\n")
    ore = ET.parse(dst / "ore.xml")
    root = ore.getroot()
    ET.SubElement(root.find("Setup"), "Parameter", name="useAtParCouponsCurves").text = "Y" if at_par else "N"
    analytic = root.find("./Analytics/Analytic[@type='curves']")
    analytic.find("Parameter[@name='active']").text = "Y"
    ET.SubElement(analytic, "Parameter", name="outputTodaysMarketCalibration").text = "Y"
    ore.write(dst / "ore.xml")
    return dst


@pytest.mark.parametrize("at_par,coupon_type,prefix_stub,loaded_today", [
    (True, None, False, False), (False, None, False, False),
    (True, "Averaging", False, False), (True, "Compounding", False, False),
    (True, "Averaging", True, True), (True, "Compounding", True, False),
])
def test_native_source_term_helpers_match_selected_lag_and_pillars(
        tmp_path, at_par, coupon_type, prefix_stub, loaded_today):
    if not ORACLE.is_file():
        pytest.skip("native executable unavailable")
    # Separate raw trees; the INGOT source tree never reads native outputs.
    kwargs = dict(at_par=at_par, coupon_type=coupon_type, prefix_stub=prefix_stub,
                  loaded_today=loaded_today)
    raw = _stage(tmp_path / "ingot", **kwargs)
    native = _stage(tmp_path / "native", **kwargs)
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == {
        p.name: p.read_bytes() for p in native.iterdir()}
    run = subprocess.run([str(ORACLE.resolve()), "Input/ore.xml"], cwd=native.parent,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    request = read_request(raw / "ore.xml", analytic_scope=frozenset({"npv", "cashflow"}))
    market = build_market_from_snapshot(request, load_market_snapshot(request))
    source = dict(asof=request.context.asof, curve_config_file=raw / "curveconfig.xml",
                  conventions_file=raw / "conventions.xml", market_file=raw / "market_20160205_flat.txt",
                  at_par_coupons=at_par, capture_cashflows=True)
    discount = market.discount_curves["EUR"]
    typed = build_ore_helper_curve(curve_id="EUR6M", dependency_curves={"EUR1D": discount}, **source)
    raw_closure = build_ccs_source_yield_curve(
        reference="Yield/EUR/EUR6M", available_curves={"Yield/EUR/EUR1D": discount}, **source)
    report = native.parent / "Output"
    with (report / "todaysmarketcalibration.csv").open() as f:
        native_nodes = {row["ResultKey1"]: float(row["ResultValue"]) for row in csv.DictReader(f)
                        if row["MarketObjectId"] == "EUR6M" and row["ResultId"] == "discountFactor"}
    assert len(native_nodes) == (6 if prefix_stub else 3)
    with (report / "todaysmarketcalibration_cashflows.csv").open() as f:
        native_flows = {(row["MdLabel"], int(row["LegNo"]), int(row["CashflowNo"])): row
                        for row in csv.DictReader(f) if row["MarketObjectId"] == "EUR6M"}
    for closure in (typed, raw_closure):
        nodes = {str(p.maturity): closure.curve.discount(ql.Date.from_date(p.maturity))
                 for p in closure.pillars}
        assert nodes.keys() == native_nodes.keys()
        np.testing.assert_allclose(list(nodes.values()), [native_nodes[key] for key in nodes],
                                   rtol=0., atol=5.1e-9)
        flows = {(group.quote_key, row.leg_no, row.cashflow_no): row
                 for group in closure.cashflows for row in group.cashflows}
        assert flows.keys() == native_flows.keys()
        assert all("5D/6M" in key[0] for key in flows if key[0].startswith("IR_SWAP"))
        for key, row in flows.items():
            expected = native_flows[key]
            assert str(row.pay_date) == expected["PayDate"]
            assert ("#N/A" if row.accrual_start_date is None else str(row.accrual_start_date)) == expected["AccrualStartDate"]
            assert ("#N/A" if row.accrual_end_date is None else str(row.accrual_end_date)) == expected["AccrualEndDate"]
            assert abs(row.amount - float(expected["Amount"])) < 1.1e-4
            assert abs(row.discount_factor - float(expected["DiscountFactor"])) < 5.1e-11
            assert row.flow_type == expected["FlowType"]
            assert ("#N/A" if row.fixing_date is None else str(row.fixing_date)) == expected["fixingDate"]
            for attr, column in (("coupon", "Coupon"), ("accrual", "Accrual"),
                                 ("fixing_value", "fixingValue"), ("notional", "Notional")):
                value = getattr(row, attr)
                if value is None:
                    assert expected[column] == "#N/A"
                else:
                    assert abs(value - float(expected[column])) < 5.1e-11
