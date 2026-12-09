"""Independent raw quote, pillar and calibration payment DF parity to native ORE."""
import csv
import os
from pathlib import Path
from shutil import copytree
import subprocess
import xml.etree.ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from tests.fixtures.test_source_roots import ORE_GIT_ROOT

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/ten_currency_curves/Input"
ORACLE = Path(os.environ.get("INGOT_ORE_EXECUTABLE",
    ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ore"))
pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                               reason="independent native ORE executable is opt-in")


def test_ten_currency_calibration_pillars_and_payment_discounts_match_native(tmp_path):
    if not ORACLE.is_file():
        pytest.skip("native ORE executable unavailable")
    candidate, native = tmp_path / "candidate", tmp_path / "native"
    for case in (candidate, native):
        copytree(FIXTURE, case / "Input")
    request = read_request(candidate / "Input/ore.xml")
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    candidate_curves = {snapshot.currency_discount_curves[k]: v for k, v in market.discount_curves.items()}
    candidate_curves.update({snapshot.index_forward_curves[k]: v for k, v in market.forwarding_curves.items()})
    # Native-only diagnostics change report selection, not economic inputs.
    native_entry = native / "Input/ore.xml"
    native_xml = ET.parse(native_entry)
    npv = native_xml.find("./Analytics/Analytic[@type='npv']")
    ET.SubElement(npv, "Parameter", name="additionalResults").text = "Y"
    ET.SubElement(npv, "Parameter", name="additionalResultsReportPrecision").text = "12"
    native_xml.write(native_entry)
    # Candidate is built solely from its own copy of the original inputs;
    # native outputs are produced independently after candidate compilation.
    proc = subprocess.run([str(ORACLE.resolve()), "Input/ore.xml"], cwd=native,
                          text=True, capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = native / "Output"
    with (results / "todaysmarketcalibration.csv").open() as stream:
        rows = tuple(csv.DictReader(stream))
    pillars = [row for row in rows if row["#MarketObjectType"] == "yieldCurve"
               and row["ResultId"] == "discountFactor"]
    assert len(pillars) == 170
    assert {row["MarketObjectId"] for row in pillars} == set(candidate_curves)
    assert len(candidate_curves) == 20
    for row in pillars:
        curve = candidate_curves[row["MarketObjectId"]]
        day = ql.DateParser.parseISO(row["ResultKey1"])
        assert day in tuple(d for d, _ in curve.nodes())
        assert curve.discount(day) == pytest.approx(float(row["ResultValue"]), abs=5.01e-9, rel=0)
    with (results / "todaysmarketcalibration_cashflows.csv").open() as stream:
        payments = [row for row in csv.DictReader(stream) if row["#MarketObjectType"] == "yieldCurve"
                    and row["DiscountFactor"] != "#N/A"]
    assert len(payments) == 2418
    for row in payments:
        # Deposits are evaluated on the curve being solved; swap/PV reports
        # use the separately configured discount curve.
        curve = (candidate_curves[row["MarketObjectId"]] if row["RateHelperType"] == "Deposit"
                 else market.discount_curves[row["Currency"]])
        day = ql.DateParser.parseISO(row["PayDate"])
        assert curve.discount(day) == pytest.approx(float(row["DiscountFactor"]), abs=5.1e-11, rel=0)

    # Native forwards expose the as-of FX spot after settlement date roll.
    # Compare every configured orientation at the 12-digit native resolution.
    fx_pairs = {trade.trade_id: (trade.bought_currency, trade.sold_currency)
                for trade in request.portfolio if trade.trade_id.startswith("FX-")}
    with (results / "additional_results.csv").open() as stream:
        fx_rows = [row for row in csv.DictReader(stream) if row["ResultId"] == "fxSpot"]
    assert len(fx_rows) == len(market.fx_spots_asof) == 9
    assert {row["#TradeId"] for row in fx_rows} == set(fx_pairs)
    for row in fx_rows:
        assert market.fx_spots_asof[fx_pairs[row["#TradeId"]]] == pytest.approx(
            float(row["ResultValue"]), abs=5.1e-13, rel=0)
