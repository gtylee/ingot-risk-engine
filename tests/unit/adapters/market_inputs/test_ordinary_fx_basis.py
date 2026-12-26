"""Mixed ordinary physical FX controls against ORE bf423b2b."""
import csv
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.market_inputs.ordinary_fx_basis import build_mixed_fx_basis_market
from ingot.adapters.ore_input import resolve_pricing_request
from ingot.cli import main


@pytest.fixture
def book(tmp_path):
    sources = Path(__file__).resolve().parents[3] / "fixtures"
    shared = tmp_path / "Input"
    local = tmp_path / "Mixed/Input"
    shutil.copytree(sources / "ore_mpor_predecessor/Examples/Input", shared)
    shutil.copytree(sources / "ore_market_risk_credit", local)
    entry = local / "ore_sensi.xml"
    tree = ET.parse(entry)
    for analytic in ("curves", "sensitivity"):
        node = tree.find(f"Analytics/Analytic[@type='{analytic}']")
        node.find("Parameter[@name='active']").text = "N"
        if analytic == "curves":
            ET.SubElement(node, "Parameter", name="outputTodaysMarketCalibration").text = "N"
    tree.write(entry)

    path = local / "portfolio_parsensi.xml"
    tree = ET.parse(path)
    tree.getroot()[:] = [tree.find(f"Trade[@id='{key}']") for key in
                         ("SWAP_EUR_12Y", "SWAP_EUR", "FXFWD_EURUSD_10Y")]
    tree.write(path)
    return entry, shared, local.parent / "Output/Sensi"


def _fx(output, name="npv"):
    with (output / f"{name}.csv").open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["#TradeId"] == "FXFWD_EURUSD_10Y"]


def _bump(shared, current, changed):
    path = shared / "market_20160205.txt"
    text = path.read_text()
    assert text.count(current) == 1
    path.write_text(text.replace(current, changed))


def test_selected_fx_basis_pillars_and_signed_cashflows(book):
    entry, shared, output = book
    request, _ = resolve_pricing_request(entry, allow_mixed_fx_cashflows=True)
    market = build_mixed_fx_basis_market(request)
    evidence = market.provenance["discount:USD"]
    assert evidence["curve_id"] == "USD-IN-EUR"
    assert set(evidence["dependency_curve_ids"]) == {"USD1D", "EUR1D", "USD3M", "EUR3M", "EUR6M"}
    assert [p.maturity.isoformat() for p in evidence["fx_pillars"]] == [
        "2016-05-05", "2016-08-05", "2016-11-07", "2017-02-06"]
    assert len(evidence["basis_pillars"]) == 11
    assert market.discount_curves["USD"].referenceDate().ISO() == "2016-02-05"
    assert main([str(entry)]) == 0
    npv, = _fx(output)
    assert float(npv["NPV(Base)"]) == pytest.approx(179397.791901, abs=1e-5)
    buy, sell = sorted(_fx(output, "flows"), key=lambda r: r["LegNo"])
    assert (buy["Currency"], sell["Currency"], sell["PayDate"]) == ("EUR", "USD", "2026-03-02")
    assert (float(buy["Amount"]), float(sell["Amount"])) == (1000000, -1100000)
    assert float(sell["DiscountFactor"]) == pytest.approx(0.8034969082, abs=1e-10)
    assert float(sell["PresentValue(Base)"]) == pytest.approx(-780550.8422248232, abs=1e-5)
    before = {p.name: p.read_bytes() for p in output.glob("*.csv")}
    _bump(shared, "FXFWD/RATE/EUR/USD/1Y 149.76458056", "FXFWD/RATE/EUR/USD/1Y 249.76458056")
    assert main([str(entry)]) == 0
    assert before == {p.name: p.read_bytes() for p in output.glob("*.csv")}
    key = "CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/10Y"
    _bump(shared, key + " -0.006432", key + " -0.006332")
    assert main([str(entry)]) == 0
    assert float(_fx(output)[0]["NPV(Base)"]) == pytest.approx(178601.179441, abs=1e-5)


def test_forward_points_scale_and_unsupported_variants_preserve_output(book):
    entry, shared, output = book
    path = entry.parent / "portfolio_parsensi.xml"
    tree = ET.parse(path)
    tree.find(".//FxForwardData/ValueDate").text = "2016-08-05"
    tree.write(path)
    assert main([str(entry)]) == 0
    assert float(_fx(output)[0]["NPV(Base)"]) == pytest.approx(34285.054210, abs=1e-5)
    key = "FXFWD/RATE/EUR/USD/6M"
    _bump(shared, key + " 66.63106248", key + " 76.63106248")
    assert main([str(entry)]) == 0
    assert float(_fx(output)[0]["NPV(Base)"]) == pytest.approx(35133.310022, abs=1e-5)
    before = {p.name: p.read_bytes() for p in output.glob("*.csv")}
    assert set(before) == {"npv.csv", "flows.csv"}
    config = shared / "curveconfig.xml"
    for variant in ("FXFWD/PRICE/EUR/USD/6M", "FXFWD/RATE/USD/EUR/6M"):
        tree = ET.parse(config)
        usd = tree.find(".//YieldCurve[CurveId='USD-IN-EUR']")
        next(q for q in usd.iter("Quote") if q.text in {key, "FXFWD/PRICE/EUR/USD/6M"}).text = variant
        tree.write(config)
        assert main([str(entry)]) == 255
        assert before == {p.name: p.read_bytes() for p in output.glob("*.csv")}


def test_reversed_fx_uses_trade_direction_without_inverting_curve_quote(book):
    entry, _, output = book
    path = entry.parent / "portfolio_parsensi.xml"
    tree = ET.parse(path)
    trade = tree.find(".//FxForwardData")
    trade.find("ValueDate").text = "2016-09-14"
    for field in ("Currency", "Amount"):
        buy, sell = trade.find("Bought" + field), trade.find("Sold" + field)
        buy.text, sell.text = sell.text, buy.text
    tree.write(path)
    assert main([str(entry)]) == 0
    npv, = _fx(output)
    assert npv["NpvCurrency"] == "EUR"
    assert float(npv["NPV(Base)"]) == pytest.approx(-35741.386032, abs=1e-5)
    legs = {row["Currency"]: float(row["Amount"]) for row in _fx(output, "flows")}
    assert legs == {"USD": 1100000, "EUR": -1000000}
