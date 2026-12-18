import csv
from datetime import date, datetime
from pathlib import Path
from shutil import copytree
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.ore_fixed_historical import run_fixed_historical
from ingot.engine import run
from ingot.errors import UnsupportedInputError
from tests.fixtures.test_source_roots import NATIVE_EXAMPLES


def test_source_fx_ordinary_and_one_window_reconcile_both_legs(tmp_path):
    inputs = NATIVE_EXAMPLES / "MarketRisk/Input"
    if not (inputs / "HistSimVar").is_dir():
        pytest.skip("pinned public historical market inputs are unavailable")
    market = tmp_path / "Input/HistSimVar"
    copytree(inputs / "HistSimVar", market)
    swap_portfolio = Path(__file__).parents[2] / "fixtures/minimal_eur_swap/Input/portfolio_swap.xml"
    book = ET.parse(swap_portfolio)
    swap = book.find("./Trade/SwapData")
    for leg in swap.findall("./LegData"):
        if leg.findtext("LegType") != "Fixed":
            swap.remove(leg)
    forward_id = "FXFWD_EURUSD_10Y"
    book.getroot().append(ET.parse(inputs / "portfolio.xml").find(f"./Trade[@id='{forward_id}']"))
    book.write(market / "mixed.xml")

    entry = ET.parse(inputs / "ore_histsimvar.xml")
    entry.find("./Setup/Parameter[@name='portfolioFile']").text = "mixed.xml"
    historical = tmp_path / "historical.xml"
    entry.write(historical)
    analytics = entry.find("./Analytics")
    analytics.clear()
    analytic = ET.SubElement(analytics, "Analytic", type="npv")
    for key, value in (("active", "Y"), ("outputFileName", "npv.csv"), ("baseCurrency", "EUR")):
        ET.SubElement(analytic, "Parameter", name=key).text = value
    ordinary = tmp_path / "ordinary.xml"
    entry.write(ordinary)

    marked = run(ordinary)
    assert set(marked.npvs) == {"Swap_20y", forward_id}
    assert next(v for v in marked.valuations if v.trade_id == forward_id).maturity == date(2026, 3, 3)
    window = dict(start=date(2016, 12, 30), end=date(2017, 1, 17),
                  available_at=datetime.fromisoformat("2017-01-18T12:00:00+00:00"),
                  cutoff=datetime.fromisoformat("2019-12-30T23:00:00+00:00"))
    actual = run_fixed_historical(historical, ordinary, **window)
    assert actual["discount_references"] == {"EUR": "Yield/EUR/EUR-EONIA", "USD": "Yield/USD/USD-IN-EUR"}
    assert actual["asof"] == "2019-12-30"
    assert len(actual["factor_inventory"]) == 85
    assert sum(factor["use"] == "discount" for factor in actual["factor_inventory"]) == 24
    fx, = (factor for factor in actual["factor_inventory"] if factor["key"] == "FXSpot/USDEUR/0")
    assert fx["use"] == "fx_spot_eur_per_usd"
    assert fx["base"] == 1. / 1.1199
    assert fx["target"] == pytest.approx(fx["base"] * fx["end"] / fx["start"])
    for state, rows in actual["fx_legs"][forward_id].items():
        assert [(row["currency"], row["amount"], row["pay_date"]) for row in rows] == [
            ("EUR", 1_000_000., "2026-03-03"), ("USD", -1_100_000., "2026-03-03"),
        ]
        assert sum(row["pv_base"] for row in rows) == pytest.approx(actual["trades"][forward_id][state])

    archive = market / "scenarios.csv"
    with archive.open(newline="") as stream:
        rows = list(csv.reader(stream))
    start = next(row for row in rows if row[0] == "30/12/2016")
    end = next(row for row in rows if row[0] == "17/01/2017")
    with archive.open("w", newline="") as stream:
        csv.writer(stream).writerows([rows[0], start, [end[0], *start[1:]]])
    unchanged = run_fixed_historical(historical, ordinary, **window)
    assert all(row["pnl"] == 0. for row in unchanged["trades"].values())
    assert all(unchanged["trades"][trade]["base"] == actual["trades"][trade]["base"]
               for trade in marked.npvs)

    config = market / "todaysmarket.xml"
    config.write_text(config.read_text().replace("Yield/USD/USD-IN-EUR", "Yield/USD/USD-FedFunds"))
    with pytest.raises(UnsupportedInputError, match="selected USD-IN-EUR"):
        run(ordinary)
