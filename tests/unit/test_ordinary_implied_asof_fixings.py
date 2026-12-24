"""Same-day fixing policy and coupon-period projection regressions."""

from copy import deepcopy
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.engine import run


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"
ASOF = "20160205"


def _case(path, *, imply_today="Y", fixing=None, cutoff=None, end_dates=("20160429",)):
    path.mkdir(parents=True, exist_ok=True)
    inputs = path / "Input"
    shutil.copytree(FIXTURE, inputs)
    market = inputs / "market_20160205_flat.txt"
    market.write_text(market.read_text().replace(
        "20160205 ZERO/RATE/EUR/EUR6M/A360/1Y 0.021\n",
        "20160205 ZERO/RATE/EUR/EUR6M/A360/1Y 0.0211\n",
    ), encoding="utf-8")

    ore = inputs / "ore.xml"
    tree = ET.parse(ore)
    setup = tree.find("./Setup")
    setup.find("./Parameter[@name='implyTodaysFixings']").text = imply_today
    if cutoff is not None:
        ET.SubElement(setup, "Parameter", name="fixingCutoff").text = cutoff
    tree.write(ore, encoding="utf-8", xml_declaration=True)

    portfolio = inputs / "portfolio_swap.xml"
    portfolio_tree = ET.parse(portfolio)
    port = portfolio_tree.getroot()
    exemplar = port.find("./Trade")
    assert exemplar is not None
    first_end = end_dates[0]
    for leg in exemplar.findall("./SwapData/LegData"):
        rules = leg.find("./ScheduleData/Rules")
        rules.find("./StartDate").text = "20160209"
        rules.find("./EndDate").text = first_end
        if leg.findtext("./LegType") == "Fixed":
            leg.find("./DayCounter").text = "30E/360"
        else:
            leg.find("./DayCounter").text = "A365F"

    trades = [exemplar]
    for end in end_dates[1:]:
        trade = deepcopy(exemplar)
        trade.set("id", f"Short_{end}")
        for rules in trade.findall("./SwapData/LegData/ScheduleData/Rules"):
            rules.find("./EndDate").text = end
        port.append(trade)
        trades.append(trade)
    if len(end_dates) > 1:
        trades[0].set("id", f"Short_{end_dates[0]}")
    portfolio_tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    fixing_file = inputs / "fixings_20160205.txt"
    fixing_file.write_text(
        f"{ASOF} EUR-EURIBOR-6M {fixing:.12g}\n" if fixing is not None else "",
        encoding="utf-8",
    )
    return ore


def _floating_rows(result):
    return {priced.flow.trade_id: priced for priced in result.cashflows
            if priced.flow.leg_no == 1}


def test_implied_today_fixing_obeys_loader_cutoff(tmp_path):
    # Native CSVLoader ignores a same-day record under imply=Y unless the
    # independent fixingCutoff admits it. The no-cutoff case must reforecast.
    projected_ore = _case(tmp_path / "projected", fixing=0.03)
    projected = run(projected_ore)
    projected_row = _floating_rows(projected)["Swap_20y"].flow
    assert projected_row.fixing_date.isoformat() == "2016-02-05"
    assert projected_row.fixing_value == pytest.approx(0.0209229572120894, abs=2e-10, rel=0)
    assert projected_row.fixing_value != pytest.approx(0.03, abs=1e-12, rel=0)
    assert projected.npvs["Swap_20y"] == pytest.approx(804.405882680832, abs=5e-7, rel=0)

    admitted_ore = _case(tmp_path / "admitted", fixing=0.03, cutoff="2016-02-05")
    admitted = run(admitted_ore)
    admitted_row = _floating_rows(admitted)["Swap_20y"].flow
    assert admitted_row.fixing_date.isoformat() == "2016-02-05"
    assert admitted_row.fixing_value == 0.03
    assert admitted.npvs["Swap_20y"] == pytest.approx(-18998.7928834364, abs=5e-7, rel=0)


def test_implied_fixings_are_projected_for_each_contractual_period(tmp_path):
    ore = _case(tmp_path, end_dates=("20160429", "20160510"))
    result = run(ore)
    rows = _floating_rows(result)
    first = rows["Short_20160429"].flow
    second = rows["Short_20160510"].flow

    assert first.fixing_date == second.fixing_date
    assert first.fixing_date.isoformat() == "2016-02-05"
    assert first.accrual_end.isoformat() == "2016-04-29"
    assert second.accrual_end.isoformat() == "2016-05-10"
    assert first.fixing_value == pytest.approx(0.0209229572120894, abs=2e-10, rel=0)
    assert second.fixing_value == pytest.approx(0.0209296364459324, abs=2e-10, rel=0)
    assert first.fixing_value != second.fixing_value
    assert result.npvs["Short_20160429"] == pytest.approx(804.405882680832, abs=5e-7, rel=0)
    assert result.npvs["Short_20160510"] == pytest.approx(897.892787572586, abs=5e-7, rel=0)
