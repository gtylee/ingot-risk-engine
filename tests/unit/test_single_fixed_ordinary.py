import csv
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.engine import run
from ingot.errors import UnsupportedInputError


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"


def fixed_case(tmp_path, *, extra_term=False):
    inputs = tmp_path / "Input"
    shutil.copytree(FIXTURE, inputs)
    portfolio = inputs / "portfolio_swap.xml"
    tree = ET.parse(portfolio)
    data = tree.find("./Trade/SwapData")
    for leg in data.findall("LegData"):
        if leg.findtext("LegType") != "Fixed":
            data.remove(leg)
    leg = data.find("LegData")
    leg.find("Payer").text = "true"
    leg.find(".//StartDate").text = "20150205"
    leg.find(".//EndDate").text = "20170205"
    if extra_term:
        ET.SubElement(leg, "PaymentLag").text = "2"
    tree.write(portfolio)
    # Preserve rate quotes and make the selected date spelling match the public case.
    market = inputs / "market_20160205_flat.txt"
    market.write_text(market.read_text().replace("20160205 ", "2016-02-05 "))
    return inputs / "ore.xml"


def test_single_fixed_ordinary_signed_and_ex_payment(tmp_path):
    entrypoint = fixed_case(tmp_path)
    with pytest.raises(UnsupportedInputError, match="one fixed and one floating"):
        read_request(entrypoint)
    result = run(entrypoint)
    assert len(result.cashflows) == 1
    (priced,) = result.cashflows
    assert priced.flow.cashflow_no == 2
    assert priced.flow.fixing_date is None
    assert priced.amount < 0
    assert result.npvs["Swap_20y"] == priced.present_value
    with (tmp_path / "Output/flows.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["Currency"] == "EUR"
    assert row["CashflowNo"] == "2"
    assert float(row["Amount"]) == pytest.approx(priced.amount, abs=.00005)


def test_single_fixed_ordinary_refuses_unrepresented_payment_lag(tmp_path):
    entrypoint = fixed_case(tmp_path, extra_term=True)
    with pytest.raises(UnsupportedInputError, match="PaymentLag"):
        run(entrypoint)
    assert not (tmp_path / "Output/npv.csv").exists()
