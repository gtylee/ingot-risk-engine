from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError


ROOT = Path(__file__).resolve().parents[2] / "fixtures"


def _mutated(tmp_path, fixture, edit):
    input_dir = tmp_path / "Input"
    shutil.copytree(ROOT / fixture / "Input", input_dir)
    portfolio = input_dir / "portfolio_swap.xml"
    tree = ET.parse(portfolio)
    edit(tree.getroot())
    tree.write(portfolio)
    return input_dir / "ore.xml"


@pytest.mark.parametrize("fixture", ["minimal_eur_swap", "eur_cap_floor", "fx_gbp_usd"])
def test_supported_raw_fixtures_still_parse(fixture):
    read_request(ROOT / fixture / "Input" / "ore.xml")


@pytest.mark.parametrize("path,value,match", [
    ("./SwapData/LegData[2]/FloatingLegData/Gearings/Gearing", "2", "floating gearing"),
    ("./SwapData/LegData[2]/PaymentLag", "5", "PaymentLag"),
    ("./SwapData/LegData[1]/Notionals/Exchanges/NotionalInitialExchange", "true", "notional exchanges"),
    ("./SwapData/LegData[2]/FloatingLegData/Caps/Cap", "0.05", "floating leg caps"),
    ("./SwapData/LegData[2]/FloatingLegData/Floors/Floor", "0.01", "floating leg floors"),
    ("./SwapData/LegData[1]/PaymentCalendar", "TARGET", "PaymentCalendar"),
    ("./SwapData/LegData[1]/NotionalPaymentLag", "2", "NotionalPaymentLag"),
    ("./SwapData/LegData[2]/FloatingLegData/HasSubPeriods", "true", "HasSubPeriods"),
    ("./SwapData/LegData[2]/FloatingLegData/IsAveraged", "true", "IsAveraged"),
    ("./SwapData/LegData[2]/FloatingLegData/IncludeSpread", "true", "IncludeSpread"),
    ("./SwapData/LegData[2]/PaymentSchedule/Rules/Tenor", "1M", "PaymentSchedule"),
    ("./SwapData/LegData[2]/FloatingLegData/FixingSchedule/Rules/Tenor", "1M", "FixingSchedule"),
    ("./SwapData/LegData[2]/FloatingLegData/ResetSchedule/Rules/Tenor", "1M", "ResetSchedule"),
    ("./SwapData/LegData[2]/FloatingLegData/HistoricalFixings/Fixing", "0.01", "HistoricalFixings"),
    ("./SwapData/LegData[2]/FloatingLegData/Lookback", "2D", "Lookback"),
    ("./SwapData/LegData[2]/FloatingLegData/RateCutoff", "2", "RateCutoff"),
    ("./SwapData/LegData[2]/FloatingLegData/LastRecentPeriod", "1M", "LastRecentPeriod"),
    ("./SwapData/LegData[2]/FloatingLegData/NakedOption", "true", "NakedOption"),
    ("./SwapData/LegData[2]/Indexings/Indexing/Index", "EUR-EURIBOR-6M", "Indexings"),
])
def test_economic_swap_terms_fail_closed(tmp_path, path, value, match):
    def edit(root):
        trade = root.find("./Trade")
        assert trade is not None
        parent_path, tag = path.rsplit("/", 1)
        parent = trade.find(parent_path)
        if parent is None:
            parts = parent_path.split("/")
            parent = trade
            for part in parts[1:]:
                child = parent.find(part)
                if child is None:
                    child = ET.SubElement(parent, part)
                parent = child
        ET.SubElement(parent, tag).text = value
    with pytest.raises(UnsupportedInputError, match=match):
        read_request(_mutated(tmp_path, "minimal_eur_swap", edit))


def test_cash_settled_fx_with_settlement_terms_fails_closed(tmp_path):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Cash"
        terms = ET.SubElement(data, "SettlementData")
        ET.SubElement(terms, "Currency").text = "USD"
        ET.SubElement(terms, "FXIndex").text = "GBP-USD"
    with pytest.raises(UnsupportedInputError, match="FX Settlement"):
        read_request(_mutated(tmp_path, "fx_gbp_usd", edit))


@pytest.mark.parametrize("field,match", [("Notional", "dated or varying notionals"),
                                         ("Rate", "dated or varying fixed rates")])
def test_dated_notional_and_rate_fail_closed(tmp_path, field, match):
    def edit(root):
        first = root.find("./Trade/SwapData/LegData[1]")
        assert first is not None
        path = "./Notionals/Notional" if field == "Notional" else "./FixedLegData/Rates/Rate"
        first.find(path).set("startDate", "20160205")
    with pytest.raises(UnsupportedInputError, match=match):
        read_request(_mutated(tmp_path, "minimal_eur_swap", edit))


def test_physical_fx_with_settlement_data_fails_closed(tmp_path):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Physical"
        terms = ET.SubElement(data, "SettlementData")
        ET.SubElement(terms, "Date").text = "2017-02-07"
    with pytest.raises(UnsupportedInputError, match="FX SettlementData"):
        read_request(_mutated(tmp_path, "fx_gbp_usd", edit))


def test_explicit_physical_fx_and_zero_payment_lag_are_accepted(tmp_path):
    def edit(root):
        trade = root.find("./Trade")
        assert trade is not None
        for leg in trade.findall("./SwapData/LegData"):
            ET.SubElement(leg, "PaymentLag").text = "0"
    read_request(_mutated(tmp_path, "minimal_eur_swap", edit))

    def fx_edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Physical"
    read_request(_mutated(tmp_path / "fx", "fx_gbp_usd", fx_edit))


def test_explicit_false_floating_defaults_are_accepted(tmp_path):
    def edit(root):
        floating = root.find("./Trade/SwapData/LegData[2]/FloatingLegData")
        assert floating is not None
        for tag in ("HasSubPeriods", "IsAveraged", "IncludeSpread"):
            ET.SubElement(floating, tag).text = "false"
    read_request(_mutated(tmp_path, "minimal_eur_swap", edit))
