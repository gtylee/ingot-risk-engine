from datetime import date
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


def _mutated_case(tmp_path, fixture, portfolio_edit=None, ore_edit=None):
    input_dir = tmp_path / "Input"
    shutil.copytree(ROOT / fixture / "Input", input_dir)
    if portfolio_edit is not None:
        portfolio = input_dir / "portfolio_swap.xml"
        tree = ET.parse(portfolio)
        portfolio_edit(tree.getroot())
        tree.write(portfolio)
    ore_xml = input_dir / "ore.xml"
    if ore_edit is not None:
        tree = ET.parse(ore_xml)
        ore_edit(tree.getroot())
        tree.write(ore_xml)
    return ore_xml


@pytest.mark.parametrize("fixture", ["minimal_eur_swap", "eur_cap_floor", "fx_gbp_usd"])
def test_supported_raw_fixtures_still_parse(fixture):
    read_request(ROOT / fixture / "Input" / "ore.xml")


@pytest.mark.parametrize("reverse", [False, True])
def test_cash_fx_forward_source_terms_resolve_index_orientation_and_payment_date(
        tmp_path, reverse):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        bought, sold = (data.find("BoughtCurrency"), data.find("SoldCurrency"))
        if reverse:
            bought.text, sold.text = sold.text, bought.text
            bought_amount, sold_amount = data.find("BoughtAmount"), data.find("SoldAmount")
            bought_amount.text, sold_amount.text = sold_amount.text, bought_amount.text
        ET.SubElement(data, "Settlement").text = "Cash"
        settlement = ET.SubElement(data, "SettlementData")
        ET.SubElement(settlement, "Currency").text = "GBP" if reverse else "USD"
        ET.SubElement(settlement, "FXIndex").text = (
            "FX-TR20H-USD-GBP" if reverse else "FX-TR20H-GBP-USD")
        # ORE's explicit Date takes precedence over the populated Rules node.
        ET.SubElement(settlement, "Date").text = "2017-02-10"
        rules = ET.SubElement(settlement, "Rules")
        ET.SubElement(rules, "PaymentLag").text = "9M"
        ET.SubElement(rules, "PaymentCalendar").text = "USD"
        ET.SubElement(rules, "PaymentConvention").text = "Following"

    ore = _mutated(tmp_path, "fx_gbp_usd", edit)
    request = read_request(ore)
    trade = request.portfolio[0]
    assert trade.settlement == "Cash"
    assert trade.settlement_currency == ("GBP" if reverse else "USD")
    assert trade.fixing_index == ("FX-TR20H-USD-GBP" if reverse else "FX-TR20H-GBP-USD")
    assert trade.fixing_date == date(2017, 2, 6)
    assert trade.payment_date == date(2017, 2, 10)
    assert request.fx_settlement_dates[trade.trade_id] == date(2017, 2, 10)
    assert request.context.base_currency == "EUR"  # reporting currency is outside the FX pair


def test_cash_fx_payment_date_uses_rules_only_when_explicit_date_is_absent(tmp_path):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Cash"
        settlement = ET.SubElement(data, "SettlementData")
        ET.SubElement(settlement, "Currency").text = "USD"
        ET.SubElement(settlement, "FXIndex").text = "FX-ECB-GBP-USD"
        rules = ET.SubElement(settlement, "Rules")
        ET.SubElement(rules, "PaymentLag").text = "2D"
        ET.SubElement(rules, "PaymentCalendar").text = "US"
        ET.SubElement(rules, "PaymentConvention").text = "Following"

    request = read_request(_mutated(tmp_path, "fx_gbp_usd", edit))
    trade = request.portfolio[0]
    assert trade.payment_date == date(2017, 2, 8)
    assert request.fx_settlement_dates[trade.trade_id] == date(2017, 2, 8)


def test_ore_fx_swap_raw_terms_expand_to_signed_near_far_cash_exposures(tmp_path):
    def edit(root):
        trade = ET.SubElement(root, "Trade", id="FXSWP_EURUSD")
        ET.SubElement(trade, "TradeType").text = "FxSwap"
        envelope = ET.SubElement(trade, "Envelope")
        ET.SubElement(envelope, "CounterParty").text = "CPTY_A"
        ET.SubElement(envelope, "NettingSetId").text = "CPTY_A"
        data = ET.SubElement(trade, "FxSwapData")
        for name, value in (("NearDate", "2017-02-08"), ("NearBoughtCurrency", "EUR"),
                            ("NearBoughtAmount", "1000000"), ("NearSoldCurrency", "USD"),
                            ("NearSoldAmount", "1400000"), ("FarDate", "2018-02-08"),
                            ("FarBoughtAmount", "1350000"), ("FarSoldAmount", "1000000"),
                            ("Settlement", "Cash")):
            ET.SubElement(data, name).text = value

    request = read_request(_mutated(tmp_path, "fx_gbp_usd", edit))
    near, far = request.portfolio[-2:]
    assert (near.trade_id, near.maturity, near.bought_currency, near.bought_amount,
            near.sold_currency, near.sold_amount) == (
                "FXSWP_EURUSD.near", date(2017, 2, 8), "EUR", 1_000_000, "USD", 1_400_000)
    assert (far.trade_id, far.maturity, far.bought_currency, far.bought_amount,
            far.sold_currency, far.sold_amount) == (
                "FXSWP_EURUSD.far", date(2018, 2, 8), "USD", 1_350_000, "EUR", 1_000_000)
    assert request.fx_settlement_dates[near.trade_id] == near.maturity
    assert request.fx_settlement_dates[far.trade_id] == far.maturity


@pytest.mark.parametrize("path,value,match", [
    ("./SwapData/LegData[2]/FloatingLegData/Gearings/Gearing", "2", "floating gearing"),
    ("./SwapData/LegData[2]/PaymentLag", "5", "PaymentLag"),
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


def test_run_request_rejects_notional_exchange_not_represented_by_swap_domain(tmp_path):
    def edit(root):
        trade = root.find("./Trade")
        assert trade is not None
        leg = trade.find("./SwapData/LegData[1]")
        assert leg is not None
        exchanges = ET.SubElement(leg.find("./Notionals"), "Exchanges")
        ET.SubElement(exchanges, "NotionalInitialExchange").text = "true"

    with pytest.raises(UnsupportedInputError, match="NotionalInitialExchange"):
        read_request(_mutated(tmp_path, "minimal_eur_swap", edit))


def test_cash_settled_fx_rejects_malformed_index_contract(tmp_path):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Cash"
        terms = ET.SubElement(data, "SettlementData")
        ET.SubElement(terms, "Currency").text = "USD"
        ET.SubElement(terms, "FXIndex").text = "GBP-USD"
    with pytest.raises(UnsupportedInputError, match="invalid FX index name"):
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


def test_physical_fx_settlement_data_explicit_date_is_respected(tmp_path):
    def edit(root):
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        ET.SubElement(data, "Settlement").text = "Physical"
        terms = ET.SubElement(data, "SettlementData")
        ET.SubElement(terms, "Date").text = "2017-02-07"
    request = read_request(_mutated(tmp_path, "fx_gbp_usd", edit))
    assert request.fx_settlement_dates[request.portfolio[0].trade_id] == date(2017, 2, 7)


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


def test_single_currency_rates_trade_supplies_missing_npv_base_currency(tmp_path):
    def portfolio_edit(root):
        trade = root.find("./Trade")
        assert trade is not None
        for leg in trade.findall("./SwapData/LegData"):
            leg.find("./Currency").text = "USD"
        floating = trade.find("./SwapData/LegData[2]/FloatingLegData/Index")
        assert floating is not None
        floating.text = "USD-LIBOR-6M"

    def ore_edit(root):
        analytic = root.find("./Analytics/Analytic[@type='npv']")
        assert analytic is not None
        base = analytic.find("./Parameter[@name='baseCurrency']")
        assert base is not None
        analytic.remove(base)

    request = read_request(_mutated_case(tmp_path, "minimal_eur_swap", portfolio_edit, ore_edit))
    assert request.context.base_currency == "USD"
    assert {leg.currency for leg in request.portfolio[0].legs} == {"USD"}


def test_ambiguous_portfolio_requires_explicit_npv_base_currency(tmp_path):
    def edit(root):
        analytic = root.find("./Analytics/Analytic[@type='npv']")
        assert analytic is not None
        base = analytic.find("./Parameter[@name='baseCurrency']")
        assert base is not None
        analytic.remove(base)

    with pytest.raises(UnsupportedInputError, match="baseCurrency is required"):
        read_request(_mutated_case(tmp_path, "fx_gbp_usd", ore_edit=edit))


def test_parser_keeps_explicit_base_and_trade_currency_consistent(tmp_path):
    def portfolio_edit(root):
        trade = root.find("./Trade")
        assert trade is not None
        for leg in trade.findall("./SwapData/LegData"):
            leg.find("./Currency").text = "USD"

    def ore_edit(root):
        analytic = root.find("./Analytics/Analytic[@type='npv']")
        assert analytic is not None
        base = analytic.find("./Parameter[@name='baseCurrency']")
        assert base is not None
        base.text = "USD"

    request = read_request(_mutated_case(tmp_path, "minimal_eur_swap", portfolio_edit, ore_edit))
    assert request.context.base_currency == "USD"


def test_capfloor_currency_is_taken_from_trade_and_analytic_context(tmp_path):
    def portfolio_edit(root):
        for trade in root.findall("./Trade"):
            leg = trade.find("./CapFloorData/LegData")
            assert leg is not None
            leg.find("./Currency").text = "USD"
            leg.find("./FloatingLegData/Index").text = "USD-LIBOR-6M"

    def ore_edit(root):
        analytic = root.find("./Analytics/Analytic[@type='npv']")
        assert analytic is not None
        base = analytic.find("./Parameter[@name='baseCurrency']")
        assert base is not None
        base.text = "USD"

    request = read_request(_mutated_case(tmp_path, "eur_cap_floor", portfolio_edit, ore_edit))
    assert request.context.base_currency == "USD"
    assert {trade.currency for trade in request.portfolio} == {"USD"}
