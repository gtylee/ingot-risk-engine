from datetime import date
from pathlib import Path
import shutil
import csv
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.lifecycle import PathObservation, advance, compile_lifecycle, initial_state, replay_path
from ingot.scenario_identity import ScenarioIdentity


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


@pytest.mark.parametrize(
    "reverse,expected_local,expected_base",
    [(False, 36.924223, 35.167836), (True, -26.374457, -35.167841)],
)
def test_cash_fx_public_entrypoint_uses_native_raw_index_spot_and_currency_orientation(
        tmp_path, reverse, expected_local, expected_base):
    def edit(root):
        trades = root.findall("./Trade")
        for extra in trades[1:]:
            root.remove(extra)
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        if reverse:
            for a, b in (("BoughtCurrency", "SoldCurrency"),
                         ("BoughtAmount", "SoldAmount")):
                left, right = data.find(a), data.find(b)
                left.text, right.text = right.text, left.text
        ET.SubElement(data, "Settlement").text = "Cash"
        settlement = ET.SubElement(data, "SettlementData")
        ET.SubElement(settlement, "Currency").text = "GBP" if reverse else "USD"
        ET.SubElement(settlement, "FXIndex").text = (
            "FX-ECB-USD-GBP" if reverse else "FX-ECB-GBP-USD")
        ET.SubElement(settlement, "Date").text = "2017-02-10"

    ore = _mutated(tmp_path, "fx_gbp_usd", edit)
    from ingot.engine import run
    result = run(ore)
    value = result.valuations[0]
    assert value.npv_currency == ("GBP" if reverse else "USD")
    assert value.npv_local == pytest.approx(expected_local, abs=1e-5)
    assert result.npvs[value.trade_id] == pytest.approx(expected_base, abs=1e-5)
    assert result.context.base_currency == "EUR"


def test_cash_fx_future_inverse_index_forecast_stays_in_contract_orientation(tmp_path):
    from ingot.engine import run

    def make(index):
        case_dir = tmp_path / index.replace("/", "_")
        case_dir.mkdir()
        def edit(root):
            for extra in root.findall("./Trade")[1:]:
                root.remove(extra)
            data = root.find("./Trade/FxForwardData")
            assert data is not None
            ET.SubElement(data, "Settlement").text = "Cash"
            settlement = ET.SubElement(data, "SettlementData")
            ET.SubElement(settlement, "Currency").text = "USD"
            ET.SubElement(settlement, "FXIndex").text = index
            ET.SubElement(settlement, "Date").text = "2017-02-10"
        return _mutated(case_dir, "fx_gbp_usd", edit)

    direct = run(make("FX-ECB-GBP-USD")).valuations[0]
    inverse = run(make("FX-ECB-USD-GBP")).valuations[0]
    assert inverse.npv_local == pytest.approx(direct.npv_local, abs=1e-8)
    assert direct.npv_local == pytest.approx(36.924223, abs=1e-5)


@pytest.mark.parametrize(
    "imply_today,index,fixing_value,expected_npv,value_date,fixing_date", [
    ("N", "FX-ECB-GBP-USD", 1.0, -399862.888964, "2016-02-06", "2016-02-05"),
    ("N", "FX-ECB-USD-GBP", 0.5, 599794.333446, "2016-02-06", "2016-02-05"),
    ("Y", "FX-ECB-GBP-USD", 1.0, None, "2016-02-06", "2016-02-05"),
    ("N", "FX-ECB-GBP-USD", 1.0, -399862.888964, "2016-02-04", "2016-02-04"),
    ("N", "FX-ECB-USD-GBP", 0.5, 599794.333446, "2016-02-04", "2016-02-04"),
])
def test_cash_fx_asof_fixing_obeys_imply_today_policy(
        tmp_path, imply_today, index, fixing_value, expected_npv, value_date, fixing_date):
    from ingot.engine import run

    def edit(root):
        for extra in root.findall("./Trade")[1:]:
            root.remove(extra)
        data = root.find("./Trade/FxForwardData")
        assert data is not None
        data.find("ValueDate").text = value_date
        ET.SubElement(data, "Settlement").text = "Cash"
        settlement = ET.SubElement(data, "SettlementData")
        ET.SubElement(settlement, "Currency").text = "USD"
        ET.SubElement(settlement, "FXIndex").text = index
        ET.SubElement(settlement, "Date").text = "2016-02-10"

    case_dir = tmp_path / imply_today
    case_dir.mkdir()
    ore = _mutated(case_dir, "fx_gbp_usd", edit)
    input_dir = ore.parent
    fixing_file = input_dir / "fixings_20160205.txt"
    fixing_file.write_text(f"{fixing_date} {index} {fixing_value}\n")
    tree = ET.parse(ore)
    tree.getroot().find("./Setup/Parameter[@name='implyTodaysFixings']").text = imply_today
    tree.write(ore)
    value = run(ore).valuations[0]
    if imply_today == "N":
        assert value.npv_local == pytest.approx(expected_npv, abs=1e-5)
    else:
        no_fixing_dir = tmp_path / "Y-no-fixing"
        no_fixing_dir.mkdir()
        no_fixing_ore = _mutated(no_fixing_dir, "fx_gbp_usd", edit)
        no_fixing_path = no_fixing_ore.parent / "fixings_20160205.txt"
        no_fixing_path.write_text("")
        tree = ET.parse(no_fixing_ore)
        tree.getroot().find("./Setup/Parameter[@name='implyTodaysFixings']").text = "Y"
        tree.write(no_fixing_ore)
        no_fixing_value = run(no_fixing_ore).valuations[0]
        assert value.npv_local == pytest.approx(no_fixing_value.npv_local, abs=1e-8)


def test_cash_fx_asof_fixing_n_policy_fails_when_source_is_missing(tmp_path):
    from ingot.engine import run

    def edit(root):
        for extra in root.findall("./Trade")[1:]:
            root.remove(extra)
        data = root.find("./Trade/FxForwardData")
        data.find("ValueDate").text = "2016-02-06"
        ET.SubElement(data, "Settlement").text = "Cash"
        settlement = ET.SubElement(data, "SettlementData")
        ET.SubElement(settlement, "Currency").text = "USD"
        ET.SubElement(settlement, "FXIndex").text = "FX-ECB-GBP-USD"
        ET.SubElement(settlement, "Date").text = "2016-02-10"

    tmp_path.mkdir(exist_ok=True)
    ore = _mutated(tmp_path, "fx_gbp_usd", edit)
    (ore.parent / "fixings_20160205.txt").write_text("")
    tree = ET.parse(ore)
    tree.getroot().find("./Setup/Parameter[@name='implyTodaysFixings']").text = "N"
    tree.write(ore)
    with pytest.raises(UnsupportedInputError, match="missing required historical FX fixing"):
        run(ore)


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


def test_ore_fx_swap_raw_terms_keep_parent_and_signed_near_far_components(tmp_path):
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
    swap = request.portfolio[-1]
    assert swap.trade_id == "FXSWP_EURUSD"
    near, far = swap.components()
    assert (near.trade_id, near.maturity, near.bought_currency, near.bought_amount,
            near.sold_currency, near.sold_amount) == (
                "FXSWP_EURUSD.near", date(2017, 2, 8), "EUR", 1_000_000, "USD", 1_400_000)
    assert (far.trade_id, far.maturity, far.bought_currency, far.bought_amount,
            far.sold_currency, far.sold_amount) == (
                "FXSWP_EURUSD.far", date(2018, 2, 8), "USD", 1_350_000, "EUR", 1_000_000)
    assert request.fx_settlement_dates[near.trade_id] == near.maturity
    assert request.fx_settlement_dates[far.trade_id] == far.maturity


def test_raw_fx_swap_near_far_lifecycle_pays_under_one_parent_id(tmp_path):
    def edit(root):
        for extra in root.findall("./Trade")[1:]:
            root.remove(extra)
        trade = ET.SubElement(root, "Trade", id="FXSWP_EURUSD")
        ET.SubElement(trade, "TradeType").text = "FxSwap"
        envelope = ET.SubElement(trade, "Envelope")
        ET.SubElement(envelope, "CounterParty").text = "CPTY_A"
        ET.SubElement(envelope, "NettingSetId").text = "NS"
        data = ET.SubElement(trade, "FxSwapData")
        for name, value in (("NearDate", "2017-02-08"), ("NearBoughtCurrency", "EUR"),
                            ("NearBoughtAmount", "1000000"), ("NearSoldCurrency", "USD"),
                            ("NearSoldAmount", "1400000"), ("FarDate", "2018-02-08"),
                            ("FarBoughtAmount", "1350000"), ("FarSoldAmount", "1000000"),
                            ("Settlement", "Cash")):
            ET.SubElement(data, name).text = value

    request = read_request(_mutated(tmp_path, "fx_gbp_usd", edit), trade_ids=("FXSWP_EURUSD",))
    trade = request.portfolio[0]
    plan = compile_lifecycle(
        request.portfolio, request.context.asof, request=request,
        observation_dates=(request.context.asof, trade.near_date, trade.far_date))
    assert [(event.event_id, event.event_date) for event in plan.events] == [
        ("SETTLEMENT|FXSWP_EURUSD.near", trade.near_date),
        ("MATURITY|FXSWP_EURUSD", trade.far_date),
        ("SETTLEMENT|FXSWP_EURUSD.far", trade.far_date),
    ]
    identity = ScenarioIdentity("fxswap", "EUR", "EUR", "NPV", request.context.asof,
                                "Actual/365 Fixed", (0,))
    opening = initial_state(plan, identity, 0)
    started = advance(plan, opening, PathObservation(request.context.asof))
    near_state = advance(plan, started, PathObservation(trade.near_date))
    assert {cashflow_id.leg_no for cashflow_id in near_state.remaining_cashflow_ids} == {2, 3}
    far_state = advance(plan, near_state, PathObservation(trade.far_date))
    assert far_state.remaining_cashflow_ids == ()
    result = replay_path(plan, identity, 0, tuple(PathObservation(day) for day in
                         (request.context.asof, trade.near_date, trade.far_date)))
    assert [(row.cashflow_id.trade_id, row.cashflow_id.leg_no, row.currency, row.signed_amount,
             row.netting_set) for row in result.paid_ledger] == [
        ("FXSWP_EURUSD", 0, "EUR", 1_000_000, "NS"),
        ("FXSWP_EURUSD", 1, "USD", -1_400_000, "NS"),
        ("FXSWP_EURUSD", 2, "USD", 1_350_000, "NS"),
        ("FXSWP_EURUSD", 3, "EUR", -1_000_000, "NS"),
    ]
    assert result.remaining_cashflow_ids == ()


def test_fxswap_public_pricing_aggregates_once_and_keeps_leg_valuations(tmp_path):
    def edit(root):
        for extra in root.findall("./Trade")[1:]:
            root.remove(extra)
        trade = ET.SubElement(root, "Trade", id="FXSWP_EURUSD")
        ET.SubElement(trade, "TradeType").text = "FxSwap"
        envelope = ET.SubElement(trade, "Envelope")
        ET.SubElement(envelope, "CounterParty").text = "CPTY_A"
        ET.SubElement(envelope, "NettingSetId").text = "NS"
        data = ET.SubElement(trade, "FxSwapData")
        for name, value in (("NearDate", "2017-02-08"), ("NearBoughtCurrency", "EUR"),
                            ("NearBoughtAmount", "1000000"), ("NearSoldCurrency", "USD"),
                            ("NearSoldAmount", "1400000"), ("FarDate", "2018-02-08"),
                            ("FarBoughtAmount", "1350000"), ("FarSoldAmount", "1000000"),
                            ("Settlement", "Cash")):
            ET.SubElement(data, name).text = value

    ore = _mutated(tmp_path, "fx_gbp_usd", edit)
    from ingot.engine import run
    result = run(ore)
    valuation = next(value for value in result.valuations if value.trade_id == "FXSWP_EURUSD")
    components = [value for value in result.fx_swap_legs if value.trade_id == "FXSWP_EURUSD"]
    assert [(value.leg, value.valuation.trade_id) for value in components] == [
        ("near", "FXSWP_EURUSD.near"), ("far", "FXSWP_EURUSD.far")]
    assert valuation.npv_currency == "EUR"
    assert valuation.npv_local == pytest.approx(-57_945.024410, abs=1e-5)
    assert valuation.notional == pytest.approx(1_350_000)
    assert valuation.notional_currency == "USD"
    assert components[0].valuation.npv_base == pytest.approx(-320_179.673104, abs=1e-5)
    assert components[1].valuation.npv_base == pytest.approx(262_234.648693, abs=1e-5)
    assert valuation.npv_base == pytest.approx(sum(value.valuation.npv_base for value in components))
    assert "FXSWP_EURUSD" in result.npvs
    assert not any(trade_id.endswith((".near", ".far")) for trade_id in result.npvs)
    rows = (tmp_path / "Output" / "npv.csv").read_text().splitlines()
    assert len(rows) == 3
    assert rows[-1].startswith("FXSWP_EURUSD,FxSwap,")


def test_fxswap_cashflow_analytic_reports_native_parent_legs_once(tmp_path):
    def portfolio_edit(root):
        for trade in root.findall("./Trade"):
            root.remove(trade)
        trade = ET.SubElement(root, "Trade", id="FXSWP_EURUSD")
        ET.SubElement(trade, "TradeType").text = "FxSwap"
        envelope = ET.SubElement(trade, "Envelope")
        ET.SubElement(envelope, "CounterParty").text = "CPTY_A"
        ET.SubElement(envelope, "NettingSetId").text = "NS"
        data = ET.SubElement(trade, "FxSwapData")
        for name, value in (("NearDate", "2017-02-08"), ("NearBoughtCurrency", "EUR"),
                            ("NearBoughtAmount", "1000000"), ("NearSoldCurrency", "USD"),
                            ("NearSoldAmount", "1400000"), ("FarDate", "2018-02-08"),
                            ("FarBoughtAmount", "1350000"), ("FarSoldAmount", "1000000"),
                            ("Settlement", "Cash")):
            ET.SubElement(data, name).text = value

    def ore_edit(root):
        root.find("./Analytics/Analytic[@type='cashflow']/Parameter[@name='active']").text = "Y"

    ore = _mutated_case(tmp_path, "fx_gbp_usd", portfolio_edit, ore_edit)
    from ingot.engine import run
    result = run(ore)
    assert set(result.npvs) == {"FXSWP_EURUSD"}
    report = tmp_path / "Output" / "flows.csv"
    with report.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["#TradeId"] == "FXSWP_EURUSD"]
    assert [(row["#TradeId"], row["Type"], row["CashflowNo"], row["LegNo"],
             row["PayDate"], row["FlowType"], row["Currency"]) for row in rows] == [
        ("FXSWP_EURUSD", "FxSwap", "1", "0", "2017-02-08", "Notional", "EUR"),
        ("FXSWP_EURUSD", "FxSwap", "1", "1", "2017-02-08", "Notional", "USD"),
        ("FXSWP_EURUSD", "FxSwap", "1", "2", "2018-02-08", "Notional", "USD"),
        ("FXSWP_EURUSD", "FxSwap", "1", "3", "2018-02-08", "Notional", "EUR"),
    ]
    assert [float(row["Amount"]) for row in rows] == [1_000_000, -1_400_000,
                                                       1_350_000, -1_000_000]
    assert all(row["Coupon"] == "#N/A" and row["Notional"] == "#N/A" for row in rows)
    assert sum(float(row["PresentValue(Base)"]) for row in rows) == pytest.approx(
        result.npvs["FXSWP_EURUSD"])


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
