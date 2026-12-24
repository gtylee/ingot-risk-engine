"""Filter ordinary swaps by final adjusted payment, not raw XML end date."""

import copy
import csv
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.engine import run
from ingot.errors import UnsupportedInputError


FIXTURE = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"


def _case(path):
    shutil.copytree(FIXTURE, path / "Input")
    return path / "Input" / "ore.xml"


def _add_swap(port, exemplar, identifier, start, end, term="MF"):
    trade = copy.deepcopy(exemplar)
    trade.set("id", identifier)
    for rules in trade.findall("./SwapData/LegData/ScheduleData/Rules"):
        for name, value in (("StartDate", start), ("EndDate", end), ("TermConvention", term)):
            rules.find(name).text = value
    port.getroot().append(trade)
    return trade


def _write_option(ore, key, value):
    tree = ET.parse(ore)
    ET.SubElement(tree.find("./Setup"), "Parameter", name=key).text = value
    tree.write(ore)


def _set_cashflow_option(ore, key, value):
    tree = ET.parse(ore)
    analytic = tree.find("./Analytics/Analytic[@type='cashflow']")
    old = analytic.find(f"./Parameter[@name='{key}']")
    if old is not None:
        analytic.remove(old)
    ET.SubElement(analytic, "Parameter", name=key).text = value
    tree.write(ore)


def _reports(ore):
    output = ore.parent.parent / "Output"
    return tuple((output / name).read_bytes() for name in ("npv.csv", "flows.csv"))


def test_mixed_portfolio_removes_expired_and_asof_swaps_without_affecting_live_trade(tmp_path):
    ore = _case(tmp_path)
    baseline = run(ore)
    outputs = _reports(ore)
    portfolio = ore.with_name("portfolio_swap.xml")
    port = ET.parse(portfolio)
    (exemplar,) = port.findall("./Trade")
    _add_swap(port, exemplar, "Expired", "20130301", "20150301")
    _add_swap(port, exemplar, "AtAsOf", "20150205", "20160205")
    # 6 February was Saturday: preceding makes both final payments as-of.
    _add_swap(port, exemplar, "AdjustedToAsOf", "20150206", "20160206", "P")
    port.write(portfolio)
    result = run(ore)
    assert result.trades == baseline.trades
    assert result.npvs == baseline.npvs
    assert _reports(ore) == outputs

    _write_option(ore, "includeTodaysCashFlows", "Y")
    with pytest.raises(UnsupportedInputError, match="missing historical fixing"):
        run(ore)
    assert _reports(ore) == outputs

    # Only the accrued coupons payable today need a past fixing. Earlier
    # settled coupons and the expired trade do not require historical data.
    ore.with_name("fixings_20160205.txt").write_text(
        "20150803 EUR-EURIBOR-6M 0.027\n20150804 EUR-EURIBOR-6M 0.026\n")
    included = run(ore)
    assert set(included.npvs) == {"Swap_20y", "AtAsOf", "AdjustedToAsOf"}
    assert included.npvs["Swap_20y"] == baseline.npvs["Swap_20y"]
    assert included.npvs["AtAsOf"] == pytest.approx(74916.666667, abs=5e-7, rel=0)
    assert included.npvs["AdjustedToAsOf"] == pytest.approx(80166.666667, abs=5e-7, rel=0)
    today = [r for r in included.cashflows if r.flow.pay_date.isoformat() == "2016-02-05"]
    assert len(today) == 4
    assert {r.flow.discount_factor for r in today} == {1.}
    assert {r.flow.fixing_value for r in today if r.flow.fixing_date} == {0.026, 0.027}

    # A permissive loader cutoff can retain a future observation for evidence,
    # but it must not become a published fixing or move any live coupon.
    included_output = _reports(ore)
    _write_option(ore, "fixingCutoff", "20160301")
    with ore.with_name("fixings_20160205.txt").open("a") as fixings:
        fixings.write("20160226 EUR-EURIBOR-6M 0.500\n")
    assert run(ore).npvs == included.npvs
    assert _reports(ore) == included_output


def test_only_matured_swaps_publish_headers_not_zero_npv_rows(tmp_path):
    ore = _case(tmp_path)
    portfolio = ore.with_name("portfolio_swap.xml")
    port = ET.parse(portfolio)
    (exemplar,) = port.findall("./Trade")
    port.getroot().remove(exemplar)
    _add_swap(port, exemplar, "Expired", "20130301", "20150301")
    port.write(portfolio)
    result = run(ore)
    assert result.trades == result.cashflows == result.valuations == ()
    assert result.npvs == {}
    for report in _reports(ore):
        reader = csv.DictReader(report.decode().splitlines())
        assert reader.fieldnames[0] == "#TradeId"
        assert list(reader) == []


def test_include_past_cashflows_uses_post_prune_live_trade_selection(tmp_path):
    ore = _case(tmp_path)
    portfolio_path = ore.with_name("portfolio_swap.xml")
    portfolio = ET.parse(portfolio_path)
    (live_trade,) = portfolio.getroot().findall("./Trade")
    for rules in live_trade.findall("./SwapData/LegData/ScheduleData/Rules"):
        rules.find("StartDate").text = "20140205"
        rules.find("EndDate").text = "20170205"
    portfolio.write(portfolio_path)
    ore.with_name("fixings_20160205.txt").write_text(
        "2014-02-03 EUR-EURIBOR-6M 0.01\n"
        "2014-08-01 EUR-EURIBOR-6M 0.012\n"
        "2015-02-03 EUR-EURIBOR-6M 0.01\n"
        "2015-08-03 EUR-EURIBOR-6M 0.02\n"
        "2016-02-03 EUR-EURIBOR-6M 0.027\n")
    baseline = run(ore)
    baseline_npv, baseline_flows = _reports(ore)
    _set_cashflow_option(ore, "includePastCashflows", "Y")

    # All-live is the ordinary positive control.
    live_result = run(ore)
    assert live_result.npvs == baseline.npvs
    assert _reports(ore)[0] == baseline_npv
    with (ore.parent.parent / "Output" / "flows.csv").open(newline="") as stream:
        live_rows = list(csv.DictReader(stream))
    assert live_rows and {row["#TradeId"] for row in live_rows} == {"Swap_20y"}
    live_y_flows = _reports(ore)[1]
    assert live_y_flows != baseline_flows

    # Native prunes the expired trade before both pricing and cashflow report
    # generation. Its schedule must not be reintroduced by includePastCashflows.
    matured = _add_swap(portfolio, live_trade, "Matured_2y", "20130301", "20150301")
    portfolio.write(portfolio_path)
    mixed_result = run(ore)
    assert mixed_result.npvs == baseline.npvs
    assert _reports(ore)[0] == baseline_npv
    with (ore.parent.parent / "Output" / "flows.csv").open(newline="") as stream:
        mixed_rows = list(csv.DictReader(stream))
    assert {row["#TradeId"] for row in mixed_rows} == {"Swap_20y"}
    assert all(row["#TradeId"] != matured.get("id") for row in mixed_rows)
    mixed_y_flows = _reports(ore)[1]
    assert mixed_y_flows == live_y_flows

    # The flag only changes cashflow history reporting; ordinary NPV bytes
    # remain the same as the live-only and includePastCashflows=N controls.
    _set_cashflow_option(ore, "includePastCashflows", "N")
    mixed_n_result = run(ore)
    assert mixed_n_result.npvs == mixed_result.npvs
    assert _reports(ore)[0] == baseline_npv
    assert _reports(ore)[1] == baseline_flows

    _set_cashflow_option(ore, "includePastCashflows", "Y")

    # All-matured leaves an empty post-prune selection; Y still publishes the
    # native header-only reports rather than failing on the pre-prune schedule.
    portfolio.getroot().remove(live_trade)
    portfolio.write(portfolio_path)
    empty_result = run(ore)
    assert empty_result.trades == empty_result.cashflows == empty_result.valuations == ()
    assert empty_result.npvs == {}
    for report_bytes in _reports(ore):
        assert list(csv.DictReader(report_bytes.decode().splitlines())) == []


def test_adjusted_final_payment_after_asof_stays_in_book(tmp_path):
    ore = _case(tmp_path)
    portfolio = ore.with_name("portfolio_swap.xml")
    port = ET.parse(portfolio)
    (exemplar,) = port.findall("./Trade")
    port.getroot().remove(exemplar)
    _add_swap(port, exemplar, "WeekendFollowing", "20150205", "20160206", "F")
    port.write(portfolio)
    ore.with_name("fixings_20160205.txt").write_text(
        "20150803 EUR-EURIBOR-6M 0.027\n20160203 EUR-EURIBOR-6M 0.028\n")
    result = run(ore)
    assert tuple(result.npvs) == ("WeekendFollowing",)
    assert len(result.cashflows) == 2
    assert {f.flow.pay_date.isoformat() for f in result.cashflows} == {"2016-02-08"}


def test_unsupported_principal_lag_is_not_silently_classified_as_expired(tmp_path):
    ore = _case(tmp_path)
    portfolio = ore.with_name("portfolio_swap.xml")
    port = ET.parse(portfolio)
    (exemplar,) = port.findall("./Trade")
    port.getroot().remove(exemplar)
    trade = _add_swap(port, exemplar, "LatePrincipal", "20150205", "20160205")
    leg = trade.find("./SwapData/LegData")
    ET.SubElement(leg, "NotionalPaymentLag").text = "5D"
    exchanges = ET.SubElement(leg.find("Notionals"), "Exchanges")
    ET.SubElement(exchanges, "NotionalFinalExchange").text = "true"
    port.write(portfolio)
    with pytest.raises(UnsupportedInputError, match="NotionalPaymentLag"):
        run(ore)
    assert not (tmp_path / "Output").exists()
