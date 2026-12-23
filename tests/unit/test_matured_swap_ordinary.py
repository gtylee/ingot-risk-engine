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
    with pytest.raises(UnsupportedInputError, match="includeTodaysCashFlows=Y"):
        run(ore)
    assert _reports(ore) == outputs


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
