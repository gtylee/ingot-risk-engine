from copy import deepcopy
from datetime import date
from math import prod
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_example51 import parse_example51_portfolio, parse_global_fixings
from ingot.cashflows.example51 import evaluate_example51_leg


ENGINE = Path("/Users/gordonlee/Documents/Engine")
PORTFOLIO = ENGINE / "Examples/Legacy/Example_51/Input/portfolio_swap.xml"
GLOBAL = ENGINE / "Examples/Input/fixings_20160205.txt"
ASOF = date(2016, 2, 5)


def fixture():
    return parse_example51_portfolio(PORTFOLIO.read_text()), parse_global_fixings(GLOBAL.read_text())


def evaluate(leg, global_fixings, number):
    return evaluate_example51_leg(
        leg, asof=ASOF, global_fixings=global_fixings,
        forward_flat_rate=.01, discount_flat_rate=.01,
        today_fixing="projected", coupon_numbers=[number])[0]


def test_actual_example51_dates_and_leg_specific_ibor_amount():
    legs, global_fixings = fixture()
    assert [(leg.trade_id, leg.leg_number, leg.terms.index_name) for leg in legs] == [
        ("Swap_Euribor", 1, None), ("Swap_Euribor", 2, "EUR-EURIBOR-6M"),
        ("Swap_OIS", 1, None), ("Swap_OIS", 2, "EUR-EONIA"),
    ]
    value = evaluate(legs[1], global_fixings, 2)
    assert (value.accrual_start, value.accrual_end, value.payment_date) == (
        date(2015, 9, 1), date(2016, 3, 1), date(2016, 3, 1))
    assert value.fixing_source == "override"
    assert global_fixings[("EUR-EURIBOR-6M", date(2015, 8, 28))] == .00161
    assert value.signed_amount == pytest.approx(-10_000_000 * 182 / 360 * .05, abs=1e-9)
    assert value.signed_accrued_amount < 0


def test_two_identical_legs_conflicting_overrides_do_not_touch_global_history():
    root = ET.fromstring(PORTFOLIO.read_text())
    first = root.findall("./Trade")[0]
    second = deepcopy(first)
    second.set("id", "Swap_Euribor_copy")
    second.find("./SwapData/LegData/FloatingLegData/HistoricalFixings/Fixing").text = "0.02"
    root.append(second)
    legs = parse_example51_portfolio(ET.tostring(root, encoding="unicode"))
    global_fixings = parse_global_fixings(GLOBAL.read_text())
    left = evaluate(legs[1], global_fixings, 2)
    right = evaluate(legs[-1], global_fixings, 2)
    assert (left.accrual_start, left.accrual_end, left.payment_date) == (
        right.accrual_start, right.accrual_end, right.payment_date)
    assert left.signed_amount - right.signed_amount == pytest.approx(
        -10_000_000 * 182 / 360 * .03, abs=1e-9)
    assert global_fixings[("EUR-EURIBOR-6M", date(2015, 8, 28))] == .00161
    # The preceding coupon has no override and still sees the global fixing.
    previous = evaluate(legs[1], global_fixings, 1)
    assert previous.fixing_source == "global"


def test_eonia_partial_accrual_and_settled_payment():
    legs, global_fixings = fixture()
    value = evaluate(legs[3], global_fixings, 12)
    assert (value.accrual_start, value.accrual_end, value.payment_date) == (
        date(2016, 2, 1), date(2016, 3, 1), date(2016, 3, 1))
    assert value.fixing_source == "override"
    first_four = (.01, .005, .001, -.004037)
    independently_accrued = -10_000_000 * (prod(1 + rate / 360 for rate in first_four) - 1)
    assert value.signed_accrued_amount == pytest.approx(independently_accrued, abs=1e-9)
    paid = evaluate(legs[3], global_fixings, 11)
    assert paid.payment_date == date(2016, 2, 1)
    assert paid.settled and paid.signed_npv == 0


def test_missing_global_history_and_duplicate_override_fail():
    legs, global_fixings = fixture()
    missing = dict(global_fixings)
    missing.pop(("EUR-EURIBOR-6M", date(2015, 2, 26)))
    with pytest.raises(ValueError, match="missing required historical fixing"):
        evaluate(legs[1], missing, 1)
    xml = PORTFOLIO.read_text().replace(
        '<Fixing fixingDate="2015-08-28">0.05</Fixing>',
        '<Fixing fixingDate="2015-08-28">0.05</Fixing><Fixing fixingDate="2015-08-28">0.02</Fixing>')
    with pytest.raises(ValueError, match="duplicate"):
        parse_example51_portfolio(xml)
