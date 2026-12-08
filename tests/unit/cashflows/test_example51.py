
from tests.fixtures.test_source_roots import NATIVE_ROOT
from copy import deepcopy
from dataclasses import replace
from datetime import date
from math import exp, prod
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import (dated_inputs_from_market_closure,
    parse_ore_swap_portfolio, parse_global_fixings)
from ingot.cashflows.ore_swap import SwapLegInput, evaluate_ore_swap_leg
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.daycounts import day_counter


ENGINE = NATIVE_ROOT
PORTFOLIO = ENGINE / "Examples/Legacy/Example_51/Input/portfolio_swap.xml"
GLOBAL = ENGINE / "Examples/Input/fixings_20160205.txt"
ASOF = date(2016, 2, 5)


def curves(asof=ASOF):
    end = date(2036, 2, 5)
    years = (end - asof).days / 365
    discount = DatedDiscountCurveInput(asof, "EUR1D", "fixture:eur1d",
                                       "A365F", ((asof, 1.0), (end, exp(-.01 * years))))
    forward = DatedDiscountCurveInput(asof, "EUR6M", "fixture:eur6m",
                                      "A365F", ((asof, 1.0), (end, exp(-.012 * years))))
    return discount, forward


def fixture():
    return parse_ore_swap_portfolio(PORTFOLIO.read_text()), parse_global_fixings(GLOBAL.read_text())


def evaluate(leg, global_fixings, number):
    discount, forward = curves()
    return evaluate_ore_swap_leg(
        leg, asof=ASOF, global_fixings=global_fixings,
        discount_curve=discount, projection_curves={"EUR-EURIBOR-6M": forward},
        today_fixing="projected", coupon_numbers=[number],
        use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)[0]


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
    assert value.fixing_date == date(2015, 8, 28)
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
    legs = parse_ore_swap_portfolio(ET.tostring(root, encoding="unicode"))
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
    independently_compounded = -10_000_000 * (prod(1 + rate / 360 for rate in first_four) - 1)
    assert value.native_overnight_accrued_amount == pytest.approx(independently_compounded, abs=1e-9)
    assert value.signed_accrued_amount == pytest.approx(
        -10_000_000 * value.coupon_rate * 4 / 360, abs=1e-9)
    assert value.signed_accrued_amount != pytest.approx(value.native_overnight_accrued_amount)
    assert value.fixing_date == date(2016, 2, 29)
    assert value.fixing_value == pytest.approx(value.coupon_rate, abs=1e-15)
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
        parse_ore_swap_portfolio(xml)


def test_all_320_example51_coupons_and_payment_boundary():
    legs, global_fixings = fixture()
    discount, forward = curves()
    values = [value for leg in legs for value in evaluate_ore_swap_leg(
        leg, asof=ASOF, global_fixings=global_fixings, discount_curve=discount,
        projection_curves={"EUR-EURIBOR-6M": forward}, today_fixing="projected",
        use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)]
    assert len(values) == 320
    assert sum(value.settled for value in values) == 12
    assert sum(not value.settled for value in values) == 308
    assert sum(not value.settled for value in values if value.trade_id == "Swap_OIS" and
               value.leg_number == 2) == 229
    assert all(value.signed_npv == 0 for value in values if value.settled)
    assert all(value.payment_date >= ASOF for value in values if not value.settled)
    assert {value.discount_source_identity for value in values} == {"fixture:eur1d"}
    assert {value.forward_source_identity for value in values} == {"fixture:eur1d", "fixture:eur6m"}


@pytest.mark.parametrize("fragment,error", [
    ("<IsInArrears>false</IsInArrears>", "in-arrears"),
])
def test_unsupported_ibor_economics_rejected(fragment, error):
    xml = PORTFOLIO.read_text()
    if "IsInArrears" in fragment:
        xml = xml.replace(fragment, "<IsInArrears>true</IsInArrears>")
    else:
        xml = xml.replace(fragment, "<FixingDays>0</FixingDays>")
    with pytest.raises(ValueError, match=error):
        parse_ore_swap_portfolio(xml)


def test_explicit_fixing_days_override_changes_coupon_fixing_date_and_amount():
    xml = PORTFOLIO.read_text().replace(
        "<FixingDays>2</FixingDays>", "<FixingDays>0</FixingDays>", 1)
    legs = parse_ore_swap_portfolio(xml)
    floating = legs[1]
    assert floating.terms.fixing_days == 0

    global_fixings = parse_global_fixings(GLOBAL.read_text())
    value = evaluate(floating, global_fixings, 2)
    index = ql.Euribor6M()
    expected_fixing = index.fixingCalendar().advance(
        ql.Date(1, 9, 2015), 0, ql.Days, ql.Following)
    assert value.fixing_date == date(expected_fixing.year(), expected_fixing.month(),
                                     expected_fixing.dayOfMonth()) == date(2015, 9, 1)
    assert value.fixing_source == "global"
    assert value.fixing_value == pytest.approx(global_fixings[("EUR-EURIBOR-6M", date(2015, 9, 1))])
    assert value.signed_amount == pytest.approx(-10_000_000 * 182 / 360 * 0.00161, abs=1e-9)


def test_negative_fixing_days_override_fails_closed():
    xml = PORTFOLIO.read_text().replace(
        "<FixingDays>2</FixingDays>", "<FixingDays>-1</FixingDays>", 1)
    with pytest.raises(ValueError, match="non-negative integer"):
        parse_ore_swap_portfolio(xml)


def test_fixed_coupon_ql_amount_accrual_and_payment_inclusion():
    legs, global_fixings = fixture()
    fixed = legs[0]
    value = evaluate(fixed, global_fixings, 1)
    qd = lambda day: ql.Date(day.day, day.month, day.year)
    ql_coupon = ql.FixedRateCoupon(qd(value.payment_date), 10_000_000, .009851,
                                   ql.Thirty360(ql.Thirty360.USA),
                                   qd(value.accrual_start), qd(value.accrual_end))
    assert value.signed_amount == pytest.approx(ql_coupon.amount(), abs=1e-9)
    assert value.signed_accrued_amount == pytest.approx(ql_coupon.accruedAmount(qd(ASOF)), abs=1e-9)
    payment_asof = date(2016, 3, 1)
    discount, forward = curves(payment_asof)
    kwargs = dict(asof=payment_asof, global_fixings=global_fixings,
                  discount_curve=discount, projection_curves={"EUR-EURIBOR-6M": forward},
                  today_fixing="projected", coupon_numbers=[1],
                  use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)
    excluded = evaluate_ore_swap_leg(fixed, **kwargs)[0]
    included = evaluate_ore_swap_leg(fixed, **kwargs, include_settled_payment=True)[0]
    assert excluded.settled and excluded.signed_npv == 0
    assert not included.settled
    assert included.signed_npv == pytest.approx(included.signed_amount, abs=1e-10)


def test_dated_nonflat_discount_matches_independent_ql_curve():
    legs, global_fixings = fixture()
    middle, end = date(2017, 2, 5), date(2036, 2, 5)
    discount = DatedDiscountCurveInput(ASOF, "EUR1D", "test:nonflat",
                                       "A365F", ((ASOF, 1.0), (middle, .98), (end, .65)))
    forward = curves()[1]
    value = evaluate_ore_swap_leg(legs[0], asof=ASOF, global_fixings=global_fixings,
                                   discount_curve=discount,
                                   projection_curves={"EUR-EURIBOR-6M": forward},
                                   today_fixing="projected", coupon_numbers=[1],
                                   use_at_par_coupons_curves=True,
                                   use_at_par_coupons_trades=True)[0]
    qd = lambda day: ql.Date(day.day, day.month, day.year)
    ql_curve = ql.DiscountCurve([qd(day) for day, _ in discount.knots],
                                [df for _, df in discount.knots], ql.Actual365Fixed(),
                                ql.NullCalendar(), ql.LogLinear())
    assert value.signed_npv == pytest.approx(value.signed_amount * ql_curve.discount(qd(value.payment_date)), abs=1e-10)


def test_floating_day_count_carries_and_stub_dates_fail_closed():
    xml = PORTFOLIO.read_text()
    altered = xml.replace("<DayCounter>A360</DayCounter>", "<DayCounter>A365</DayCounter>", 1)
    legs = parse_ore_swap_portfolio(altered)
    global_fixings = parse_global_fixings(GLOBAL.read_text())
    value = evaluate(legs[1], global_fixings, 2)
    assert value.signed_amount == pytest.approx(-10_000_000 * 182 / 365 * .05, abs=1e-9)
    stub = xml.replace("<FirstDate/>", "<FirstDate>2015-06-01</FirstDate>", 1)
    with pytest.raises(ValueError, match="stub dates"):
        parse_ore_swap_portfolio(stub)
    last_stub = xml.replace("<LastDate/>", "<LastDate>2034-06-01</LastDate>", 1)
    with pytest.raises(ValueError, match="stub dates"):
        parse_ore_swap_portfolio(last_stub)


def test_parallel_snapshot_shape_preserves_knots_and_source_binding():
    discount, forward = curves()
    closure = SimpleNamespace(asof=ASOF, graph_digest="graph-digest",
                              source_hashes=(("curveconfig.xml", "a" * 64),),
                              discount=SimpleNamespace(curve_id="EUR1D", day_counter="A365F",
                                                       knots=discount.knots),
                              euribor_6m=SimpleNamespace(curve_id="EUR6M", day_counter="A365F",
                                                          knots=forward.knots))
    actual_discount, actual_forwards = dated_inputs_from_market_closure(closure)
    actual_forward = actual_forwards["EUR-EURIBOR-6M"]
    assert actual_discount.knots == discount.knots
    assert actual_forward.knots == forward.knots
    assert actual_discount.extrapolation and not actual_forward.extrapolation
    assert "EUR1D" in actual_discount.source_identity
    assert actual_discount.source_identity != actual_forward.source_identity


@pytest.mark.parametrize("alias", ["A360", "ACT/360", "Actual/360", "A365", "30/360",
                                      "30U/360", "30E/360", "ACT/ACT.ISDA"])
def test_fixed_coupon_all_accepted_day_count_aliases(alias):
    legs, global_fixings = fixture()
    leg = replace(legs[0], terms=replace(legs[0].terms, coupon_day_count=alias))
    value = evaluate(leg, global_fixings, 1)
    qd = lambda day: ql.Date(day.day, day.month, day.year)
    direct = ql.FixedRateCoupon(qd(value.payment_date), value.notional, .009851,
                                day_counter(alias), qd(value.accrual_start), qd(value.accrual_end))
    assert value.signed_amount == pytest.approx(direct.amount(), abs=1e-9)
    assert value.signed_accrued_amount == pytest.approx(direct.accruedAmount(qd(ASOF)), abs=1e-9)
    assert value.accrual_fraction == pytest.approx(direct.accrualPeriod(), abs=1e-14)
    assert value.coupon_rate == .009851
    assert value.currency == "EUR" and value.flow_type == "Interest"
    assert value.fixing_date is value.fixing_value is None
    assert value.discount_factor is not None
    assert value.signed_npv == pytest.approx(value.signed_amount * value.discount_factor, abs=1e-9)


def test_unknown_fixed_day_count_fails_without_fallback():
    legs, _ = fixture()
    with pytest.raises(ValueError, match="unsupported day count"):
        replace(legs[0].terms, coupon_day_count="UNKNOWN")


def test_floating_report_fields_are_computed_or_nullable():
    legs, global_fixings = fixture()
    ibor = evaluate(legs[1], global_fixings, 2)
    assert ibor.fixing_date == date(2015, 8, 28)
    assert ibor.fixing_value == .05
    assert ibor.coupon_rate == .05
    assert ibor.accrual_fraction == pytest.approx(182 / 360)
    assert ibor.notional == 10_000_000
    assert ibor.currency == "EUR" and ibor.flow_type == "Interest"
    assert ibor.discount_factor is not None
    assert ibor.signed_npv == pytest.approx(ibor.signed_amount * ibor.discount_factor, abs=1e-9)
    ois = evaluate(legs[3], global_fixings, 12)
    assert ois.fixing_date == date(2016, 2, 29)
    assert ois.fixing_value == pytest.approx(ois.coupon_rate, abs=1e-15)
    assert ois.flow_type == "InterestProjected"
    assert len(ois.overnight_fixing_dates) == len(ois.overnight_fixing_values) > 10
    assert ois.coupon_rate == pytest.approx(ois.signed_amount / (-ois.notional * ois.accrual_fraction), abs=1e-12)
    paid = evaluate(legs[3], global_fixings, 11)
    assert paid.settled and paid.discount_factor is None


def test_projected_fixing_today_is_interest_not_projected_type():
    legs, global_fixings = fixture()
    asof = date(2016, 2, 29)
    known = evaluate(legs[3], global_fixings, 12)
    history = dict(global_fixings)
    for day in known.overnight_fixing_dates:
        if date(2016, 2, 4) < day < asof:
            history[("EUR-EONIA", day)] = .001
    discount, forward = curves(asof)
    value = evaluate_ore_swap_leg(legs[3], asof=asof, global_fixings=history,
                                   discount_curve=discount,
                                   projection_curves={"EUR-EURIBOR-6M": forward},
                                   today_fixing="projected", coupon_numbers=[12],
                                   use_at_par_coupons_curves=True,
                                   use_at_par_coupons_trades=True)[0]
    assert value.fixing_date == asof
    assert value.flow_type == "Interest"


@pytest.mark.parametrize("currency,index_name,calendar", [
    ("GBP", "GBP-LIBOR-3M", "UK"),
    ("USD", "USD-LIBOR-3M", "US"),
])
def test_resolved_swap_cashflow_core_uses_explicit_non_eur_currency(currency, index_name, calendar):
    asof = date(2024, 12, 20)
    start, end, horizon = date(2025, 1, 6), date(2025, 4, 6), date(2027, 1, 6)
    discount = DatedDiscountCurveInput(
        asof, f"{currency}-DISCOUNT", f"synthetic:{currency}:discount", "A365F",
        ((asof, 1.0), (horizon, exp(-.02 * (horizon - asof).days / 365.0))))
    projection = DatedDiscountCurveInput(
        asof, f"{currency}-3M", f"synthetic:{currency}:projection", "A365F",
        ((asof, 1.0), (horizon, exp(-.027 * (horizon - asof).days / 365.0))))
    terms = ScheduleTerms(
        start, end, "3M", calendar, "MF", "MF", "Forward", False, 0,
        calendar, "MF", "A365F", 1_000_000.0, False,
        index_name=index_name)
    leg = SwapLegInput("synthetic", 1, currency, terms)
    with pytest.raises(ValueError, match="configured .* projection curve"):
        evaluate_ore_swap_leg(leg, asof=asof, global_fixings={},
            discount_curve=discount, projection_curves={}, today_fixing="projected",
            use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)
    value = evaluate_ore_swap_leg(
        leg, asof=asof, global_fixings={}, discount_curve=discount,
        projection_curves={index_name: projection}, today_fixing="projected",
        use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)[0]
    assert value.currency == currency
    assert value.forward_source_identity == projection.source_identity
    assert value.fixing_source == "projected"
    assert value.signed_npv > 0


def test_resolved_swap_leg_rejects_index_currency_mismatch():
    terms = ScheduleTerms(
        date(2025, 1, 6), date(2025, 4, 6), "3M", "UK", "MF", "MF",
        "Forward", False, 0, "UK", "MF", "A365F", 1_000_000.0, False,
        index_name="GBP-LIBOR-3M")
    with pytest.raises(ValueError, match="currency does not match"):
        SwapLegInput("synthetic", 1, "USD", terms)


def test_explicit_invalid_overnight_projection_does_not_fall_back_to_discount():
    legs, history = fixture()
    discount, _ = curves()
    wrong_reference, _ = curves(date(2016, 2, 4))
    kwargs = dict(asof=ASOF, global_fixings=history, discount_curve=discount,
                  today_fixing="projected", coupon_numbers=[12],
                  use_at_par_coupons_curves=True, use_at_par_coupons_trades=True)
    with pytest.raises(ValueError, match="configured .* projection curve at valuation date"):
        evaluate_ore_swap_leg(legs[3], projection_curves={"EUR-EONIA": wrong_reference}, **kwargs)
    # Original bounded ORE Example51 adapter intentionally invokes the
    # single-curve overnight convention only when no explicit role is supplied.
    original = evaluate_ore_swap_leg(legs[3], projection_curves={}, **kwargs)[0]
    explicit = evaluate_ore_swap_leg(legs[3], projection_curves={"EUR-EONIA": discount}, **kwargs)[0]
    assert original == explicit
