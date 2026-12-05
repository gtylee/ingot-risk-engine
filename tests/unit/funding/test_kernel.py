from dataclasses import replace
from datetime import date, timedelta
from math import exp

import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.funding import calculate_funding
from ingot.scenario_identity import ScenarioIdentity


D0 = date(2025, 1, 1)
DATES = (D0, D0 + timedelta(days=365), D0 + timedelta(days=730))
IDENTITY = ScenarioIdentity("synthetic-funding", "EUR", "EUR", "domestic",
                            D0, "ACT/365F", ("a", "b"))


def curve(rate, *, reference=D0, clock="ACT/365F", date_scale=365):
    return ContinuousCurveView(reference, clock, "exponential", 3.0, f"test:{rate}",
                               lambda d: (d - reference).days / date_scale,
                               lambda t: exp(-rate * t))


def inputs(**overrides):
    values = dict(identity=IDENTITY, marks_identity=IDENTITY, numeraire_identity=IDENTITY,
                  dates=DATES, path_ids=("a", "b"),
                  signed_marks=((0, 110, -120), (0, -60, 140)),
                  numeraires=((1, 1.1, 1.2), (1, 1.2, 1.4)),
                  ois_curve=curve(.05), borrow_curve=curve(.07), lend_curve=curve(.03),
                  counterparty_survival=(1, .8, .6), own_survival=(1, .9, .7))
    values.update(overrides)
    return values


def test_two_intervals_two_paths_hand_calculation():
    result = calculate_funding(**inputs())
    # At date 1: (+100,-50), at date 2: (-100,+100), after one
    # numeraire division. Positive and negative parts precede averaging.
    assert result.epe_deflated == pytest.approx((0, 50, 50), abs=1e-12)
    assert result.ene_deflated == pytest.approx((0, 25, 50), abs=1e-12)
    borrow_increment = exp(.07) - exp(.05)
    lend_increment = exp(.03) - exp(.05)
    assert result.fca_increments == pytest.approx((50 * borrow_increment,
                                                   .8 * .9 * 50 * borrow_increment), abs=1e-12)
    assert result.fba_increments == pytest.approx((25 * lend_increment,
                                                   .8 * .9 * 50 * lend_increment), abs=1e-12)
    assert result.fca == pytest.approx(86 * borrow_increment, abs=1e-12)
    assert result.fba == pytest.approx(61 * lend_increment, abs=1e-12)
    assert result.fva == pytest.approx(86 * borrow_increment + 61 * lend_increment, abs=1e-12)
    assert result.fca > 0 and result.fba < 0


def test_spreads_reproduce_separate_funding_curves():
    by_curve = calculate_funding(**inputs())
    by_spread = calculate_funding(**inputs(borrow_curve=None, lend_curve=None,
                                           borrow_spreads=(.02, .02), lend_spreads=(-.02, -.02)))
    assert by_spread.fca == pytest.approx(by_curve.fca, abs=1e-12)
    assert by_spread.fba == pytest.approx(by_curve.fba, abs=1e-12)


def test_equal_funding_and_discount_curves_and_zero_exposure():
    equal = calculate_funding(**inputs(borrow_curve=curve(.05), lend_curve=curve(.05)))
    assert (equal.fca, equal.fba, equal.fva) == pytest.approx((0, 0, 0), abs=1e-12)
    zero = calculate_funding(**inputs(signed_marks=((0, 0, 0), (0, 0, 0))))
    assert (zero.fca, zero.fba, zero.fva) == (0, 0, 0)


def test_survival_variants_and_zero_survival_limit():
    joint = calculate_funding(**inputs())
    counterparty = calculate_funding(**inputs(survival_mode="counterparty"))
    none = calculate_funding(**inputs(survival_mode="none"))
    delta = exp(.07) - exp(.05)
    assert joint.fca == pytest.approx(86 * delta, abs=1e-12)
    assert counterparty.fca == pytest.approx(90 * delta, abs=1e-12)
    assert none.fca == pytest.approx(100 * delta, abs=1e-12)
    extinct = calculate_funding(**inputs(counterparty_survival=(1, 0, 0)))
    assert extinct.fca == pytest.approx(50 * delta, abs=1e-12)
    assert extinct.fba == pytest.approx(25 * (exp(.03) - exp(.05)), abs=1e-12)


@pytest.mark.parametrize("change,match", [
    ({"path_ids": ("b", "a")}, "path_ids"),
    ({"dates": (DATES[0], DATES[2], DATES[1])}, "dates"),
    ({"dates": DATES[1:]}, "reference date"),
    ({"borrow_curve": curve(.07, clock="ACT/360")}, "clock"),
    ({"borrow_curve": curve(.07, reference=D0 + timedelta(days=1))}, "reference date"),
    ({"borrow_curve": curve(.07, date_scale=360)}, "date clock differs"),
    ({"marks_identity": replace(IDENTITY, run_id="other")}, "identities"),
    ({"numeraire_identity": replace(IDENTITY, measure="other")}, "identities"),
    ({"borrow_spreads": (.02, .02)}, "exactly one"),
    ({"own_survival": (1, .9, .95)}, "nonincreasing"),
    ({"numeraires": ((1, 0, 1), (1, 1, 1))}, "positive"),
])
def test_contract_mismatch_fails(change, match):
    with pytest.raises(ValueError, match=match):
        calculate_funding(**inputs(**change))
