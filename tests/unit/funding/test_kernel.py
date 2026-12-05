from dataclasses import replace
from datetime import date, timedelta
from math import exp, expm1
from pathlib import Path

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.funding import calculate_funding
from ingot.market import build_model_clock_discount_views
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


def test_raw_shared_model_clock_uses_source_dated_discounts_and_roles():
    folder = Path(__file__).resolve().parents[2] / "fixtures/scenario_eur_swap/Input"
    request = read_request(folder / "ore.xml")
    market = build_source_bound_market(request, load_market_snapshot(request))
    dates = (market.asof, market.asof + timedelta(days=90), market.asof + timedelta(days=180))
    ois = build_model_clock_discount_views(market, ("EUR",), dates)["EUR"]
    assert isinstance(ois, ModelClockCurveView)
    assert ois.source_day_counter == "ACT/360" and ois.day_counter == "ACT/365F"

    def shifted(spread, role):
        # Keep every raw source knot at its original calendar date. Only its
        # discount changes by the stated synthetic spread over the model clock.
        source = replace(ois.source, provenance=f"{role}-source",
                         _discount_time=lambda t: ois.source.discount_time(t) * exp(-spread * t * 360 / 365),
                         interpolation_knots=tuple((t, df * exp(-spread * t * 360 / 365))
                                                   for t, df in ois.source.interpolation_knots))
        knots = tuple((d, df * exp(-spread * ois.time_from_date(d))) for d, df in ois.dated_knots)
        return ModelClockCurveView(source, knots)

    borrow, lend = shifted(.02, "borrow"), shifted(-.01, "lend")
    identity = replace(IDENTITY, run_id="raw-shared-clock", clock_reference_date=dates[0])
    result = calculate_funding(**inputs(identity=identity, marks_identity=identity,
                                        numeraire_identity=identity, dates=dates,
                                        ois_curve=ois, borrow_curve=borrow, lend_curve=lend))
    assert all(ois.discount_date(d) == pytest.approx(ois.source.discount_date(d), abs=1e-12)
               for d in dates)
    dt1 = ois.time_from_date(dates[1])
    dt2 = ois.time_from_date(dates[2]) - dt1
    ratio1 = ois.discount_date(dates[0]) / ois.discount_date(dates[1])
    ratio2 = ois.discount_date(dates[1]) / ois.discount_date(dates[2])
    expected_fca = 50 * ratio1 * expm1(.02 * dt1) + .8 * .9 * 50 * ratio2 * expm1(.02 * dt2)
    expected_fba = 25 * ratio1 * expm1(-.01 * dt1) + .8 * .9 * 50 * ratio2 * expm1(-.01 * dt2)
    assert result.fca == pytest.approx(expected_fca, abs=1e-12)
    assert result.fba == pytest.approx(expected_fba, abs=1e-12)
    assert tuple(role.role for role in result.curve_roles) == ("ois", "borrow", "lend")
    assert tuple(role.source_identity for role in result.curve_roles) == (
        ois.source_identity, borrow.source_identity, lend.source_identity)
    assert tuple(role.model_identity for role in result.curve_roles) == (
        ois.model_identity, borrow.model_identity, lend.model_identity)
    assert all(role.source_day_counter == "ACT/360" and role.model_day_counter == "ACT/365F"
               for role in result.curve_roles)
    zero = calculate_funding(**inputs(identity=identity, marks_identity=identity,
                                      numeraire_identity=identity, dates=dates,
                                      ois_curve=ois, borrow_spreads=(0, 0), lend_spreads=(0, 0),
                                      borrow_curve=None, lend_curve=None))
    assert (zero.fca, zero.fba, zero.fva) == (0, 0, 0)
    assert tuple(role.representation for role in zero.curve_roles) == (
        "dated_curve", "spread_over_ois", "spread_over_ois")
    with pytest.raises(ValueError, match="clock"):
        calculate_funding(**inputs(identity=identity, marks_identity=identity,
                                   numeraire_identity=identity, dates=dates,
                                   ois_curve=ois, borrow_curve=ois.source, lend_curve=lend))
