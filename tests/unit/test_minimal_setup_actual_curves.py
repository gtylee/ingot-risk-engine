"""Actual pinned MinimalSetup direct-zero EUR curve and 11-target acceptance."""
from datetime import date
from hashlib import sha256
from math import exp, log, sqrt
from pathlib import Path
from shutil import copy2

import QuantLib as ql
import pytest

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.minimal_setup import (build_minimal_setup_actual_eur_basket,
                                        build_minimal_setup_eur_closure,
                                        minimal_setup_model_views)


SOURCE = Path("/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input")
ASOF = date(2016, 2, 5)
THROUGH = date(2040, 2, 5)
FILES = ("ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
         "market_20160205_flat.txt")


@pytest.fixture(scope="module")
def actual():
    if not all((SOURCE / name).is_file() for name in (*FILES, "simulation.xml")):
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    return build_minimal_setup_actual_eur_basket(SOURCE, through_date=THROUGH)


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def test_exact_source_selector_hashes_and_simple_zero_pillars(actual):
    closure = actual.closure
    assert (closure.selected_configuration, closure.resolved_configuration) == ("libor", "default")
    assert dict(closure.source_hashes) == {name: sha256((SOURCE / name).read_bytes()).hexdigest()
                                           for name in FILES}
    assert max(abs(residual) for _, residual in closure.quote_residuals) < 1e-10
    anchor = _qdate(ASOF)
    spot = ql.TARGET().advance(anchor, 2, ql.Days, ql.Following)
    maturity = ql.TARGET().advance(spot, ql.Period(1, ql.Years), ql.Following)
    fraction = ql.Actual360().yearFraction(anchor, maturity)
    for curve, rate in ((closure.market.discount_curves["EUR"], .020),
                        (closure.market.forwarding_curves["EUR-EURIBOR-6M"], .021)):
        assert curve.referenceDate() == anchor
        assert curve.dayCounter().name() == "Actual/360"
        assert curve.nodes()[-1][0] == maturity
        assert curve.discount(maturity) == pytest.approx(1 / (1 + rate * fraction), abs=1e-14)
    assert closure.market.forwarding_curves["EUR-EONIA"] is closure.market.discount_curves["EUR"]


def test_dated_loglinear_interpolation_and_declared_extrapolation(actual):
    discount, projection = actual.discount, actual.projection
    assert discount.source_day_counter == projection.source_day_counter == "ACT/360"
    assert discount.day_counter == projection.day_counter == "ACT/365F"
    assert discount.source_identity != projection.source_identity
    assert discount.discount_date(ASOF) == projection.discount_date(ASOF) == 1.0
    for view, raw in ((discount, actual.closure.market.discount_curves["EUR"]),
                      (projection, actual.closure.market.forwarding_curves["EUR-EURIBOR-6M"])):
        maturity, pillar_df = view.dated_knots[-1]
        knot_time = (maturity - ASOF).days / 360
        slope = log(pillar_df) / knot_time
        for day in (date(2016, 8, 5), maturity, date(2018, 2, 9), date(2036, 2, 5), THROUGH):
            t = (day - ASOF).days / 360
            expected = exp(slope * t)
            assert view.discount_date(day) == pytest.approx(expected, abs=1e-12)
            assert view.discount_date(day) == pytest.approx(raw.discount(_qdate(day), True), abs=1e-12)
            assert view.discount_time(view.time_from_date(day)) == pytest.approx(expected, abs=1e-12)
        with pytest.raises(ValueError, match="horizon|outside"):
            view.discount_date(date(2040, 2, 6))


def test_actual_curves_price_all_eleven_independent_quantlib_targets(actual):
    basket = actual.basket
    assert len(basket.instruments) == len(basket.evaluated_points) == 11
    assert basket.observation.source_volatility == .1
    assert basket.observation.discount_curve_id == "Yield/EUR/EUR1D"
    assert basket.observation.projection_curve_id == "Yield/EUR/EUR6M"
    assert basket.instruments[0].source_curve_digest != basket.instruments[0].projection_curve_digest
    previous_date = ql.Settings.instance().evaluationDate
    previous_coupon = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = _qdate(ASOF)
        ql.IborCoupon.createAtParCoupons()
        discount = ql.YieldTermStructureHandle(actual.closure.market.discount_curves["EUR"])
        projection = ql.YieldTermStructureHandle(
            actual.closure.market.forwarding_curves["EUR-EURIBOR-6M"])
        index = ql.Euribor6M(projection)
        for instrument, point in zip(basket.instruments, basket.evaluated_points):
            expiry, term, _, volatility, target, _ = point
            helper = ql.SwaptionHelper(ql.Period(expiry), ql.Period(term),
                ql.QuoteHandle(ql.SimpleQuote(volatility)), index, ql.Period(1, ql.Years),
                ql.Actual365Fixed(), ql.Actual360(), discount,
                ql.BlackCalibrationHelper.PriceError, ql.nullDouble(), 1., ql.ShiftedLognormal)
            assert abs(helper.marketValue() - target) < 1e-12
            assert abs(instrument.target_price - target) < 1e-12
    finally:
        ql.Settings.instance().evaluationDate = previous_date
        if previous_coupon:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_unsupported_selector_quote_and_convention_fail_closed(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    for name in FILES:
        copy2(SOURCE / name, tmp_path / name)
    ore = tmp_path / "ore.xml"
    raw = ore.read_text()
    ore.write_text(raw.replace('name="pricing">libor', 'name="pricing">other'))
    with pytest.raises(UnsupportedInputError, match="pricing selector"):
        build_minimal_setup_eur_closure(tmp_path)
    ore.write_text(raw)
    quotes = tmp_path / "market_20160205_flat.txt"
    original = quotes.read_text()
    quotes.write_text(original.replace("ZERO/RATE/EUR/EUR1D/A360/1Y", "ZERO/RATE/EUR/OTHER/A360/1Y"))
    with pytest.raises(UnsupportedInputError, match="missing or duplicate"):
        build_minimal_setup_eur_closure(tmp_path)
    quotes.write_text(original)
    conventions = tmp_path / "conventions.xml"
    conventions.write_text(conventions.read_text().replace(
        "<Compounding>Simple</Compounding>", "<Compounding>Continuous</Compounding>", 1))
    with pytest.raises(UnsupportedInputError, match="zero convention"):
        build_minimal_setup_eur_closure(tmp_path)


def test_standalone_closure_rejects_alternate_forward_selector(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    for name in FILES:
        copy2(SOURCE / name, tmp_path / name)
    mapping = tmp_path / "todaysmarket.xml"
    original = mapping.read_text()
    changed = original.replace(
        "<YieldCurvesId>default</YieldCurvesId>",
        "<YieldCurvesId>default</YieldCurvesId><IndexForwardingCurvesId>alternate</IndexForwardingCurvesId>",
        1).replace(
        "<IndexForwardingCurves id=\"default\">",
        "<IndexForwardingCurves id=\"alternate\"><Index name=\"EUR-EURIBOR-6M\">"
        "Yield/EUR/EUR1D</Index></IndexForwardingCurves>"
        "<IndexForwardingCurves id=\"default\">", 1)
    assert changed != original and "<IndexForwardingCurvesId>alternate" in changed
    mapping.write_text(changed)
    with pytest.raises(UnsupportedInputError, match="unsupported market selector"):
        build_minimal_setup_eur_closure(tmp_path)
