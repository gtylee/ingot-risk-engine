from datetime import date
from hashlib import sha256
import importlib.util
import json
from math import exp
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.calibration import (
    SwaptionConvention, SwaptionModelProfile, SwaptionQuote, SwaptionQuoteSpec,
    compile_instrument, compile_lgm_basket, parse_ore_swaption_quotes,
    price_swaption_diagnostics,
)
from ingot.simulation import LGMParams


class FlatCurve:
    def __init__(self, asof: date, rate: float = .02):
        self.reference_date = asof
        self.day_counter = "ACT/365F"
        self.interpolation = "LogLinearDiscount"
        self.extrapolation_policy = "flat-forward"
        self.horizon = 40.0
        self.time_from_date = lambda day: (day - asof).days / 365.0
        self._rate = rate
        self.interpolation_knots = ((0.0, 1.0), (40.0, exp(-40.0 * rate)))
        self.provenance = "profile-test:" + sha256(repr((asof, rate)).encode()).hexdigest()

    def discount(self, time: float) -> float:
        return exp(-self._rate * time)

    def discount_date(self, day: date) -> float:
        return self.discount(self.time_from_date(day))

    def instantaneous_forward(self, time: float) -> float:
        return self._rate


def test_configured_usd_profile_parses_raw_quotes_and_compiles_named_index():
    asof = date(2026, 3, 11)
    curve = FlatCurve(asof)
    short = SwaptionConvention(
        profile=SwaptionModelProfile("USD", "US,UK", "USD-CMS-1Y", "USD-LIBOR-3M"),
        fixed_frequency="6M", fixed_day_count="30/360", model_day_count="ACT/365F",
        floating_frequency="3M", floating_day_count="ACT/360", floating_fixing_days=2,
        smile_policy="flat_normal",
    )
    long = SwaptionConvention(
        profile=SwaptionModelProfile("USD", "US,UK", "USD-CMS-30Y", "USD-LIBOR-3M"),
        fixed_frequency="6M", fixed_day_count="30/360", model_day_count="ACT/365F",
        floating_frequency="3M", floating_day_count="ACT/360", floating_fixing_days=2,
        smile_policy="flat_normal",
    )
    source = Path(__file__).parents[2] / "fixtures" / "calibration" / "usd_normal_swaption_quotes.txt"
    quotes = parse_ore_swaption_quotes(source, asof,
        [SwaptionQuoteSpec("1Y", "5Y"), SwaptionQuoteSpec("2Y", "5Y")],
        curve, [short, long], projection_curve=curve)
    instruments = compile_lgm_basket(quotes, asof, curve, curve, [short, long])
    assert [q.quote_id for q in quotes] == ["USD-1Yx5Y-ATM", "USD-2Yx5Y-ATM"]
    assert [q.normal_volatility for q in quotes] == [.009, .0095]
    assert [i.convention.profile.swap_index_name for i in instruments] == [
        "USD-CMS-1Y", "USD-CMS-30Y"]
    assert all(i.convention.profile.floating_index_name == "USD-LIBOR-3M" for i in instruments)
    assert all(i.forward > 0 and i.annuity > 0 for i in instruments)
    assert all(i.quote.expiry <= i.quote.swap_start < i.quote.swap_end for i in instruments)
    original_date = ql.Settings.instance().evaluationDate
    original_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        qasof = ql.Date(asof.day, asof.month, asof.year)
        ql.Settings.instance().evaluationDate = qasof
        ql.IborCoupon.createIndexedCoupons()
        discount = ql.YieldTermStructureHandle(
            ql.FlatForward(qasof, .02, ql.Actual365Fixed(), ql.Continuous))
        index = ql.USDLibor(ql.Period("3M"), discount)
        for instrument in instruments:
            helper = ql.SwaptionHelper(ql.Period("1Y" if instrument.quote.quote_id.endswith("1Yx5Y-ATM") else "2Y"),
                ql.Period("5Y"), ql.QuoteHandle(ql.SimpleQuote(instrument.quote.normal_volatility)),
                index, ql.Period("6M"), ql.Thirty360(ql.Thirty360.USA), index.dayCounter(),
                discount, ql.BlackCalibrationHelper.PriceError, ql.nullDouble(), 1.0, ql.Normal)
            swap = helper.swaption().underlying()
            pydate = lambda value: date(value.year(), value.month(), value.dayOfMonth())
            assert tuple(pydate(c.date()) for c in swap.fixedLeg()) == instrument.schedule.payment_dates
            assert tuple(pydate(c.date()) for c in swap.floatingLeg()) == tuple(
                coupon.payment_date for coupon in instrument.floating_schedule)
            assert abs(abs(swap.fixedLegBPS()) / 1e-4 - instrument.annuity) < 1e-12
            assert abs(helper.swaptionStrike() - instrument.forward) < 1e-12
            assert abs(helper.marketValue() - instrument.target_price) < 1e-12
    finally:
        ql.Settings.instance().evaluationDate = original_date
        if original_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_profile_currency_checks_and_supported_jpy_index_compile():
    with pytest.raises(ValueError, match="swap index currency"):
        SwaptionModelProfile("USD", "US", "GBP-CMS-30Y", "USD-LIBOR-3M")
    with pytest.raises(ValueError, match="floating index currency"):
        SwaptionModelProfile("USD", "US", "USD-CMS-30Y", "GBP-LIBOR-3M")
    asof = date(2026, 3, 11)
    curve = FlatCurve(asof)
    profile = SwaptionModelProfile("JPY", "UK", "JPY-CMS-30Y", "JPY-LIBOR-3M")
    convention = SwaptionConvention(profile=profile, floating_frequency="3M",
        floating_day_count="ACT/360", smile_policy="flat_normal")
    quote = SwaptionQuote("JPY-1Yx5Y", date(2027, 3, 11), date(2027, 3, 15),
                          date(2032, 3, 15), None, .01)
    instrument = compile_instrument(quote, asof, curve, convention)
    assert instrument.convention.profile.floating_index_name == "JPY-LIBOR-3M"
    assert instrument.forward > 0 and instrument.annuity > 0
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'profile'"):
        SwaptionConvention()  # type: ignore[call-arg]


def test_pinned_eur_pythonore_basket_price_is_unchanged_at_fixed_alpha():
    fixture_path = Path(__file__).parents[2] / "fixtures" / "calibration" / "eur_1y5y_gsr_receiver.json"
    fixture = json.loads(fixture_path.read_text())
    market = fixture["market"]
    asof = date.fromisoformat(market["asof"])
    curve = FlatCurve(asof, market["flat_continuous_rate"])
    raw = dict(fixture["convention"])
    profile = SwaptionModelProfile(**raw.pop("profile"))
    convention = SwaptionConvention(profile=profile, **raw)
    quote = SwaptionQuote("EUR-1Yx5Y-ATM", date.fromisoformat(market["expiry"]),
        date.fromisoformat(market["swap_start"]), date.fromisoformat(market["swap_end"]),
        market["strike"], market["normal_volatility"], payer=False)
    instrument = compile_instrument(quote, asof, curve, convention)
    assert instrument.schedule.payment_dates == tuple(
        date.fromisoformat(value) for value in fixture["basket"]["fixed_payment_dates"])
    # The recorded market comparator used accrual-end projection; keep it
    # explicit without changing the original fixture or indexed model-price check.
    from dataclasses import replace
    historical = compile_instrument(
        quote, asof, curve, replace(convention, coupon_projection="at_par"))
    assert historical.forward == pytest.approx(fixture["basket"]["forward"], abs=1e-13)
    assert instrument.forward != historical.forward
    assert instrument.annuity == pytest.approx(fixture["basket"]["annuity"], abs=1e-13)
    assert historical.target_price == pytest.approx(market["market_price"], abs=1e-12)
    params = LGMParams.constant(alpha=fixture["model"]["reported_constant_alpha"],
        kappa=fixture["model"]["kappa"], model_reference_date=asof,
        model_day_counter="ACT/365F", provenance="fixed-alpha-profile-regression")
    diagnostics = price_swaption_diagnostics(instrument, asof, curve, params, quadrature_order=320)
    assert diagnostics.price == pytest.approx(.014727661240188468, abs=1e-12)
    assert diagnostics.quadrature_error <= 1e-9
    assert diagnostics.discounted_tail_bound <= 1e-12
    assert params.alpha_values == (fixture["model"]["reported_constant_alpha"],)


def test_flat_compatibility_facades_are_absent():
    for name in (
        "ingot.calibration.types", "ingot.calibration.swaption",
        "ingot.calibration.minimal_setup_fit", "ingot.calibration.minimal_setup_fx_fit",
        "ingot.calibration.minimal_setup_gbp", "ingot.calibration.minimal_setup_joint",
        "ingot.calibration.minimal_setup_ore_prorata",
    ):
        assert importlib.util.find_spec(name) is None
