"""Currency-agnostic quote compilation and fit contracts."""
from datetime import date
from hashlib import sha256
from math import exp

import QuantLib as ql
import pytest

from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.calibration.lgm.types import SwaptionConvention, SwaptionModelProfile, SwaptionQuote
from ingot.calibration.minimal_setup.lgm_fit import LgmCalibrationInput, fit_lgm_basket
from ingot.calibration.minimal_setup.quotes import (
    SwaptionMarketQuote,
    compile_swaption_market_basket,
)
from ingot.curve_views import ContinuousCurveView


ASOF = date(2016, 2, 5)


def _curve(rate: float, source: str) -> ContinuousCurveView:
    return ContinuousCurveView(
        ASOF, "ACT/365F", "FlatForward", 15.0, source,
        lambda day: (day-ASOF).days / 365.,
        lambda time: exp(-rate*time),
        ((0., 1.), (15., exp(-15*rate))),
    )


def _usd_basket():
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    q_asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    quotes = []
    for years in (1, 2, 3):
        expiry = calendar.advance(q_asof, ql.Period(years, ql.Years), ql.Following)
        start = calendar.advance(expiry, 2, ql.Days, ql.Following)
        end = calendar.advance(start, ql.Period(5, ql.Years), ql.ModifiedFollowing)
        as_date = lambda value: date(value.year(), value.month(), value.dayOfMonth())
        quote = SwaptionQuote(
            f"USD-{years}Y", as_date(expiry), as_date(start), as_date(end),
            None, 0.0, provenance=f"explicit-usd-test-{years}Y",
            volatility_reference_date=ASOF, volatility_day_counter="ACT/365F",
        )
        quotes.append(SwaptionMarketQuote(quote, "normal", .006 + .0002*years))
    convention = SwaptionConvention(
        SwaptionModelProfile("USD", "US", "USD-CMS-30Y", "USD-LIBOR-6M"),
        fixed_frequency="1Y", fixed_day_count="ACT/365F",
        model_day_count="ACT/365F", floating_frequency="6M",
        floating_day_count="ACT/360", coupon_projection="at_par",
    )
    discount, projection = _curve(.02, "resolved-usd-discount"), _curve(.021, "resolved-usd-projection")
    basket = compile_swaption_market_basket(
        tuple(quotes), ASOF, discount, convention, projection_curve=projection,
    )
    return basket, discount, projection


def test_usd_typed_quotes_compile_and_fit_without_currency_specific_core():
    basket, discount, projection = _usd_basket()
    assert len(basket.instruments) == 3
    assert all(target.instrument.convention.profile.currency == "USD"
               for target in basket.targets)
    assert all(abs(target.target_price-target.instrument.target_price) < 1e-12
               for target in basket.targets)
    config = LgmCalibrationConfiguration(
        currency="USD", model_day_counter="ACT/365F", kappa=.03,
        float_spread_mapping="conditional-at-par",
        configured_alpha_times=(1., 2.), initial_alpha_values=(.01, .01, .01),
        calibration_expiries=("1Y", "2Y", "3Y"),
        calibration_terms=("5Y", "5Y", "5Y"), calibration_strikes=(),
        source_simulation_sha256="a"*64, source_qualifier="resolved-usd-test",
    )
    inputs = LgmCalibrationInput(basket.instruments, config, discount, projection)
    fit = fit_lgm_basket(inputs, max_alpha=.2, quadrature_order=32, bracket_steps=40)
    assert fit.result.success and fit.result.status == "converged"
    assert max(map(abs, fit.result.price_residuals)) < 1e-8
    assert max(map(abs, fit.repricing_residuals)) < 1e-8
    assert fit.float_spread_mapping == "conditional-at-par"


def test_missing_or_mismatched_resolved_profile_fails_before_solver():
    basket, discount, projection = _usd_basket()
    with pytest.raises(TypeError, match="explicit resolved"):
        LgmCalibrationInput(basket.instruments, None, discount, projection)
    config = LgmCalibrationConfiguration(
        currency="GBP", model_day_counter="ACT/365F", kappa=.03,
        float_spread_mapping="conditional-at-par",
        configured_alpha_times=(1., 2.), initial_alpha_values=(.01, .01, .01),
        calibration_expiries=("1Y", "2Y", "3Y"),
        calibration_terms=("5Y", "5Y", "5Y"), calibration_strikes=(),
        source_simulation_sha256=sha256(b"test").hexdigest(),
        source_qualifier="resolved-mismatch-test",
    )
    with pytest.raises(ValueError, match="resolved currency"):
        LgmCalibrationInput(basket.instruments, config, discount, projection)
    with pytest.raises(TypeError, match="explicit SwaptionModelProfile"):
        SwaptionConvention(None)
