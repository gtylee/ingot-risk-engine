"""Source-independent equity option valuation against QuantLib instruments."""
from dataclasses import replace
from datetime import date, datetime, timedelta
from math import exp, sqrt

import pytest
import QuantLib as ql

from ingot.domain.equity_option import EquityOptionContract
from ingot.errors import UnsupportedInputError
from ingot.market.equity_option import (
    EquityBlackVolatilityPoint, EquityOptionMarket, EquitySpotQuote,
)
from ingot.market.native_inputs import DatedCurve
from ingot.products.equity_option import price_equity_option


def _case(currency="USD", *, asof=date(2024, 2, 27), spot=105.0, vol=0.24):
    expiry = asof + timedelta(days=410)  # Off both market curve node grids.
    equity = "RIC:TestEquity"
    discount = DatedCurve(
        f"{currency}-pay", currency,
        tuple((asof + timedelta(days=n), df)
              for n, df in ((0, 1.0), (90, 0.987), (365, 0.948), (730, 0.892))),
        day_count="ACT/360",
    )
    dividends = DatedCurve(
        f"{currency}-dividend", currency,
        tuple((asof + timedelta(days=n), df)
              for n, df in ((0, 1.0), (120, 0.993), (400, 0.979), (800, 0.946))),
        day_count="ACT/365F",
    )
    market = EquityOptionMarket(
        "named-market",
        EquitySpotQuote("spot-test", equity, currency, asof, spot),
        discount, dividends,
        EquityBlackVolatilityPoint(
            "vol-test", equity, currency, asof, expiry, 100.0, vol, "ACT/ACT"),
        "synthetic raw quote set",
    )
    contract = EquityOptionContract(
        "T1", "C1", "N1", equity, currency, expiry, "Call", 100.0, 17.5)
    return contract, market


def _ql_reference(contract, market):
    """Independent QuantLib instrument/engine path, not the Black formula."""
    qdate = ql.Date.from_date
    settings = ql.Settings.instance()
    original_date = settings.evaluationDate
    settings.evaluationDate = qdate(market.asof)
    try:
        def handle(curve):
            clock = ql.Actual360() if curve.day_count == "A360" else ql.Actual365Fixed()
            result = ql.DiscountCurve([qdate(d) for d, _ in curve.knots],
                                      [df for _, df in curve.knots], clock)
            if curve.extrapolate:
                result.enableExtrapolation()
            return ql.YieldTermStructureHandle(result)

        vol_surface = ql.BlackConstantVol(
            qdate(market.asof), ql.NullCalendar(), market.volatility.volatility,
            ql.ActualActual(ql.ActualActual.ISDA))
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(market.spot.value)),
            handle(market.dividend_curve), handle(market.forecast_curve or market.discount_curve),
            ql.BlackVolTermStructureHandle(vol_surface))
        payoff = ql.PlainVanillaPayoff(
            ql.Option.Call if contract.option_type == "Call" else ql.Option.Put,
            contract.strike)
        instrument = ql.VanillaOption(payoff, ql.EuropeanExercise(qdate(contract.expiry)))
        instrument.setPricingEngine(ql.AnalyticEuropeanEngine(process, handle(market.discount_curve)))
        return contract.position * contract.quantity * float(instrument.NPV())
    finally:
        settings.evaluationDate = original_date


@pytest.mark.parametrize("currency", ["USD", "GBP", "JPY"])
@pytest.mark.parametrize("kind", ["Call", "Put"])
def test_equity_option_matches_independent_quantlib_engine(currency, kind):
    contract, market = _case(currency)
    contract = replace(contract, option_type=kind)
    result = price_equity_option(contract, market)
    assert result.currency == currency
    assert result.npv == pytest.approx(_ql_reference(contract, market), rel=1e-13, abs=1e-10)
    state = result.market
    assert state.volatility_time == ql.ActualActual(ql.ActualActual.ISDA).yearFraction(
        ql.Date.from_date(market.asof), ql.Date.from_date(contract.expiry))
    assert state.stddev == pytest.approx(market.volatility.volatility * sqrt(state.volatility_time))
    assert state.discount_curve_id == market.discount_curve.curve_id
    assert state.dividend_curve_id == market.dividend_curve.curve_id
    assert state.discount_source_identity == market.discount_curve.resolve(market.asof).source_identity
    assert state.dividend_source_identity == market.dividend_curve.resolve(market.asof).source_identity
    assert state.discount_source_identity != state.dividend_source_identity
    assert state.forward == pytest.approx(market.spot.value * state.dividend_discount_factor
                                          / state.discount_factor)
    assert len(state.source_identity) == 64


def test_put_call_parity_position_and_quantity():
    contract, market = _case("GBP")
    call = price_equity_option(contract, market)
    put = price_equity_option(replace(contract, option_type="Put"), market)
    prepaid_forward = market.spot.value * call.market.dividend_discount_factor
    discounted_strike = contract.strike * call.market.discount_factor
    assert call.npv - put.npv == pytest.approx(
        contract.quantity * (prepaid_forward - discounted_strike), abs=1e-10)
    short = price_equity_option(replace(contract, position=-1, quantity=70.0), market)
    assert short.npv == pytest.approx(-4 * call.npv)
    assert short.unit_price == call.unit_price
    assert short.market.source_identity == call.market.source_identity == put.market.source_identity


@pytest.mark.parametrize("spot", [70.0, 140.0])
@pytest.mark.parametrize("kind", ["Call", "Put"])
def test_zero_volatility_discounted_intrinsic(spot, kind):
    contract, market = _case(spot=spot, vol=0.0)
    contract = replace(contract, option_type=kind)
    price = price_equity_option(contract, market)
    sign = 1.0 if kind == "Call" else -1.0
    expected = max(sign * (spot * price.market.dividend_discount_factor
                           - contract.strike * price.market.discount_factor), 0.0)
    assert price.unit_price == pytest.approx(expected, abs=1e-12)
    assert price.market.stddev == 0.0
    assert price.npv == pytest.approx(_ql_reference(contract, market), abs=1e-9)


def _higher_yield(curve):
    denominator = 360 if curve.day_count == "A360" else 365
    asof = curve.knots[0][0]
    return replace(curve, knots=tuple(
        (d, df * exp(-0.01 * (d - asof).days / denominator))
        for d, df in curve.knots))


@pytest.mark.parametrize("kind,sign", [("Call", 1.0), ("Put", -1.0)])
def test_independent_spot_discount_dividend_and_volatility_bumps(kind, sign):
    contract, market = _case()
    contract = replace(contract, option_type=kind)
    base = price_equity_option(contract, market)
    bumps = {
        "spot": (replace(market, spot=replace(market.spot, value=market.spot.value + 1.0)), sign),
        "discount": (replace(market, discount_curve=_higher_yield(market.discount_curve)), sign),
        "dividend": (replace(market, dividend_curve=_higher_yield(market.dividend_curve)), -sign),
        "volatility": (replace(market, volatility=replace(
            market.volatility, volatility=market.volatility.volatility + 0.01)), 1.0),
    }
    identities = {base.market.source_identity}
    for name, (bumped_market, direction) in bumps.items():
        bumped = price_equity_option(contract, bumped_market)
        assert direction * (bumped.npv - base.npv) > 0, name
        assert bumped.npv == pytest.approx(_ql_reference(contract, bumped_market),
                                          rel=1e-13, abs=1e-10)
        assert (bumped.market.discount_source_identity != base.market.discount_source_identity) == (
            name == "discount")
        assert (bumped.market.dividend_source_identity != base.market.dividend_source_identity) == (
            name == "dividend")
        identities.add(bumped.market.source_identity)
    assert len(identities) == 5


def test_curve_identity_changes_even_if_economics_match():
    contract, market = _case()
    original = price_equity_option(contract, market)
    renamed = price_equity_option(contract, replace(
        market, dividend_curve=replace(market.dividend_curve, curve_id="alternative-dividend")))
    assert renamed.npv == original.npv
    assert renamed.market.dividend_source_identity != original.market.dividend_source_identity
    assert renamed.market.source_identity != original.market.source_identity
    assert renamed.market.discount_source_identity == original.market.discount_source_identity


@pytest.mark.parametrize("role", ["discount_curve", "dividend_curve"])
def test_curve_extrapolation_must_be_explicit(role):
    contract, market = _case()
    curve = getattr(market, role)
    short_curve = replace(curve, knots=curve.knots[:2])
    short_market = replace(market, **{role: short_curve})
    with pytest.raises(UnsupportedInputError, match="horizon"):
        price_equity_option(contract, short_market)
    permitted = replace(short_market, **{role: replace(short_curve, extrapolate=True)})
    assert price_equity_option(contract, permitted).npv == pytest.approx(
        _ql_reference(contract, permitted), rel=1e-13, abs=1e-10)


def test_explicit_negative_rates_and_dividend_yields():
    contract, market = _case("JPY")
    market = replace(market, discount_curve=replace(
        market.discount_curve,
        knots=tuple((d, 1 / df) for d, df in market.discount_curve.knots)))
    assert price_equity_option(contract, market).npv == pytest.approx(
        _ql_reference(contract, market), abs=1e-10)


def test_price_does_not_mutate_quantlib_evaluation_date_and_aba_is_repeatable():
    a, ma = _case("USD")
    b, mb = _case("GBP", asof=date(2025, 8, 12))
    initial = ql.Date.from_date(date(2013, 6, 1))
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = initial
    try:
        first = price_equity_option(a, ma)
        assert settings.evaluationDate == initial
        price_equity_option(b, mb)
        assert settings.evaluationDate == initial
        assert price_equity_option(a, ma) == first
        assert settings.evaluationDate == initial
    finally:
        settings.evaluationDate = previous


@pytest.mark.parametrize("changes,message", [
    ({"position": True}, "position"),
    ({"position": 0}, "position"),
    ({"position": 1.0}, "position"),
    ({"quantity": -1.0}, "quantity"),
    ({"quantity": float("nan")}, "quantity"),
    ({"strike": 0.0}, "strike"),
    ({"option_type": "Other"}, "option_type"),
    ({"expiry": datetime(2026, 1, 1)}, "calendar date"),
    ({"exercise_style": "American"}, "European"),
    ({"settlement": "Physical"}, "cash settlement"),
    ({"settlement_date": date(2027, 1, 1)}, "settlement on expiry"),
])
def test_reject_invalid_or_unsupported_contract(changes, message):
    contract, _ = _case()
    with pytest.raises(ValueError, match=message):
        replace(contract, **changes)


@pytest.mark.parametrize("field,value,message", [
    ("volatility", -0.1, "nonnegative"),
    ("volatility", float("nan"), "finite"),
    ("volatility", True, "finite"),
    ("day_count", "unspecified", "unsupported day count"),
    ("volatility_type", "Normal", "lognormal"),
    ("volatility_type", "ShiftedLognormal", "lognormal"),
])
def test_reject_invalid_volatility_point(field, value, message):
    _, market = _case()
    with pytest.raises(ValueError, match=message):
        replace(market.volatility, **{field: value})


def test_reject_missing_and_incompatible_market_inputs():
    contract, market = _case()
    with pytest.raises(UnsupportedInputError, match="BlackScholesMerton"):
        replace(market, model="LocalVol")
    for field in ("discount_curve", "dividend_curve"):
        with pytest.raises(TypeError, match="typed"):
            replace(market, **{field: None})
    with pytest.raises(ValueError, match="spot"):
        replace(market.spot, value=0.0)
    with pytest.raises(ValueError, match="identities must match"):
        replace(market, volatility=replace(market.volatility, underlying_id="other"))
    with pytest.raises(ValueError, match="identities must match"):
        replace(market, volatility=replace(market.volatility, currency="CHF"))
    with pytest.raises(ValueError, match="identities must match"):
        replace(market, volatility=replace(market.volatility, asof=market.asof + timedelta(days=1)))
    with pytest.raises(ValueError, match="quote IDs must be distinct"):
        replace(market, volatility=replace(market.volatility, quote_id=market.spot.quote_id))
    with pytest.raises(ValueError, match="curve currency"):
        replace(market, dividend_curve=replace(market.dividend_curve, currency="CHF"))
    with pytest.raises(ValueError, match="curve role IDs must be distinct"):
        replace(market, dividend_curve=market.discount_curve)
    with pytest.raises(ValueError, match="start on equity market asof"):
        replace(market, discount_curve=replace(market.discount_curve,
            knots=tuple((d + timedelta(days=1), df) for d, df in market.discount_curve.knots)))
    with pytest.raises(ValueError, match="identity differs"):
        price_equity_option(replace(contract, underlying_id="other"), market)
    with pytest.raises(ValueError, match="identity differs"):
        price_equity_option(replace(contract, currency="GBP"), market)
    with pytest.raises(ValueError, match="expiry and strike"):
        price_equity_option(replace(contract, strike=contract.strike + 1), market)
    future = contract.expiry + timedelta(days=1)
    with pytest.raises(ValueError, match="expiry and strike"):
        price_equity_option(replace(contract, expiry=future, settlement_date=future), market)


@pytest.mark.parametrize("days", [0, -1])
def test_expiry_day_or_past_option_requires_settlement_observation(days):
    contract, market = _case()
    day = market.asof + timedelta(days=days)
    with pytest.raises(UnsupportedInputError, match="settlement observation"):
        price_equity_option(replace(contract, expiry=day, settlement_date=day), market)


def test_independent_forecast_discount_curves_match_quantlib_and_bump_economic_risks():
    contract, market = _case()
    forecast = DatedCurve("separate-forecast", market.currency,
                          ((market.asof, 1.0), (contract.expiry, .91)),
                          day_count="A365")
    market = replace(market, forecast_curve=forecast)
    result = price_equity_option(contract, market)
    expected_forward = market.spot.value * result.market.dividend_discount_factor / .91
    expected = ql.blackFormula(ql.Option.Call, contract.strike, expected_forward,
                               result.market.stddev, result.market.discount_factor) * contract.quantity
    assert result.npv == pytest.approx(expected, rel=1e-13)
    assert result.market.forecast_curve_id == forecast.curve_id
    assert result.market.forecast_source_identity == forecast.resolve(market.asof).source_identity
    assert result.market.forecast_discount_factor == pytest.approx(.91)

    # Independently construct the actual QuantLib option engine with its
    # separate forecasting process and payment discount handle.
    qd = ql.Date.from_date
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    settings.evaluationDate = qd(market.asof)
    try:
        def handle(curve):
            dc = ql.Actual360() if curve.day_count == "A360" else ql.Actual365Fixed()
            return ql.YieldTermStructureHandle(ql.DiscountCurve(
                [qd(d) for d, _ in curve.knots], [df for _, df in curve.knots], dc))

        vol = ql.BlackConstantVol(qd(market.asof), ql.NullCalendar(),
                                  market.volatility.volatility, ql.ActualActual(ql.ActualActual.ISDA))
        process = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(market.spot.value)),
            handle(market.dividend_curve), handle(forecast), ql.BlackVolTermStructureHandle(vol))
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, contract.strike),
                                  ql.EuropeanExercise(qd(contract.expiry)))
        option.setPricingEngine(ql.AnalyticEuropeanEngine(process, handle(market.discount_curve)))
        assert contract.quantity * option.NPV() == pytest.approx(result.npv, rel=1e-13)
    finally:
        settings.evaluationDate = old_date

    up_spot = replace(market, spot=replace(market.spot, value=market.spot.value * 1.01))
    up_vol = replace(market, volatility=replace(market.volatility, volatility=market.volatility.volatility + .01))
    up_dividend = replace(market, dividend_curve=replace(market.dividend_curve,
        knots=tuple((d, df * exp(-.0001 * (d-market.asof).days/365)) for d, df in market.dividend_curve.knots)))
    assert price_equity_option(contract, up_spot).npv > result.npv
    assert price_equity_option(contract, up_vol).npv > result.npv
    assert price_equity_option(contract, up_dividend).npv < result.npv
    for bumped in (up_spot, up_vol, up_dividend):
        assert price_equity_option(contract, bumped).npv == pytest.approx(
            _ql_reference(contract, bumped), rel=1e-13)
