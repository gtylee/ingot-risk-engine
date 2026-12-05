from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.products import (EuropeanSwaptionSpec, Premium, UnderlyingSwap,
                            price_european_swaption)
from ingot.conventions.indices import make_index


ASOF = date(2025, 1, 2)
EXPIRY = date(2026, 1, 2)
START = date(2026, 1, 9)
END = date(2031, 1, 9)


def curves(asof=ASOF, rate=.025):
    day = ql.Date(asof.day, asof.month, asof.year)
    handle = ql.YieldTermStructureHandle(ql.FlatForward(day, rate, ql.Actual365Fixed()))
    return handle, handle


def spec(**changes):
    values = dict(underlying=underlying(),
                  expiry=EXPIRY, settlement="Physical", settlement_method="PhysicalOTC",
                  settlement_date=START, volatility_type="normal", volatility=.01)
    values.update(changes)
    return EuropeanSwaptionSpec(**values)


def underlying(**changes):
    values = dict(start_date=START, end_date=END, notional=1_000_000,
        fixed_rate=.03, payer=True, currency="EUR", index_name="EUR-EURIBOR-6M",
        fixed_tenor="1Y", float_tenor="6M", fixed_calendar=ql.TARGET(),
        float_calendar=ql.TARGET(), index_calendar=ql.TARGET(),
        fixed_convention=ql.ModifiedFollowing,
        float_convention=ql.ModifiedFollowing, payment_convention=ql.ModifiedFollowing,
        fixed_day_count=ql.Thirty360(ql.Thirty360.BondBasis),
        float_day_count=ql.Actual360(), fixing_days=2)
    values.update(changes)
    return UnderlyingSwap(**values)


def price(contract, asof=ASOF):
    discount, forward = curves(asof)
    return price_european_swaption(contract, asof=asof,
                                   discount_curve=discount, forwarding_curve=forward)


@pytest.mark.parametrize("volatility_type,volatility,displacement", [
    ("normal", .01, 0.0), ("shifted_lognormal", .25, .02)])
def test_engine_matches_independent_analytic_formula(volatility_type, volatility, displacement):
    result = price(spec(volatility_type=volatility_type, volatility=volatility,
                        displacement=displacement))
    maturity = ql.Actual365Fixed().yearFraction(ql.Date(2, 1, 2025), ql.Date(2, 1, 2026))
    if volatility_type == "normal":
        unit = ql.bachelierBlackFormula(ql.Option.Call, .03, result.fair_rate,
                                        volatility * maturity ** .5)
    else:
        unit = ql.blackFormula(ql.Option.Call, .03, result.fair_rate,
                               volatility * maturity ** .5, 1.0, displacement)
    assert result.option_pv == pytest.approx(result.fixed_annuity * unit, rel=1e-11, abs=1e-8)


def test_original_eur_convention_reference_value_is_unchanged():
    result = price(spec(), ASOF)
    assert result.option_pv == pytest.approx(9417.819421825125, abs=1e-9)
    assert result.fair_rate == pytest.approx(.02532915784960091, abs=1e-14)
    assert result.fixed_annuity == pytest.approx(4524663.853619948, abs=1e-8)


def test_payer_receiver_parity_and_short_position():
    payer = price(spec())
    receiver = price(spec(underlying=replace(spec().underlying, payer=False)))
    assert payer.option_pv - receiver.option_pv == pytest.approx(
        payer.fixed_annuity * (payer.fair_rate - .03), abs=1e-8)
    short = price(spec(long=False))
    assert short.option_pv == pytest.approx(-payer.option_pv, abs=1e-12)


def test_premium_is_signed_separate_discounted_cashflow_and_survives_expiry():
    premium = Premium(2500, date(2026, 1, 6))
    long = price(spec(premium=premium))
    short = price(spec(premium=premium, long=False))
    discount, _ = curves()
    expected = -2500 * discount.discount(ql.Date(6, 1, 2026))
    assert long.premium_pv == pytest.approx(expected, abs=1e-12)
    assert short.premium_pv == pytest.approx(-expected, abs=1e-12)
    assert long.total_pv == pytest.approx(long.option_pv + expected, abs=1e-12)
    expired = price(spec(premium=premium, settlement="Cash",
                         settlement_method="ParYieldCurve", settlement_date=EXPIRY),
                    asof=date(2026, 1, 3))
    assert expired.option_pv == 0
    assert expired.premium_pv < 0
    after_start = price(spec(premium=premium, settlement="Cash",
                             settlement_method="ParYieldCurve", settlement_date=EXPIRY),
                        asof=date(2026, 1, 12))
    assert after_start.option_pv == after_start.premium_pv == 0
    paid = price(spec(premium=Premium(2500, date(2025, 1, 1))))
    assert paid.premium_pv == 0
    due_today = price(spec(premium=Premium(2500, ASOF)))
    assert due_today.premium_pv == -2500
    due_today_short = price(spec(premium=Premium(2500, ASOF), long=False))
    assert due_today_short.premium_pv == 2500


def test_zero_volatility_before_expiry_intrinsic():
    zero = price(spec(volatility=0.0))
    assert zero.option_pv == pytest.approx(zero.fixed_annuity * max(zero.fair_rate - .03, 0), abs=1e-8)


@pytest.mark.parametrize("payer,strike", [(True, .01), (False, .05)])
@pytest.mark.parametrize("include_event", [False, True])
def test_itm_expiry_day_fails_closed_independent_of_global_event_setting(payer, strike, include_event):
    settings = ql.Settings.instance()
    old_date, old_event = settings.evaluationDate, settings.includeReferenceDateEvents
    settings.includeReferenceDateEvents = include_event
    try:
        contract = spec(underlying=replace(spec().underlying, payer=payer, fixed_rate=strike),
                        premium=Premium(2500, EXPIRY))
        with pytest.raises(ValueError, match="expiry-day valuation"):
            price(contract, asof=EXPIRY)
        assert settings.includeReferenceDateEvents == include_event
        assert settings.evaluationDate == old_date
    finally:
        settings.includeReferenceDateEvents = old_event
        settings.evaluationDate = old_date


@pytest.mark.parametrize("include_event", [False, True])
def test_post_expiry_physical_trade_requires_exercise_history(include_event):
    settings = ql.Settings.instance()
    old_event = settings.includeReferenceDateEvents
    settings.includeReferenceDateEvents = include_event
    try:
        with pytest.raises(ValueError, match="exercise history and underlying obligations"):
            price(spec(underlying=replace(spec().underlying, fixed_rate=.01)),
                  asof=date(2026, 1, 3))
        assert settings.includeReferenceDateEvents == include_event
    finally:
        settings.includeReferenceDateEvents = old_event


@pytest.mark.parametrize("method", ["ParYieldCurve", "CollateralizedCashPrice"])
@pytest.mark.parametrize("model", ["DiscountCurve", "SwapRate"])
def test_supported_cash_settlement_methods_and_annuity_models(method, model):
    result = price(spec(settlement="Cash", settlement_method=method,
                        settlement_date=EXPIRY, cash_annuity_model=model))
    assert result.option_pv > 0
    assert result.option_pv == pytest.approx(result.total_pv, abs=1e-12)


@pytest.mark.parametrize("changes,match", [
    ({"settlement":"Cash", "settlement_method":"PhysicalOTC", "settlement_date":EXPIRY}, "cash settlement"),
    ({"settlement":"Cash", "settlement_method":"ParYieldCurve", "settlement_date":START}, "cash settlement"),
    ({"settlement":"Physical", "settlement_method":"PhysicalCleared"}, "physical settlement"),
    ({"settlement_date":EXPIRY}, "physical settlement"),
    ({"expiry":date(2026, 1, 12)}, "underlying start"),
    ({"cash_annuity_model":"Unknown"}, "CashAnnuityModel"),
    ({"volatility_type":"normal", "displacement":.01}, "no displacement"),
    ({"volatility_type":"shifted_lognormal", "displacement":-.03}, "strike"),
])
def test_ambiguous_or_unrepresented_terms_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        spec(**changes)


def test_curve_date_mismatch_rejected():
    discount, forward = curves(date(2025, 1, 3))
    with pytest.raises(ValueError, match="reference dates"):
        price_european_swaption(spec(), asof=ASOF,
                                discount_curve=discount, forwarding_curve=forward)


def test_gbp_index_and_independent_discount_projection_curves_are_bound_explicitly():
    index = make_index("GBP-LIBOR-6M")
    gbp = underlying(currency="GBP", index_name="GBP-LIBOR-6M",
        fixed_tenor="6M", fixed_calendar=ql.TARGET(),
        float_calendar=index.fixingCalendar(), index_calendar=index.fixingCalendar(),
        fixed_day_count=ql.Actual365Fixed(), float_day_count=ql.Actual360(),
        fixing_days=index.fixingDays())
    q_asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    discount = ql.YieldTermStructureHandle(ql.FlatForward(q_asof, .015, ql.Actual365Fixed()))
    forwarding = ql.YieldTermStructureHandle(ql.FlatForward(q_asof, .035, ql.Actual365Fixed()))
    result = price_european_swaption(spec(underlying=gbp), asof=ASOF,
        discount_curve=discount, forwarding_curve=forwarding)
    assert result.fair_rate > .02
    assert result.option_pv > 0
    same_curve = price_european_swaption(spec(underlying=gbp), asof=ASOF,
        discount_curve=discount, forwarding_curve=discount)
    assert result.fair_rate != pytest.approx(same_curve.fair_rate, abs=1e-6)


def test_index_currency_or_schedule_calendar_mismatch_is_rejected():
    mismatched = underlying(currency="GBP", index_name="GBP-LIBOR-6M")
    discount, forwarding = curves()
    with pytest.raises(ValueError, match="currency, index, tenor, calendar or fixing lag"):
        price_european_swaption(spec(underlying=mismatched), asof=ASOF,
            discount_curve=discount, forwarding_curve=forwarding)
