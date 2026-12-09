"""CRR convertible scope, units, model limits and QuantLib comparisons."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from math import exp, sqrt

import pytest
import QuantLib as ql

from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.errors import UnsupportedInputError
from ingot.market.convertible_bond import ConvertibleBondMarket, IssuerCreditSpreadQuote
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquitySpotQuote
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.bond import price_bond
from ingot.products.bond_terms import BondContract
from ingot.products.convertible_bond import price_convertible_bond
from ingot.products.convertible_terms import ConvertibleBondContract, ConvertibleSoftCall
from ingot.products.callable_bond_terms import BondExercise

QDATE = ql.Date.from_date


def _curve(asof, currency, curve_id, rate, clock="ACT/365F", days=(0, 180, 365, 1000)):
    denominator = 365 if clock in {"ACT/365F", "A365F"} else 360
    return DatedCurve(curve_id, currency, tuple(
        (asof + timedelta(days=day), exp(-rate * day / denominator)) for day in days),
        day_count=clock)


def _case(currency="GBP", *, asof=date(2025, 4, 10), face=2500., holdings=3.,
          ratio_per100=2., redemption=100., credit_spread=.015, clock="ACT/365F",
          maturity=date(2027, 4, 9), first_date=None):
    calendar = {"GBP": "UK", "USD": "US", "CHF": "CHF"}[currency]
    issue = date(2024, 4, 9)
    terms = ScheduleTerms(
        start=issue, end=maturity, tenor="6M", calendar=calendar,
        convention="Following", term_convention="Following", rule="Forward",
        end_of_month=False, payment_lag=0, payment_calendar=calendar,
        payment_convention="Following", coupon_day_count="ACT/365F",
        notional=face, payer=False, fixed_rate=.03, first_date=first_date)
    bond = BondContract(
        "CB1", "SEC1", currency, issue, maturity, 0, calendar,
        face, holdings, "selected-reference", terms, redemption_per100=redemption)
    expiry = compile_schedule(terms)[-1].payment_date
    contract = ConvertibleBondContract(
        bond, "QuotedEquity", ratio_per100 * face / 100., expiry)
    risk_free = _curve(asof, currency, bond.reference_curve_id, .03, clock)
    market = ConvertibleBondMarket(
        "selected-market", EquitySpotQuote("spot1", "QuotedEquity", currency, asof, 48.),
        risk_free, risk_free, _curve(asof, currency, "selected-dividend", .01, clock),
        EquityBlackVolatilityPoint("vol1", "QuotedEquity", currency, asof, expiry,
                                   48., .22, clock),
        IssuerCreditSpreadQuote("issuer1", "SEC1", currency, asof, credit_spread),
        "synthetic selected quotes",
    )
    return contract, market


@contextmanager
def _ql_settings(asof):
    settings = ql.Settings.instance()
    old = (settings.evaluationDate, settings.includeReferenceDateEvents,
           settings.includeTodaysCashFlows)
    settings.evaluationDate = QDATE(asof)
    settings.includeReferenceDateEvents = False
    settings.includeTodaysCashFlows = False
    try:
        yield
    finally:
        settings.evaluationDate, settings.includeReferenceDateEvents, settings.includeTodaysCashFlows = old


def _ql_reference(contract, market, steps):
    """Separate instrument setup using QuantLib-generated dates and explicit rate curves."""
    bond = contract.bond
    terms = bond.coupon_terms
    calendar = {
        "GBP": ql.UnitedKingdom(),
        "USD": ql.UnitedStates(ql.UnitedStates.Settlement),
        "CHF": ql.Switzerland(),
    }[bond.currency]
    dc = ql.Actual365Fixed() if market.discount_curve.day_count == "A365F" else ql.Actual360()
    with _ql_settings(market.asof):
        schedule = ql.Schedule(
            QDATE(terms.start), QDATE(terms.end), ql.Period(terms.tenor), calendar,
            ql.Following, ql.Following, ql.DateGeneration.Forward, False,
            QDATE(terms.first_date) if terms.first_date is not None else ql.Date())
        if contract.exercise_style == "American":
            exercise = ql.AmericanExercise(QDATE(max(contract.conversion_dates[0], market.asof)),
                                           QDATE(contract.exercise_date))
        elif contract.exercise_style == "Bermudan":
            exercise = ql.BermudanExercise([QDATE(day) for day in contract.conversion_dates
                                            if day > market.asof])
        else:
            exercise = ql.EuropeanExercise(QDATE(contract.exercise_date))
        def build(rights):
            return ql.ConvertibleFixedCouponBond(
                exercise, 100 * contract.conversion_ratio / bond.face_amount,
                rights, QDATE(bond.issue_date), bond.settlement_days,
                [terms.fixed_rate], ql.Actual365Fixed(), schedule, bond.redemption_per100)
        # Independent QL convention test: pass Clean directly when possible;
        # the candidate passes effective Dirty after shared ORE quote logic.
        bare = build(ql.CallabilitySchedule())
        rights = ql.CallabilitySchedule()
        for wrapper in contract.callability:
            event = wrapper.exercise if isinstance(wrapper, ConvertibleSoftCall) else wrapper
            if event.exercise_date <= market.asof:
                continue
            day = QDATE(event.exercise_date)
            if event.include_accrual and event.fee_per100 == 0.:
                kind = ql.BondPrice.Clean if event.price_type == "Clean" else ql.BondPrice.Dirty
                price = ql.BondPrice(event.price_per100, kind)
            else:
                accrual = bare.accruedAmount(day)
                amount = event.price_per100 + event.fee_per100
                if event.price_type == "Clean":
                    amount += accrual
                if not event.include_accrual:
                    amount -= accrual
                price = ql.BondPrice(amount, ql.BondPrice.Dirty)
            if isinstance(wrapper, ConvertibleSoftCall):
                rights.append(ql.SoftCallability(price, day, wrapper.trigger_ratio))
            else:
                kind = ql.Callability.Call if event.exercise_type == "Call" else ql.Callability.Put
                rights.append(ql.Callability(price, kind, day))
        instrument = build(rights)

        def handle(curve):
            return ql.YieldTermStructureHandle(ql.DiscountCurve(
                [QDATE(d) for d, _ in curve.knots], [df for _, df in curve.knots], dc))

        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(market.spot.value)), handle(market.dividend_curve),
            handle(market.equity_risk_free_curve),
            ql.BlackVolTermStructureHandle(ql.BlackConstantVol(
                QDATE(market.asof), ql.NullCalendar(), market.volatility.volatility, dc)))
        instrument.setPricingEngine(ql.BinomialCRRConvertibleEngine(
            process, steps, ql.QuoteHandle(ql.SimpleQuote(market.issuer_spread.spread))))
        return (float(instrument.NPV()), float(instrument.settlementValue()),
                float(instrument.dirtyPrice()), float(instrument.cleanPrice()),
                float(instrument.accruedAmount()))


@pytest.mark.parametrize("currency,clock", [
    ("GBP", "ACT/365F"), ("USD", "ACT/360"), ("CHF", "ACT/365F"),
])
def test_match_independent_quantlib_and_scale_money(currency, clock):
    contract, market = _case(currency, clock=clock, redemption=104.)
    result = price_convertible_bond(contract, market, time_steps=512)
    reference = _ql_reference(contract, market, 512)
    scale = contract.bond.face_amount * contract.bond.holdings / 100.
    assert result.currency == currency
    assert result.settlement_date == result.asof == market.asof
    assert result.signed_npv == pytest.approx(reference[0] * scale, abs=1e-8, rel=1e-12)
    assert result.signed_settlement_value == pytest.approx(reference[1] * scale, abs=1e-8)
    assert result.dirty_price_per100 == pytest.approx(reference[2], abs=1e-10)
    assert result.clean_price_per100 == pytest.approx(reference[3], abs=1e-10)
    assert result.accrued_per100 == pytest.approx(reference[4], abs=1e-10)
    assert result.signed_accrued_amount == pytest.approx(reference[4] * scale, abs=1e-8)
    assert result.accrued_per100 > 0
    assert result.conversion_ratio == 50.
    assert result.conversion_ratio_per100 == 2.
    assert result.redemption_conversion_price == 52.
    assert result.market.discount_source_identity == result.market.equity_risk_free_source_identity
    assert result.market.discount_source_identity != result.market.dividend_source_identity
    assert result.market.risk_free_rate == pytest.approx(.03, abs=1e-12)
    assert result.market.dividend_yield == pytest.approx(.01, abs=1e-12)
    assert result.market.issuer_spread.spread == .015
    assert len(result.market.source_identity) == 64


def test_face_ratio_and_signed_holdings_are_separate_from_per100_price():
    a, ma = _case(face=100., holdings=1.)
    b, mb = _case(face=4000., holdings=-7.)
    pa = price_convertible_bond(a, ma, time_steps=384)
    pb = price_convertible_bond(b, mb, time_steps=384)
    assert pa.conversion_ratio_per100 == pb.conversion_ratio_per100 == 2.
    assert pb.conversion_ratio == 80.
    assert pb.dirty_price_per100 == pa.dirty_price_per100
    assert pb.clean_price_per100 == pa.clean_price_per100
    assert pb.signed_npv == pytest.approx(-280 * pa.signed_npv)
    assert pb.signed_accrued_amount == pytest.approx(-280 * pa.signed_accrued_amount)
    assert pb.market.source_identity == pa.market.source_identity
    zero = price_convertible_bond(replace(b, bond=replace(b.bond, holdings=0.)), mb, time_steps=384)
    assert zero.signed_npv == zero.signed_accrued_amount == 0.
    assert zero.dirty_price_per100 == pa.dirty_price_per100


def test_irregular_coupon_and_adjusted_maturity_follow_shared_schedule():
    contract, market = _case(maturity=date(2027, 4, 10), first_date=date(2024, 8, 9))
    result = price_convertible_bond(contract, market, time_steps=512)
    assert result.exercise_date == date(2027, 4, 12)
    assert result.signed_npv == pytest.approx(
        _ql_reference(contract, market, 512)[0] * contract.bond.face_amount
        * contract.bond.holdings / 100, abs=1e-8, rel=1e-12)


def test_zero_credit_spread_converges_to_european_terminal_conversion_limit():
    contract, market = _case(asof=date(2025, 4, 9), face=100., holdings=1.,
                             credit_spread=0.)
    # With no issuer spread, the QL model converts at maturity iff the share
    # value exceeds redemption PLUS the final coupon. Earlier coupons remain.
    # The independent reference is therefore straight bond + European call
    # on the conversion value, with the final coupon included in its strike.
    cash_bond = price_bond(
        contract.bond, MarketInputs(market.asof, (market.discount_curve,), {}, "test"),
        include_reference_date_flows=False)
    final_coupon = contract.coupon_schedule[-1].signed_amount()
    strike = (contract.bond.redemption_per100 + final_coupon) / contract.conversion_ratio
    time = (contract.exercise_date - market.asof).days / 365
    call = ql.blackFormula(ql.Option.Call, strike, market.spot.value * exp((.03-.01)*time),
                           .22 * sqrt(time), exp(-.03*time))
    expected = cash_bond.signed_npv + contract.conversion_ratio * call
    coarse = price_convertible_bond(contract, market, time_steps=64).signed_npv
    medium = price_convertible_bond(contract, market, time_steps=512).signed_npv
    fine = price_convertible_bond(contract, market, time_steps=2048).signed_npv
    # One basis point of par for the finest tree, tighter than the coarse run.
    assert abs(fine - expected) < .01
    assert abs(fine - expected) < abs(coarse - expected)
    assert abs(fine - medium) < .02


def test_deep_out_of_money_conversion_converges_to_spread_discounted_bond():
    contract, market = _case(asof=date(2025, 4, 9), face=100., holdings=1.,
                             credit_spread=.02, ratio_per100=.0001)
    expected = price_bond(
        contract.bond, MarketInputs(market.asof, (market.discount_curve,), {}, "test"),
        security_spread=market.issuer_spread.spread).signed_npv
    fine = price_convertible_bond(contract, market, time_steps=2048).signed_npv
    assert fine == pytest.approx(expected, abs=.01)


def test_bumps_reprice_and_retain_distinct_quote_and_curve_lineage():
    contract, market = _case()
    base = price_convertible_bond(contract, market, time_steps=1024)
    discount = _curve(market.asof, market.currency, market.discount_curve.curve_id, .032)
    bumps = {
        "spot": replace(market, spot=replace(market.spot, value=market.spot.value + 2.)),
        "vol": replace(market, volatility=replace(market.volatility, volatility=.25)),
        "dividend": replace(market, dividend_curve=_curve(
            market.asof, market.currency, market.dividend_curve.curve_id, .02)),
        "spread": replace(market, issuer_spread=replace(market.issuer_spread, spread=.025)),
        "risk_free": replace(market, discount_curve=discount, equity_risk_free_curve=discount),
    }
    identities = {base.market.source_identity}
    directions = {"spot": 1, "vol": 1, "dividend": -1, "spread": -1}
    for key, bumped_market in bumps.items():
        bumped = price_convertible_bond(contract, bumped_market, time_steps=1024)
        if key in directions:
            assert directions[key] * (bumped.signed_npv - base.signed_npv) > 0, key
        else:
            assert bumped.signed_npv != base.signed_npv
        assert bumped.signed_npv == pytest.approx(
            _ql_reference(contract, bumped_market, 1024)[0] * contract.bond.face_amount
            * contract.bond.holdings / 100, abs=1e-8, rel=1e-12)
        assert (bumped.market.discount_source_identity != base.market.discount_source_identity) == (
            key == "risk_free")
        assert (bumped.market.dividend_source_identity != base.market.dividend_source_identity) == (
            key == "dividend")
        identities.add(bumped.market.source_identity)
    assert len(identities) == 6


def test_aba_isolation_restores_quantlib_settings_even_when_settlement_rejected():
    a, ma = _case(asof=date(2025, 4, 9))
    b, mb = _case("USD", asof=date(2025, 4, 10))
    settings = ql.Settings.instance()
    original = (settings.evaluationDate, settings.includeReferenceDateEvents,
                settings.includeTodaysCashFlows)
    desired = (QDATE(date(2010, 9, 20)), True, True)
    settings.evaluationDate, settings.includeReferenceDateEvents, settings.includeTodaysCashFlows = desired
    try:
        first = price_convertible_bond(a, ma, time_steps=128)
        price_convertible_bond(b, mb, time_steps=128)
        assert price_convertible_bond(a, ma, time_steps=128) == first
        invalid, invalid_market = _case(asof=date(2025, 4, 12))  # Saturday
        with pytest.raises(UnsupportedInputError, match="settlement must equal"):
            price_convertible_bond(invalid, invalid_market, time_steps=128)
        assert (settings.evaluationDate, settings.includeReferenceDateEvents,
                settings.includeTodaysCashFlows) == desired
    finally:
        settings.evaluationDate, settings.includeReferenceDateEvents, settings.includeTodaysCashFlows = original


def test_explicit_curve_horizon_and_flatness():
    contract, market = _case()
    narrow = _curve(market.asof, market.currency, market.discount_curve.curve_id, .03,
                    days=(0, 365))
    with pytest.raises(UnsupportedInputError, match="horizon"):
        price_convertible_bond(contract, replace(
            market, discount_curve=narrow, equity_risk_free_curve=narrow), time_steps=128)
    allowed = replace(narrow, extrapolate=True)
    renarrow = replace(market, discount_curve=allowed, equity_risk_free_curve=allowed)
    assert price_convertible_bond(contract, renarrow, time_steps=128).signed_npv == pytest.approx(
        price_convertible_bond(contract, market, time_steps=128).signed_npv, abs=1e-8)
    curve = market.discount_curve
    nonflat = replace(curve, knots=(curve.knots[0], (curve.knots[1][0], .996),
                                    *curve.knots[2:]))
    with pytest.raises(UnsupportedInputError, match="flat curve"):
        price_convertible_bond(contract, replace(
            market, discount_curve=nonflat, equity_risk_free_curve=nonflat), time_steps=128)
    nonflat_dividend = replace(market.dividend_curve, knots=nonflat.knots)
    with pytest.raises(UnsupportedInputError, match="flat curve"):
        price_convertible_bond(contract, replace(market, dividend_curve=nonflat_dividend),
                               time_steps=128)


@pytest.mark.parametrize("steps", [True, 0, -1, 1, 80.0])
def test_require_explicit_valid_lattice_steps(steps):
    contract, market = _case()
    with pytest.raises(ValueError, match="time steps"):
        price_convertible_bond(contract, market, time_steps=steps)


@pytest.mark.parametrize("fields,message", [
    ({"conversion_ratio": 0.}, "conversion ratio"),
    ({"conversion_ratio": float("inf")}, "conversion ratio"),
    ({"exercise_style": "American"}, "two explicit dates"),
    ({"conversion_settlement": "Cash"}, "physical"),
    ({"conversion_settlement_date": date(2027, 4, 12)}, "delivery must occur"),
    ({"exercise_date": date(2027, 4, 6), "conversion_settlement_date": date(2027, 4, 6)}, "final bond"),
])
def test_reject_unsupported_conversion_terms(fields, message):
    contract, _ = _case()
    with pytest.raises(ValueError, match=message):
        replace(contract, **fields)


@pytest.mark.parametrize("field,value,message", [
    ("settlement_days", 2, "zero-day"),
    ("income_curve_id", "other-income", "separate income"),
    ("credit_curve_id", "default-curve", "flat issuer spread"),
    ("coupon_terms", None, "fixed coupons"),
    ("settlement_calendar", "US", "calendars must agree"),
])
def test_reject_bond_features_outside_crr(field, value, message):
    contract, _ = _case()
    with pytest.raises(UnsupportedInputError, match=message):
        replace(contract, bond=replace(contract.bond, **{field: value}))


def test_reject_separately_unrepresentable_payment_and_coupon_terms():
    contract, _ = _case()
    for change in ({"payment_lag": 1}, {"payment_convention": "Preceding"},
                   {"payment_calendar": "US"}):
        with pytest.raises(UnsupportedInputError, match="payment"):
            replace(contract, bond=replace(
                contract.bond, coupon_terms=replace(contract.bond.coupon_terms, **change)))
    with pytest.raises(UnsupportedInputError, match="nonnegative fixed coupons"):
        replace(contract, bond=replace(
            contract.bond, coupon_terms=replace(contract.bond.coupon_terms, fixed_rate=-.01)))


def test_reject_unsupported_models_mismatched_curves_and_source_identities():
    contract, market = _case()
    with pytest.raises(UnsupportedInputError, match="TsiveriotisFernandesCRR"):
        replace(market, model="Other")
    with pytest.raises(UnsupportedInputError, match="positive volatility"):
        replace(market, volatility=replace(market.volatility, volatility=0.))
    with pytest.raises(UnsupportedInputError, match="one risk-free curve"):
        replace(market, equity_risk_free_curve=replace(market.discount_curve, curve_id="other"))
    with pytest.raises(UnsupportedInputError, match="one risk-free curve"):
        replace(market, equity_risk_free_curve=_curve(
            market.asof, market.currency, market.discount_curve.curve_id, .04))
    with pytest.raises(UnsupportedInputError, match="one model clock"):
        replace(market, volatility=replace(market.volatility, day_count="ACT/360"))
    with pytest.raises(ValueError, match="market identities"):
        replace(market, issuer_spread=replace(market.issuer_spread, currency="USD"))
    with pytest.raises(ValueError, match="market identities"):
        replace(market, volatility=replace(market.volatility, underlying_id="Foreign"))
    with pytest.raises(ValueError, match="quote IDs must be distinct"):
        replace(market, issuer_spread=replace(market.issuer_spread, quote_id=market.spot.quote_id))
    with pytest.raises(ValueError, match="nonnegative"):
        replace(market.issuer_spread, spread=-.01)
    with pytest.raises(ValueError, match="bond/issuer/equity identity"):
        price_convertible_bond(replace(contract, underlying_id="another"), market, time_steps=128)
    with pytest.raises(ValueError, match="bond/issuer/equity identity"):
        price_convertible_bond(contract, replace(market, issuer_spread=replace(
            market.issuer_spread, security_id="another-security")), time_steps=128)
    with pytest.raises(ValueError, match="reference curve"):
        price_convertible_bond(replace(contract, bond=replace(
            contract.bond, reference_curve_id="another")), market, time_steps=128)
    with pytest.raises(ValueError, match="volatility point must match"):
        price_convertible_bond(contract, replace(market, volatility=replace(
            market.volatility, expiry=market.volatility.expiry + timedelta(days=1))),
            time_steps=128)


def test_future_issuance_rejected_before_tree():
    contract, market = _case(asof=date(2024, 4, 8))
    with pytest.raises(UnsupportedInputError, match="future bond issuance"):
        price_convertible_bond(contract, market, time_steps=128)


def test_expired_contract_requires_actual_conversion_or_settlement_history():
    contract, old = _case()
    # The current market has a live volatility point for a different future
    # maturity, which must not be used to mark an already expired contract.
    asof = date(2027, 4, 12)
    risk_free = _curve(asof, old.currency, old.discount_curve.curve_id, .03)
    market = replace(old,
        spot=replace(old.spot, asof=asof),
        discount_curve=risk_free, equity_risk_free_curve=risk_free,
        dividend_curve=_curve(asof, old.currency, old.dividend_curve.curve_id, .01),
        volatility=replace(old.volatility, asof=asof, expiry=asof + timedelta(days=365)),
        issuer_spread=replace(old.issuer_spread, asof=asof))
    with pytest.raises(UnsupportedInputError, match="expired convertible"):
        price_convertible_bond(contract, market, time_steps=128)


def test_positive_credit_near_atm_requires_fine_grid_convergence():
    contract, market = _case(face=100., holdings=1.)
    coarse = price_convertible_bond(contract, market, time_steps=128).dirty_price_per100
    fine = price_convertible_bond(contract, market, time_steps=8192).dirty_price_per100
    finer = price_convertible_bond(contract, market, time_steps=16384).dirty_price_per100
    # The TF blend changes at a conversion boundary, so successive CRR prices
    # may oscillate. Test a two-basis-point-of-par stability target on the
    # fine grids, not false monotonicity of every intermediate lattice.
    assert abs(finer - fine) < .02
    assert abs(finer - fine) < abs(finer - coarse)


def test_deep_in_money_limit_to_stock_and_earlier_coupons():
    contract, market = _case(asof=date(2025, 4, 9), face=100., holdings=1.,
                             credit_spread=.02, ratio_per100=20.)
    time = (contract.exercise_date - market.asof).days / 365.
    earlier = sum(c.signed_amount() * exp(-.03 * (c.payment_date - market.asof).days/365.)
                  for c in contract.coupon_schedule
                  if market.asof < c.payment_date < contract.exercise_date)
    expected = contract.conversion_ratio * market.spot.value * exp(-.01 * time) + earlier
    fine = price_convertible_bond(contract, market, time_steps=2048).signed_npv
    assert fine == pytest.approx(expected, abs=.02)


def test_zero_fixed_coupon_and_explicit_redemption_quote():
    contract, market = _case(redemption=101.5)
    contract = replace(contract, bond=replace(
        contract.bond, coupon_terms=replace(contract.bond.coupon_terms, fixed_rate=0.)))
    result = price_convertible_bond(contract, market, time_steps=512)
    assert result.accrued_per100 == 0.
    assert result.redemption_conversion_price == 50.75
    assert result.signed_npv == pytest.approx(
        _ql_reference(contract, market, 512)[0] * contract.bond.face_amount
        * contract.bond.holdings / 100., abs=1e-8)


@pytest.mark.parametrize("currency,clock,style", [
    ("GBP", "ACT/365F", "American"),
    ("USD", "ACT/360", "Bermudan"),
    ("CHF", "ACT/365F", "European"),
])
def test_early_conversion_and_call_put_soft_call_match_independent_ql(currency, clock, style):
    base, market = _case(currency, clock=clock, face=2500., holdings=-3., redemption=104.,
                         credit_spread=.012)
    market = replace(market, spot=replace(market.spot, value=55.),
                     dividend_curve=_curve(market.asof, currency, "selected-dividend", .027, clock))
    start = date(2025, 6, 16)
    conversion_dates = {
        "American": (start, base.exercise_date),
        "Bermudan": (start, date(2026, 4, 9), date(2026, 10, 9), base.exercise_date),
        "European": (),
    }[style]
    # Call on a coupon date, put in a coupon period, then one-observation soft call.
    call = BondExercise(date(2026, 4, 9), "Call", 108., price_type="Clean")
    put = BondExercise(date(2025, 11, 17), "Put", 97., price_type="Dirty",
                       include_accrual=False, fee_per100=.25)
    soft = ConvertibleSoftCall(BondExercise(date(2026, 10, 9), "Call", 106.), 1.1)
    contract = replace(base, exercise_style=style, conversion_dates=conversion_dates,
                       callability=(soft, call, put))
    result = price_convertible_bond(contract, market, time_steps=768)
    reference = _ql_reference(contract, market, 768)
    scale = contract.bond.holdings * contract.bond.face_amount / 100.
    assert result.exercise_style == style
    assert result.live_conversion_dates == (conversion_dates or (base.exercise_date,))
    assert not result.acknowledged_past_conversion_dates
    assert not result.acknowledged_past_callability
    assert tuple(event.event for event in result.live_callability) == (put, call, soft)
    assert result.signed_npv == pytest.approx(reference[0] * scale, abs=1e-8, rel=1e-12)
    assert result.signed_settlement_value == pytest.approx(reference[1] * scale, abs=1e-8)
    assert result.dirty_price_per100 == pytest.approx(reference[2], abs=1e-10)
    assert result.clean_price_per100 == pytest.approx(reference[3], abs=1e-10)
    assert result.accrued_per100 == pytest.approx(reference[4], abs=1e-10)
    assert result.signed_accrued_amount == pytest.approx(reference[4] * scale, abs=1e-8)
    put_receipt, call_receipt, soft_receipt = result.live_callability
    assert put_receipt.redemption.accrued_per100 > 0
    assert put_receipt.redemption.effective_dirty_price_per100 == pytest.approx(
        97. - put_receipt.redemption.accrued_per100 + .25)
    assert put_receipt.redemption.redemption_amount == pytest.approx(
        put_receipt.redemption.effective_dirty_price_per100 * 25.)
    assert not put_receipt.redemption.coupon_paid_separately
    assert call_receipt.redemption.coupon_paid_separately
    assert call_receipt.redemption.accrued_per100 == 0.
    assert call_receipt.redemption.effective_dirty_price_per100 == 108.
    assert soft_receipt.trigger_price_per_share == pytest.approx(104. / 2. * 1.1)
    assert call_receipt.trigger_price_per_share is None


def test_immediate_conversion_and_options_give_expected_orderings_at_zero_spread():
    base, market = _case(face=100., holdings=1., credit_spread=0.)
    market = replace(market, dividend_curve=_curve(market.asof, market.currency,
                                                   "selected-dividend", .06))
    date1, date2 = date(2025, 7, 9), date(2026, 7, 9)
    american = replace(base, exercise_style="American", conversion_dates=(date1, base.exercise_date))
    bermudan = replace(base, exercise_style="Bermudan", conversion_dates=(date1, date2, base.exercise_date))
    price = lambda c: price_convertible_bond(c, market, time_steps=1024).dirty_price_per100
    eu, be, am = price(base), price(bermudan), price(american)
    assert eu <= be <= am
    assert am - eu > .01  # high dividend creates real value for earlier conversion
    call = BondExercise(date2, "Call", 95., price_type="Dirty")
    put = BondExercise(date2, "Put", 120., price_type="Dirty")
    hard_call = price(replace(american, callability=(call,)))
    soft_call = price(replace(american, callability=(ConvertibleSoftCall(call, 1.2),)))
    holder_put = price(replace(american, callability=(put,)))
    assert hard_call < soft_call < am < holder_put
    # No QL hidden clean/dirty substitution: a clean call and the equivalent
    # explicitly calculated dirty quote give the same full value.
    clean = replace(call, price_type="Clean")
    with_clean = price_convertible_bond(replace(american, callability=(clean,)), market, time_steps=1024)
    dirty = with_clean.live_callability[0].redemption.effective_dirty_price_per100
    assert price(replace(american, callability=(replace(call, price_per100=dirty),))) == with_clean.dirty_price_per100


def test_past_discrete_and_american_windows_are_explicit_and_clipped():
    base, market = _case()
    past_conversion = date(2025, 4, 9)
    same_day = market.asof
    future_conversion = date(2026, 4, 9)
    past_put = BondExercise(past_conversion, "Put", 101.)
    today_call = BondExercise(same_day, "Call", 102.)
    future_call = BondExercise(date(2026, 10, 9), "Call", 106.)
    bermudan = replace(base, exercise_style="Bermudan", conversion_dates=(past_conversion, same_day,
                         future_conversion, base.exercise_date), callability=(past_put, today_call, future_call))
    with pytest.raises(UnsupportedInputError, match="past exercises"):
        price_convertible_bond(bermudan, market, time_steps=512)
    marked = price_convertible_bond(replace(bermudan, past_exercises_not_taken=True), market, time_steps=512)
    assert marked.acknowledged_past_conversion_dates == (past_conversion, same_day)
    assert marked.live_conversion_dates == (future_conversion, base.exercise_date)
    assert marked.acknowledged_past_callability == (past_put, today_call)
    assert tuple(event.event for event in marked.live_callability) == (future_call,)
    live_only = replace(bermudan, conversion_dates=(future_conversion, base.exercise_date),
                        callability=(future_call,))
    assert marked.dirty_price_per100 == price_convertible_bond(live_only, market, time_steps=512).dirty_price_per100

    american = replace(base, exercise_style="American", conversion_dates=(past_conversion, base.exercise_date))
    with pytest.raises(UnsupportedInputError, match="past exercises"):
        price_convertible_bond(american, market, time_steps=512)
    marked = price_convertible_bond(replace(american, past_exercises_not_taken=True), market, time_steps=512)
    assert marked.live_conversion_dates == (market.asof, base.exercise_date)
    assert marked.acknowledged_past_conversion_dates == (past_conversion,)
    assert marked.dirty_price_per100 == price_convertible_bond(
        replace(american, conversion_dates=(market.asof, base.exercise_date)), market,
        time_steps=512).dirty_price_per100
    # A single remaining Bermudan maturity opportunity is not an extra at-t0 right.
    residual = replace(bermudan, conversion_dates=(past_conversion, base.exercise_date),
                       callability=(), past_exercises_not_taken=True)
    assert price_convertible_bond(residual, market, time_steps=512).dirty_price_per100 == (
        price_convertible_bond(base, market, time_steps=512).dirty_price_per100)


def test_distinct_option_event_date_collisions_fail_closed_and_fine_grid_works():
    base, market = _case()
    # Coupon is Apr 9; a separate call on Apr 8 snaps onto it on a coarse grid.
    call = BondExercise(date(2026, 4, 8), "Call", 105.)
    contract = replace(base, exercise_style="American",
                       conversion_dates=(date(2025, 8, 11), base.exercise_date), callability=(call,))
    with pytest.raises(UnsupportedInputError, match="collide on CRR lattice node"):
        price_convertible_bond(contract, market, time_steps=32)
    fine = price_convertible_bond(contract, market, time_steps=2048)
    assert fine.dirty_price_per100 == pytest.approx(_ql_reference(contract, market, 2048)[2], abs=1e-10)
    # Two distinct option events may also collide even away from coupons.
    near_today = BondExercise(market.asof + timedelta(days=1), "Put", 100.)
    with pytest.raises(UnsupportedInputError, match="collide"):
        price_convertible_bond(replace(base, callability=(near_today,)), market, time_steps=16)


def test_reject_invalid_early_conversion_schedule_and_callability_contracts():
    base, _ = _case()
    earliest, middle = date(2025, 7, 9), date(2026, 7, 9)
    call = BondExercise(middle, "Call", 104.)
    put = BondExercise(middle, "Put", 100.)
    for edits in (
        {"exercise_style": "American", "conversion_dates": (earliest, middle, base.exercise_date)},
        {"exercise_style": "Bermudan", "conversion_dates": (middle, earliest, base.exercise_date)},
        {"exercise_style": "Bermudan", "conversion_dates": (earliest, earliest, base.exercise_date)},
        {"exercise_style": "Bermudan", "conversion_dates": (earliest, middle)},
        {"exercise_style": "American", "conversion_dates": (date(2024, 1, 1), base.exercise_date)},
        {"conversion_dates": (earliest, base.exercise_date)},
        {"callability": (call, put)},
        {"callability": (BondExercise(base.exercise_date, "Call", 105.),)},
        {"past_exercises_not_taken": 1},
    ):
        with pytest.raises(ValueError):
            replace(base, **edits)
    for build in (
        lambda: ConvertibleSoftCall(put, 1.2),
        lambda: ConvertibleSoftCall(call, 0.),
        lambda: ConvertibleSoftCall(call, float("inf")),
        lambda: ConvertibleSoftCall(call, 1.2, observations_required=20, observation_window=30),
        lambda: ConvertibleSoftCall(call, 1.2, observation_window=True),
        lambda: replace(call, notice_date=middle - timedelta(days=30)),
        lambda: replace(call, settlement_date=middle + timedelta(days=5)),
        lambda: replace(call, principal_fraction=.5),
        lambda: replace(call, exercise_style="American"),
        lambda: replace(call, conditional=True),
    ):
        with pytest.raises(ValueError):
            build()


def test_early_option_market_bumps_reprice_independently_and_restore_settings():
    base, market = _case("CHF", face=4000., holdings=2., redemption=103.)
    start = date(2025, 7, 9)
    call = ConvertibleSoftCall(BondExercise(date(2026, 10, 9), "Call", 107.), 1.15)
    contract = replace(base, exercise_style="American", conversion_dates=(start, base.exercise_date),
                       callability=(call,))
    original = price_convertible_bond(contract, market, time_steps=512)
    for bumped in (
        replace(market, spot=replace(market.spot, value=market.spot.value + 5.)),
        replace(market, issuer_spread=replace(market.issuer_spread, spread=.025)),
        replace(market, dividend_curve=_curve(market.asof, market.currency, "selected-dividend", .04)),
        replace(market, volatility=replace(market.volatility, volatility=.30)),
    ):
        value = price_convertible_bond(contract, bumped, time_steps=512)
        assert value.signed_npv != original.signed_npv
        expected = _ql_reference(contract, bumped, 512)[0] * 80.
        assert value.signed_npv == pytest.approx(expected, rel=1e-12, abs=1e-8)
        assert value.market.source_identity != original.market.source_identity
    assert price_convertible_bond(contract, market, time_steps=512) == original


def test_existing_native_dispatch_prices_early_convertible_without_new_api_branch():
    from ingot import (AnalyticsRequest, AnalyticsSelection, MarketConfiguration,
                       NativeConvertibleSettings, NativeEquityMarketSelection,
                       NativeProductMarketInputs, Portfolio, ValuationContext, run)

    base, market = _case("USD", clock="ACT/360", face=2500., holdings=-3., redemption=104.)
    start = date(2025, 7, 9)
    soft = ConvertibleSoftCall(BondExercise(date(2026, 10, 9), "Call", 107.), 1.1)
    contract = replace(base, exercise_style="American", conversion_dates=(start, base.exercise_date),
                       callability=(soft,))
    equity = NativeEquityMarketSelection(
        configuration_id="selected-equity", spot=market.spot, volatility_points=(market.volatility,),
        discount_curve_id=market.discount_curve.curve_id, dividend_curve_id=market.dividend_curve.curve_id,
        provenance="explicit equity source",
    )
    selected = NativeConvertibleSettings(
        configuration_id="selected-convertible", issuer_spread=market.issuer_spread,
        volatility_quote_id=market.volatility.quote_id, time_steps=768, provenance="explicit TF model",
    )
    request = AnalyticsRequest(
        context=ValuationContext(market.asof, contract.currency), portfolio=Portfolio((contract,)),
        market=MarketInputs(market.asof, (market.discount_curve, market.dividend_curve), {}, "typed synthetic"),
        market_configuration=MarketConfiguration("configured-book", {}, {}),
        product_market=NativeProductMarketInputs(equities=(equity,), convertibles=(selected,)),
        analytics=AnalyticsSelection(pricing=True, cashflows=True),
    )
    result = run(request)
    value = result.pricing.convertible_bonds[0]
    assert value.exercise_style == "American" and value.live_conversion_dates == (start, contract.exercise_date)
    assert value.live_callability[0].event == soft
    assert value.signed_npv == pytest.approx(_ql_reference(contract, market, 768)[0] * -75., abs=1e-8)
    assert result.pricing.npvs[contract.trade_id] == value.signed_npv
    assert value.market.discount_curve_id == market.discount_curve.curve_id
    assert not result.pricing.cashflows  # no promised coupon stream masquerades as realised conversion payments


@pytest.mark.parametrize("event", [
    BondExercise(date(2026, 4, 9), "Call", 90., price_type="Dirty"),
    BondExercise(date(2025, 11, 17), "Put", 120., price_type="Clean"),
])
def test_deep_otm_conversion_certain_redemption_limit_includes_coupon_and_accrual(event):
    # Independent discounted-cashflow limit: conversion is negligible and the
    # selected call/put is strictly optimal for the deterministic cash bond.
    base, market = _case(asof=date(2025, 4, 9), face=100., holdings=1.,
                         ratio_per100=.0001, credit_spread=.02)
    contract = replace(base, callability=(event,))
    redemption = event.price_per100
    if event.price_type == "Clean":
        accrual_start = max(c.accrual_start for c in base.coupon_schedule
                            if c.accrual_start <= event.exercise_date)
        redemption += 100. * .03 * (event.exercise_date - accrual_start).days / 365.
    discount = lambda day: exp(-.05 * (day - market.asof).days / 365.)
    expected = redemption * discount(event.exercise_date) + sum(
        coupon.signed_amount() * discount(coupon.payment_date)
        for coupon in base.coupon_schedule if market.asof < coupon.payment_date <= event.exercise_date)
    actual = price_convertible_bond(contract, market, time_steps=4096)
    assert actual.signed_npv == pytest.approx(expected, abs=.01)
    assert actual.live_callability[0].redemption.effective_dirty_price_per100 == pytest.approx(redemption)
