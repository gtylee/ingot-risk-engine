"""Callable fixed bonds: independent QL oracle and embedded exercise algebra."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from math import exp, fsum

import QuantLib as ql
import pytest

from ingot.cashflows.schedules import ScheduleTerms
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.bond import BondContract, price_bond
from ingot.products.callable_bond import (
    BondExercise, CallableBondContract, G2CallableModel, HullWhiteCallableModel,
    price_callable_bond,
)

ASOF = date(2025, 4, 9)
ISSUE = date(2024, 11, 18)
END = date(2027, 11, 18)
FACE = 1_250_000.0


def qd(day):
    return ql.Date(day.day, day.month, day.year)


@contextmanager
def ql_date(asof):
    settings = ql.Settings.instance()
    original, include, today = (settings.evaluationDate, settings.includeReferenceDateEvents,
                                settings.includeTodaysCashFlows)
    try:
        settings.evaluationDate = qd(asof)
        settings.includeReferenceDateEvents = False
        settings.includeTodaysCashFlows = False
        yield
    finally:
        settings.evaluationDate = original
        settings.includeReferenceDateEvents = include
        settings.includeTodaysCashFlows = today


def ql_flat(asof, rate):
    return ql.YieldTermStructureHandle(ql.FlatForward(qd(asof), rate, ql.Actual365Fixed()))


def market(asof=ASOF, rate=.021, currency="EUR"):
    end = asof + timedelta(days=365 * 15)
    return MarketInputs(asof, tuple(DatedCurve(name, currency, ((asof, 1.0),
        (end, exp(-value * 15)))) for name, value in (("reference", rate), ("income", rate+.01))),
        {}, "independent callable market")


def coupon_terms(**changes):
    return ScheduleTerms(**(dict(start=ISSUE, end=END, tenor="6M", calendar="TARGET",
        convention="F", term_convention="F", rule="Forward", end_of_month=False,
        payment_lag=0, payment_calendar="TARGET", payment_convention="F",
        coupon_day_count="ACT/ACT", notional=FACE, payer=False, fixed_rate=.03) | changes))


def contract(**changes):
    return BondContract(**(dict(trade_id="position", security_id="security", currency="EUR",
        issue_date=ISSUE, maturity_date=END, settlement_days=2, settlement_calendar="TARGET",
        face_amount=FACE, holdings=1.0, reference_curve_id="reference",
        coupon_terms=coupon_terms()) | changes))


EVENT = date(2026, 5, 18)
MODEL = HullWhiteCallableModel(.03, .01, 400)
G2_MODEL = G2CallableModel(.03, .01, .07, .008, -.35, 120)


def callable_contract(*events, bond=None, **changes):
    return CallableBondContract(bond or contract(), events, **changes)


def independent_ql(spec, model, rate, *, asof=ASOF, source_curve=None):
    """Build a distinct QL instrument directly from contractual source terms."""
    terms = spec.bond.coupon_terms
    with ql_date(asof):
        schedule = ql.Schedule(qd(terms.start), qd(terms.end), ql.Period(terms.tenor),
            ql.TARGET(), ql.Following, ql.Following, ql.DateGeneration.Forward, False,
            qd(terms.first_date) if terms.first_date else ql.Date())
        call_schedule = ql.CallabilitySchedule()
        for event in spec.exercises:
            # This oracle is used for source quotes directly representable by
            # QL; fee and accrual transformations receive other analytic tests.
            assert event.include_accrual and event.fee_per100 == 0
            quote = ql.BondPrice(event.price_per100,
                ql.BondPrice.Clean if event.price_type == "Clean" else ql.BondPrice.Dirty)
            call_schedule.append(ql.Callability(quote,
                ql.Callability.Call if event.exercise_type == "Call" else ql.Callability.Put,
                qd(event.exercise_date)))
        source = spec.bond
        instrument = ql.CallableFixedRateBond(source.settlement_days, source.face_amount,
            schedule, [terms.fixed_rate], ql.ActualActual(ql.ActualActual.ISDA), ql.Following,
            source.redemption_per100, qd(source.issue_date), call_schedule)
        # Reconstruct exact supplied curve interpolation independently.
        # G2's numerical instantaneous-forward stencil is sensitive to
        # sub-ULP differences between FlatForward and log-linear discount
        # knots, even for an economically flat two-node source.
        handle = ql_flat(asof, rate)
        if source_curve is not None:
            handle = ql.YieldTermStructureHandle(ql.DiscountCurve(
                [qd(day) for day, _ in source_curve.knots],
                [df for _, df in source_curve.knots], ql.Actual365Fixed()))
        if isinstance(model, HullWhiteCallableModel):
            model_ql = ql.HullWhite(handle, model.mean_reversion, model.volatility)
        else:
            model_ql = ql.G2(handle, model.mean_reversion_a, model.volatility_a,
                              model.mean_reversion_b, model.volatility_b, model.correlation)
        instrument.setPricingEngine(ql.TreeCallableFixedRateBondEngine(model_ql, model.time_steps))
        return (instrument.NPV(), instrument.settlementValue(), instrument.cleanPrice(),
                instrument.dirtyPrice(), instrument.accruedAmount())


def test_g2_callable_tree_matches_independent_quantlib_and_returns_monetary_npv():
    bond = contract(holdings=1.75, redemption_per100=101.25)
    spec = callable_contract(BondExercise(EVENT, "Call", 100), bond=bond)
    inputs = market(rate=.021)
    result = price_callable_bond(spec, inputs, G2_MODEL)
    oracle = independent_ql(spec, G2_MODEL, .021, source_curve=inputs.curves[0])
    assert result.signed_npv == pytest.approx(1.75 * oracle[0], abs=1e-7)
    assert result.signed_settlement_value == pytest.approx(1.75 * oracle[1], abs=1e-7)
    assert result.clean_price_per100 == pytest.approx(oracle[2], abs=1e-10)
    assert result.dirty_price_per100 == pytest.approx(oracle[3], abs=1e-10)
    assert result.model == G2_MODEL
    assert result.valuation_method == "quantlib_g2_2f_tree"
    assert result.signed_npv == pytest.approx(
        result.signed_stripped_bond_npv + result.signed_embedded_option_npv, abs=1e-7)


@pytest.mark.parametrize("change,match", [
    ({"mean_reversion_a": 0.0}, "G2 factor-a mean reversion"),
    ({"volatility_b": -0.1}, "G2 factor-b volatility"),
    ({"correlation": 1.01}, "G2 factor correlation"),
    ({"time_steps": 0}, "positive integer callable tree time steps"),
])
def test_g2_model_parameters_are_validated(change, match):
    with pytest.raises(ValueError, match=match):
        G2CallableModel(**(dict(mean_reversion_a=.03, volatility_a=.01,
                                mean_reversion_b=.07, volatility_b=.008,
                                correlation=-.35, time_steps=120) | change))


def test_call_put_mixed_ql_tree_nonpar_redemption_stub_and_short_holding():
    bond = contract(coupon_terms=coupon_terms(first_date=date(2025, 2, 18)),
                    holdings=-2.5, redemption_per100=103.25)
    spec = callable_contract(BondExercise(date(2026, 2, 18), "Put", 99, "Clean"),
        BondExercise(date(2026, 8, 18), "Call", 101.2, "Dirty"), bond=bond)
    result = price_callable_bond(spec, market(rate=-.005), MODEL)
    oracle = independent_ql(spec, MODEL, -.005)
    assert result.signed_npv == pytest.approx(-2.5 * oracle[0], abs=1e-7)
    assert result.signed_settlement_value == pytest.approx(-2.5 * oracle[1], abs=1e-7)
    assert result.clean_price_per100 == pytest.approx(oracle[2], abs=1e-10)
    assert result.dirty_price_per100 == pytest.approx(oracle[3], abs=1e-10)
    assert result.accrued_per100 == pytest.approx(oracle[4], abs=1e-10)
    assert result.valuation_method == "quantlib_hull_white_1f_tree"
    assert result.model == MODEL
    assert result.signed_npv == pytest.approx(result.signed_stripped_bond_npv + result.signed_embedded_option_npv)
    zero = price_callable_bond(replace(spec, bond=replace(bond, holdings=0)), market(rate=-.005), MODEL)
    assert zero.signed_npv == zero.signed_settlement_value == zero.signed_embedded_option_npv == 0
    assert zero.clean_price_per100 == result.clean_price_per100


def test_issuer_call_and_holder_put_bounds_and_exact_no_call_reduction():
    bond = contract()
    inputs = market()
    vanilla = price_bond(bond, inputs)
    no_calls = price_callable_bond(callable_contract(bond=bond), inputs, MODEL)
    callable_result = price_callable_bond(callable_contract(BondExercise(EVENT, "Call", 100), bond=bond), inputs, MODEL)
    putable_result = price_callable_bond(callable_contract(BondExercise(EVENT, "Put", 104), bond=bond), inputs, MODEL)
    assert no_calls.signed_npv == vanilla.signed_npv
    assert no_calls.signed_settlement_value == vanilla.signed_settlement_value
    assert no_calls.clean_price_per100 == vanilla.clean_price_per100
    assert no_calls.valuation_method == "ordinary_bond_no_live_exercise"
    assert no_calls.signed_embedded_option_npv == 0
    assert callable_result.signed_npv < vanilla.signed_npv < putable_result.signed_npv
    assert callable_result.signed_embedded_option_npv < 0 < putable_result.signed_embedded_option_npv


def test_certain_call_pays_full_face_quote_and_coupon_once_with_fee():
    bond = contract(holdings=3)
    inputs = market()
    # Deep issuer call with negligible (but nonzero) rate volatility.
    event = BondExercise(EVENT, "Call", 85, fee_per100=2.5,
                         notice_date=EVENT, settlement_date=EVENT)
    result = price_callable_bond(callable_contract(event, bond=bond), inputs,
                                 HullWhiteCallableModel(.03, .0001, 200))
    stripped = price_bond(bond, inputs)
    expected = fsum(flow.signed_npv for flow in stripped.cashflows
                    if flow.flow_type != "Redemption" and flow.payment_date <= EVENT)
    expected += bond.holdings * FACE * .875 * ql_flat(ASOF, .021).discount(qd(EVENT))
    assert result.signed_npv == pytest.approx(expected, abs=1e-7)
    resolved = result.live_exercises[0]
    assert resolved.coupon_paid_separately is True
    assert resolved.accrued_per100 == 0
    assert resolved.redemption_amount == FACE * .875


def test_midperiod_clean_dirty_include_accrual_fee_and_penalty_identity():
    event_date = date(2026, 3, 18)
    clean = BondExercise(event_date, "Call", 98.0, "Clean", True, fee_per100=.6)
    clean_result = price_callable_bond(callable_contract(clean), market(), MODEL)
    resolved = clean_result.live_exercises[0]
    assert not resolved.coupon_paid_separately
    assert resolved.accrued_per100 > 0
    assert resolved.effective_dirty_price_per100 == pytest.approx(98.6 + resolved.accrued_per100)
    equivalent = BondExercise(event_date, "Call", resolved.effective_dirty_price_per100, "Dirty")
    direct_dirty = price_callable_bond(callable_contract(equivalent), market(), MODEL)
    assert direct_dirty.signed_npv == pytest.approx(clean_result.signed_npv, abs=1e-8)
    no_accrual = replace(clean, include_accrual=False, fee_per100=-.25)
    excluded = price_callable_bond(callable_contract(no_accrual), market(), MODEL)
    assert excluded.live_exercises[0].effective_dirty_price_per100 == pytest.approx(97.75)
    dirty_excluded = replace(no_accrual, price_type="Dirty",
                             price_per100=98 + resolved.accrued_per100)
    assert price_callable_bond(callable_contract(dirty_excluded), market(), MODEL).signed_npv == pytest.approx(
        excluded.signed_npv, abs=1e-8)
    assert excluded.signed_npv < clean_result.signed_npv


def test_lattice_convergence_on_mandatory_date_grid():
    spec = callable_contract(BondExercise(EVENT, "Call", 100))
    coarse = price_callable_bond(spec, market(), replace(MODEL, time_steps=200))
    medium = price_callable_bond(spec, market(), MODEL)
    fine = price_callable_bond(spec, market(), replace(MODEL, time_steps=800))
    # A tree's convergence need not be monotone at the exercise boundary.
    assert abs(coarse.dirty_price_per100 - fine.dirty_price_per100) < .002
    assert abs(medium.dirty_price_per100 - fine.dirty_price_per100) < .001


def test_separate_income_and_pre_settlement_coupon_preserve_monetary_npv():
    asof = date(2025, 5, 16)  # next coupon Mon May 19, spot settlement Tue May 20
    spec = callable_contract(BondExercise(EVENT, "Call", 100),
                             bond=contract(income_curve_id="income"))
    inputs = market(asof=asof, rate=.025)
    result = price_callable_bond(spec, inputs, MODEL, security_spread=.007, spread_on_income_curve=False)
    vanilla = price_bond(spec.bond, inputs, security_spread=.007, spread_on_income_curve=False)
    ql_oracle = independent_ql(spec, MODEL, .032, asof=asof)
    before = fsum(row.signed_npv for row in vanilla.cashflows if row.before_settlement)
    assert before > 0
    assert result.signed_npv == pytest.approx(ql_oracle[0] + before, abs=1e-7)
    expected_settlement = ql_oracle[0] / ql_flat(asof, .035).discount(qd(result.settlement_date))
    assert result.signed_settlement_value == pytest.approx(expected_settlement, abs=1e-7)
    assert result.income_curve_identity != result.reference_curve_identity


def test_explicit_past_exercise_status_and_no_live_event_value():
    past = BondExercise(date(2025, 2, 18), "Call", 100)
    with pytest.raises(ValueError, match="past exercises were not taken"):
        price_callable_bond(callable_contract(past), market(), MODEL)
    stale = callable_contract(past, past_exercises_not_taken=True)
    resolved = price_callable_bond(stale, market(), MODEL)
    assert resolved.signed_npv == price_bond(stale.bond, market()).signed_npv
    assert resolved.acknowledged_past_exercises == (past,)
    assert not resolved.live_exercises


def test_call_on_before_settlement_and_quantlib_snapping_fail_closed():
    with pytest.raises(ValueError, match="on or before bond settlement"):
        price_callable_bond(callable_contract(BondExercise(date(2025, 4, 10), "Call", 100)), market(), MODEL)
    with pytest.raises(ValueError, match="pre-coupon snapping"):
        price_callable_bond(callable_contract(BondExercise(date(2026, 5, 15), "Call", 100)), market(), MODEL)
    with pytest.raises(ValueError, match="nonnegative"):
        price_callable_bond(callable_contract(BondExercise(EVENT, "Call", 100, fee_per100=-101)), market(), MODEL)


@pytest.mark.parametrize("change,match", [
    ({"conditional": True}, "unconditional Bermudan"),
    ({"exercise_style": "American"}, "unconditional Bermudan"),
    ({"principal_fraction": .7}, "partial principal"),
    ({"notice_date": date(2026, 5, 1)}, "advance notice"),
    ({"settlement_date": date(2026, 5, 20)}, "deferred settlement"),
    ({"settlement_type": "Cash"}, "principal redemption"),
])
def test_unrepresentable_exercise_legal_terms_rejected(change, match):
    with pytest.raises(ValueError, match=match):
        BondExercise(EVENT, "Call", 100, **change)


def test_unsupported_coupon_and_credit_market_and_duplicate_events():
    event = BondExercise(EVENT, "Call", 100)
    with pytest.raises(ValueError, match="credit-risky callable"):
        callable_contract(event, bond=contract(credit_curve_id="issuer"))
    with pytest.raises(ValueError, match="only fixed-rate coupon bonds"):
        callable_contract(event, bond=contract(coupon_terms=None))
    with pytest.raises(ValueError, match="multiple call/put"):
        callable_contract(event, replace(event, exercise_type="Put"))
    with pytest.raises(ValueError, match="precedes? contractual bond maturity|precede contractual bond maturity"):
        callable_contract(replace(event, exercise_date=END))
    with pytest.raises(ValueError, match="one calendar and zero coupon payment lag"):
        price_callable_bond(callable_contract(event, bond=contract(coupon_terms=coupon_terms(payment_lag=1))),
                            market(), MODEL)
    with pytest.raises(ValueError, match="wrong currency"):
        price_callable_bond(callable_contract(event), market(currency="GBP"), MODEL)


def test_quantlib_state_restored_on_success_and_invalid_event():
    settings = ql.Settings.instance()
    original_date, original_ref = settings.evaluationDate, settings.includeReferenceDateEvents
    original_today = settings.includeTodaysCashFlows
    try:
        marker = ql.Date(17, 1, 2001)
        settings.evaluationDate = marker
        settings.includeReferenceDateEvents = True
        settings.includeTodaysCashFlows = True
        price_callable_bond(callable_contract(BondExercise(EVENT, "Call", 100)), market(), MODEL)
        assert settings.evaluationDate == marker and settings.includeReferenceDateEvents
        assert settings.includeTodaysCashFlows is True
        with pytest.raises(ValueError, match="pre-coupon snapping"):
            price_callable_bond(callable_contract(BondExercise(date(2026, 5, 15), "Call", 100)), market(), MODEL)
        assert settings.evaluationDate == marker and settings.includeReferenceDateEvents
        assert settings.includeTodaysCashFlows is True
    finally:
        settings.evaluationDate = original_date
        settings.includeReferenceDateEvents = original_ref
        settings.includeTodaysCashFlows = original_today


def test_alternate_currency_and_curve_ids_are_configured_not_inferred():
    asof, start, end = date(2025, 4, 9), date(2024, 11, 18), date(2027, 11, 18)
    bond = contract(currency="GBP", settlement_calendar="UK", reference_curve_id="issuer-yield-9",
        coupon_terms=coupon_terms(calendar="UK", payment_calendar="UK", coupon_day_count="ACT/365F"))
    initial = market(asof=asof, currency="GBP")
    inputs = MarketInputs(asof, (replace(initial.curves[0], curve_id=bond.reference_curve_id),),
                          {}, "alternate market roles")
    event = BondExercise(EVENT, "Call", 99.5)
    got = price_callable_bond(callable_contract(event, bond=bond), inputs, MODEL)
    with ql_date(asof):
        dates = ql.Schedule(qd(start), qd(end), ql.Period("6M"), ql.UnitedKingdom(),
            ql.Following, ql.Following, ql.DateGeneration.Forward, False)
        rights = ql.CallabilitySchedule()
        rights.append(ql.Callability(ql.BondPrice(99.5, ql.BondPrice.Clean), ql.Callability.Call, qd(EVENT)))
        reference = ql.CallableFixedRateBond(2, FACE, dates, [.03], ql.Actual365Fixed(),
            ql.Following, 100, qd(start), rights)
        reference.setPricingEngine(ql.TreeCallableFixedRateBondEngine(
            ql.HullWhite(ql_flat(asof, .021), MODEL.mean_reversion, MODEL.volatility), MODEL.time_steps))
        assert got.signed_npv == pytest.approx(reference.NPV(), abs=1e-7)
        assert got.clean_price_per100 == pytest.approx(reference.cleanPrice(), abs=1e-10)
    assert got.currency == "GBP"
