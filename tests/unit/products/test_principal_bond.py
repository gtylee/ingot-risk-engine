"""Principal cash-bond checks against native QL and an independent ledger."""
from dataclasses import replace
from datetime import date
from math import exp, fsum

import QuantLib as ql
import pytest

from ingot.products.bond import price_bond
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_terms import BondCouponLeg, BondRateStep, BondExCouponTerms, BondCreditTerms
from ingot.products.principal_schedule import PrincipalRepayment, PrincipalSchedule
from ingot.credit.curves import HazardRateNodes
from tests.unit.products.test_bond import (
    ASOF, ISSUE, END, FACE, contract, coupon_terms, market, qd, pd, ql_date, ql_flat,
)


def _independent_schedule(start, end, tenor="6M"):
    return ql.Schedule(qd(start), qd(end), ql.Period(tenor), ql.TARGET(),
                       ql.Following, ql.Following, ql.DateGeneration.Forward, False)


def _principal_from_native_dates(schedule, balances, lag=0):
    return PrincipalSchedule(balances[0], tuple(
        PrincipalRepayment(pd(day), pd(ql.TARGET().advance(day, lag, ql.Days, ql.Following)),
                           old - new)
        for day, old, new in zip(tuple(schedule)[1:], balances, (*balances[1:], 0.0))
        if old != new
    ))


def _assert_native(result, oracle, holding=1.0):
    assert result.signed_npv == pytest.approx(holding * oracle.NPV(), abs=1e-7)
    assert result.signed_settlement_value == pytest.approx(holding * oracle.settlementValue(), abs=1e-7)
    assert result.dirty_price_per100 == pytest.approx(oracle.dirtyPrice(), abs=1e-10)
    assert result.clean_price_per100 == pytest.approx(oracle.cleanPrice(), abs=1e-10)
    assert result.accrued_per100 == pytest.approx(oracle.accruedAmount(), abs=1e-10)
    assert result.outstanding_face_at_settlement == pytest.approx(oracle.notional(oracle.settlementDate()))
    assert fsum(row.signed_npv for row in result.cashflows) == pytest.approx(result.signed_npv, abs=1e-8)


def test_principal_ledger_distinguishes_effective_and_paid_balances_and_rejects_bad_rows():
    a, p, b, q = date(2025, 6, 1), date(2025, 6, 3), date(2026, 6, 1), date(2026, 6, 3)
    repayment = PrincipalRepayment(a, p, 300., 101.)
    ledger = PrincipalSchedule(1000., (repayment, PrincipalRepayment(b, q, 700.)))
    assert repayment.cash_amount == 303.
    assert ledger.coupon_balance(a) == 700.
    assert ledger.outstanding_balance(a) == 1000.
    assert ledger.outstanding_balance(p) == 700.
    assert ledger.coupon_balance(b) == ledger.outstanding_balance(q) == 0.
    with pytest.raises(ValueError, match="conserve"):
        PrincipalSchedule(1000., (repayment,))
    with pytest.raises(ValueError, match="conserve"):
        PrincipalSchedule(1000., (repayment, PrincipalRepayment(b,q,800.)))
    with pytest.raises(ValueError, match="strictly increasing"):
        PrincipalSchedule(600., (repayment, replace(repayment, effective_date=b)))
    with pytest.raises(ValueError, match="positive"):
        PrincipalRepayment(a,p,0.)
    with pytest.raises(ValueError, match="initial principal"):
        PrincipalSchedule(float("nan"), (repayment,))


@pytest.mark.parametrize("asof", [ASOF, date(2025,5,19), date(2026,5,20)])
def test_amortizing_stepped_fixed_exposure_cashflows_and_native_price(asof):
    schedule = _independent_schedule(ISSUE, END)
    balances = (FACE, 1_100_000., 900_000., 750_000., 500_000., 220_000.)
    rates = (.03, .03, .045, .045, .02, .02)
    principal = _principal_from_native_dates(schedule, balances, lag=2)
    steps = (BondRateStep(pd(schedule[2]), rates[2]), BondRateStep(pd(schedule[4]), rates[4]))
    terms = coupon_terms(payment_lag=2)
    spec = contract(coupon_terms=None, coupon_legs=(BondCouponLeg(terms, steps),),
                    principal_schedule=principal, holdings=-2.0)
    priced = price_bond(spec, market(asof))
    with ql_date(asof):
        leg = ql.FixedRateLeg(schedule, ql.ActualActual(ql.ActualActual.ISDA), list(balances),
                              list(rates), paymentCalendar=ql.TARGET(), paymentLag=2)
        native = ql.Bond(2, ql.TARGET(), qd(ISSUE), leg)
        native.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof, .021)))
        _assert_native(priced, native, -2.0)
        expected = [(pd(cf.date()), -2 * cf.amount()) for cf in native.cashflows() if pd(cf.date()) > asof]
        assert [r.payment_date for r in priced.cashflows] == [d for d,_ in expected]
        assert [r.signed_amount for r in priced.cashflows] == pytest.approx([a for _,a in expected], abs=1e-8)
    # Direct hand ledger: full cash principal conserved on an initial mark.
    if asof == ASOF:
        assert fsum(row.signed_amount for row in priced.cashflows
                    if row.flow_type in {"AmortizingPayment", "Redemption"}) == -2 * FACE
        cash = dict((pd(day), balance * rate * ql.ActualActual(ql.ActualActual.ISDA).yearFraction(start,day))
                    for start,day,balance,rate in zip(tuple(schedule),tuple(schedule)[1:],balances,rates))
        interest = [r for r in priced.cashflows if r.flow_type == "Interest"]
        assert [r.signed_amount for r in interest] == pytest.approx([-2 * v for v in cash.values()], abs=1e-8)


def test_fixed_then_amortizing_floating_and_per_index_projection_roles():
    # Native ORE joins contiguous fixed and floating coupon legs before QL
    # infers notional reductions; fixed and floating rates are independent.
    asof = date(2025,6,1)
    cut = date(2025,11,18)
    fixed_schedule = _independent_schedule(ISSUE, cut)
    floating_schedule = _independent_schedule(cut, END)
    fixed_balances = (FACE, 1_100_000.)
    float_balances = (900_000., 700_000., 500_000., 300_000.)
    all_balances = fixed_balances + float_balances
    dates = tuple(fixed_schedule)[1:] + tuple(floating_schedule)[1:]
    principal = PrincipalSchedule(FACE, tuple(
        PrincipalRepayment(pd(d), pd(d), n - m)
        for d,n,m in zip(dates, all_balances, (*all_balances[1:], 0.))))
    fixed = BondCouponLeg(coupon_terms(end=cut))
    floating = BondCouponLeg(coupon_terms(start=cut, notional=float_balances[0],
        fixed_rate=None, index_name="EUR-EURIBOR-6M", spread=.004),
        (BondRateStep(pd(floating_schedule[2]), .007),))
    spec = contract(coupon_terms=None, coupon_legs=(fixed,floating), principal_schedule=principal)
    inputs = market(asof)
    priced = price_bond(spec, inputs, projection_curve_ids={"EUR-EURIBOR-6M":"forecast"})
    with ql_date(asof):
        index = ql.Euribor6M(ql_flat(asof,.046))
        first = ql.FixedRateLeg(fixed_schedule, ql.ActualActual(ql.ActualActual.ISDA),
                                list(fixed_balances), [.03])
        second = ql.IborLeg(list(float_balances), floating_schedule, index,
                            ql.ActualActual(ql.ActualActual.ISDA), spreads=[.004,.004,.007,.007])
        oracle = ql.Bond(2, ql.TARGET(), qd(ISSUE), tuple(first)+tuple(second))
        ql.setCouponPricer(oracle.cashflows(), ql.BlackIborCouponPricer())
        oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.021)))
        _assert_native(priced, oracle)
    assert priced.projection_curve_identities[0][0] == "EUR-EURIBOR-6M"
    assert priced.projection_curve_identity == priced.projection_curve_identities[0][1]
    assert priced.outstanding_face_at_settlement == fixed_balances[1]
    with pytest.raises(ValueError,match="every index"):
        price_bond(spec,inputs,projection_curve_ids={"EUR-EURIBOR-3M":"forecast"})
    with pytest.raises(ValueError,match="choose one"):
        price_bond(spec,inputs,projection_curve_id="forecast",
                   projection_curve_ids={"EUR-EURIBOR-6M":"forecast"})


@pytest.mark.parametrize("asof", [date(2025,5,9), date(2025,5,12), date(2025,5,14)])
def test_ex_coupon_accrual_and_entitlement_matches_quantlib(asof):
    schedule = _independent_schedule(ISSUE, END)
    spec = contract(ex_coupon_terms=BondExCouponTerms("5D","TARGET","F"))
    priced = price_bond(spec, market(asof))
    with ql_date(asof):
        leg = ql.FixedRateLeg(schedule, ql.ActualActual(ql.ActualActual.ISDA), [FACE], [.03],
                             exCouponPeriod=ql.Period("5D"), exCouponCalendar=ql.TARGET(),
                             exCouponConvention=ql.Following)
        oracle = ql.Bond(2, ql.TARGET(), qd(ISSUE), leg)
        oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.021)))
        _assert_native(priced, oracle)
        coupon = ql.as_coupon(oracle.cashflows()[0])
        assert priced.cashflows[0].ex_coupon_date == pd(coupon.exCouponDate())
        assert priced.cashflows[0].excluded_ex_coupon_at_asof == (coupon.exCouponDate() <= qd(asof))
        assert priced.cashflows[0].excluded_ex_coupon_at_settlement == (coupon.exCouponDate() <= oracle.settlementDate())
        if (coupon.exCouponDate() <= oracle.settlementDate()):
            assert priced.accrued_per100 < 0


def test_amortizing_credit_recovery_uses_outstanding_coupon_notional_and_hand_pv():
    schedule = _independent_schedule(ISSUE, END)
    balances = (FACE, 1_100_000., 900_000., 700_000., 500_000., 300_000.)
    principal = _principal_from_native_dates(schedule, balances)
    spec = contract(principal_schedule=principal, credit_curve_id="credit")
    hazard = .04
    recovery = .35
    curve = HazardRateNodes("credit", ASOF, "ACT/365F", (ASOF,date(2040,1,1)),
                            (hazard,hazard), "flat_hazard", "hand")
    priced = price_bond(spec, market(), credit=BondCreditTerms("credit",curve,recovery))
    total = []
    for start,end,face in zip(tuple(schedule),tuple(schedule)[1:],balances):
        d0, d1 = max(ASOF,pd(start)), pd(end)
        t0, t1 = (d0-ASOF).days/365, (d1-ASOF).days/365
        mid = (d0-ASOF).days + (d1-d0).days//2
        total.append(face*recovery*(exp(-hazard*t0)-exp(-hazard*t1))*exp(-.021*mid/365))
    assert priced.signed_recovery_npv == pytest.approx(fsum(total),abs=1e-8)


def test_bond_schedule_fails_closed_on_inconsistent_loan_geometry():
    schedule = _independent_schedule(ISSUE, END)
    ledger = _principal_from_native_dates(schedule,(FACE,FACE,FACE,FACE,FACE,1_000_000.))
    wrong_date = replace(ledger.repayments[0], effective_date=date(2026,11,19))
    with pytest.raises(ValueError,match="reductions must match"):
        compile_bond_cashflows(contract(principal_schedule=PrincipalSchedule(
            FACE,(wrong_date,*ledger.repayments[1:]))))
    with pytest.raises(ValueError,match="rate steps.*align"):
        compile_bond_cashflows(contract(coupon_terms=None,coupon_legs=(
            BondCouponLeg(coupon_terms(),(BondRateStep(date(2025,1,2),.04),)),)))
    with pytest.raises(ValueError,match="contiguous"):
        contract(coupon_terms=None,coupon_legs=(
            BondCouponLeg(coupon_terms(end=date(2025,11,18))),
            BondCouponLeg(coupon_terms(start=date(2025,11,19)))))
    with pytest.raises(ValueError,match="ex-coupon risky"):
        contract(credit_curve_id="credit",ex_coupon_terms=BondExCouponTerms("5D","TARGET","F"))
    with pytest.raises(ValueError,match="owns each redemption"):
        contract(principal_schedule=ledger,redemption_per100=102.)


def test_two_floating_indexes_in_usd_have_independent_projection_terms():
    from tests.unit.products.test_bond import flat
    from ingot.market.native_inputs import MarketInputs
    asof, issue, middle, maturity = date(2024,12,2), date(2025,1,2), date(2026,1,2), date(2028,1,2)
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    def schedule(a,b,tenor):
        return ql.Schedule(qd(a),qd(b),ql.Period(tenor),calendar,
                           ql.Following,ql.Following,ql.DateGeneration.Forward,False)
    def terms(a,b,tenor,index,spread):
        return coupon_terms(start=a,end=b,tenor=tenor,calendar="US",payment_calendar="US",
                            coupon_day_count="ACT/360",fixed_rate=None,index_name=index,
                            spread=spread)
    first = BondCouponLeg(terms(issue,middle,"3M","USD-LIBOR-3M",.002))
    second = BondCouponLeg(terms(middle,maturity,"6M","USD-LIBOR-6M",.006))
    spec = contract(currency="USD",issue_date=issue,maturity_date=maturity,
                    settlement_calendar="US",coupon_terms=None,coupon_legs=(first,second))
    inputs = MarketInputs(asof,(
        flat(asof,"reference","USD",.022),flat(asof,"forecast-3m","USD",.031),
        flat(asof,"forecast-6m","USD",.051)),{},"two independent curves")
    mapping = {"USD-LIBOR-3M":"forecast-3m","USD-LIBOR-6M":"forecast-6m"}
    actual = price_bond(spec,inputs,projection_curve_ids=mapping)
    with ql_date(asof):
        i3=ql.USDLibor(ql.Period("3M"),ql_flat(asof,.031))
        i6=ql.USDLibor(ql.Period("6M"),ql_flat(asof,.051))
        l3=ql.IborLeg([FACE],schedule(issue,middle,"3M"),i3,ql.Actual360(),spreads=[.002])
        l6=ql.IborLeg([FACE],schedule(middle,maturity,"6M"),i6,ql.Actual360(),spreads=[.006])
        oracle=ql.Bond(2,calendar,qd(issue),tuple(l3)+tuple(l6))
        ql.setCouponPricer(oracle.cashflows(),ql.BlackIborCouponPricer())
        oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.022)))
        _assert_native(actual,oracle)
    assert actual.projection_curve_identity is None
    assert len({identity for _, identity in actual.projection_curve_identities}) == 2
    assert dict(actual.projection_curve_identities).keys() == mapping.keys()
    with pytest.raises(ValueError,match="exactly one"):
        price_bond(spec,inputs,projection_curve_id="forecast-3m")
    shifted = price_bond(spec,inputs,projection_curve_ids={
        "USD-LIBOR-3M":"forecast-6m","USD-LIBOR-6M":"forecast-6m"})
    assert shifted.signed_npv != actual.signed_npv


def test_floating_ex_coupon_negative_accrual_reuses_historical_full_rate():
    asof = date(2025,5,14)
    schedule = _independent_schedule(ISSUE,END)
    spec = contract(coupon_terms=coupon_terms(fixed_rate=None,index_name="EUR-EURIBOR-6M",
                                              spread=.004),
                    ex_coupon_terms=BondExCouponTerms("5D","TARGET","F"))
    with ql_date(asof):
        index=ql.Euribor6M(ql_flat(asof,.046))
        fixing=index.fixingDate(qd(ISSUE))
        inputs=market(asof,fixings={("EUR-EURIBOR-6M",pd(fixing)):.031})
        actual=price_bond(spec,inputs,projection_curve_id="forecast")
        index.addFixing(fixing,.031)
        try:
            leg=ql.IborLeg([FACE],schedule,index,ql.ActualActual(ql.ActualActual.ISDA),spreads=[.004],
                           exCouponPeriod=ql.Period("5D"),exCouponCalendar=ql.TARGET(),
                           exCouponConvention=ql.Following)
            oracle=ql.Bond(2,ql.TARGET(),qd(ISSUE),leg)
            ql.setCouponPricer(oracle.cashflows(),ql.BlackIborCouponPricer())
            oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.021)))
            _assert_native(actual,oracle)
        finally:
            index.clearFixings()
    assert actual.cashflows[0].fixing_source == "global"
    assert actual.cashflows[0].excluded_ex_coupon_at_asof
    assert actual.cashflows[0].signed_npv == 0.
    assert actual.accrued_per100 < 0.


def test_precompiled_geometry_binds_schedule_and_reuses_identical_evaluator():
    from ingot.cashflows.ore_swap import PreparedSwapLegGeometry, SwapLegInput, evaluate_ore_swap_leg
    original = coupon_terms()
    geometry = PreparedSwapLegGeometry(original)
    changed = replace(original,notional=123_456.,fixed_rate=.012)
    spec = SwapLegInput("fixed",1,"EUR",changed)
    source = market().curves[0].resolve(ASOF)
    kwargs = dict(asof=ASOF,global_fixings={},discount_curve=source,projection_curves={},
                  today_fixing="projected",coupon_numbers=(4,1,3),
                  use_at_par_coupons_curves=True,use_at_par_coupons_trades=True)
    fresh = evaluate_ore_swap_leg(spec,**kwargs)
    reused = evaluate_ore_swap_leg(spec,**kwargs,prepared_geometry=geometry)
    assert reused == fresh
    assert tuple(row.coupon_number for row in reused) == (1,3,4)
    for wrong in (replace(changed,end=date(2028,1,18)),
                  replace(changed,payment_lag=2),replace(changed,payer=True),
                  replace(changed,coupon_day_count="ACT/360")):
        with pytest.raises(ValueError,match="does not match"):
            evaluate_ore_swap_leg(SwapLegInput("fixed",1,"EUR",wrong),
                                  **kwargs,prepared_geometry=geometry)


def test_explicit_redemption_premia_are_not_face_balance_changes():
    schedule = _independent_schedule(ISSUE,END)
    first = pd(schedule[1])
    last = pd(schedule[-1])
    ledger = PrincipalSchedule(FACE,(
        PrincipalRepayment(first,first,250_000.,102.),
        PrincipalRepayment(last,last,1_000_000.,98.)))
    priced = price_bond(contract(principal_schedule=ledger),market())
    reductions = [row for row in priced.cashflows if row.flow_type in {"AmortizingPayment","Redemption"}]
    assert [row.signed_amount for row in reductions] == [255000.,980000.]
    assert ledger.coupon_balance(first) == 1_000_000.
    for row in reductions:
        assert row.signed_npv == pytest.approx(row.signed_amount*exp(-.021*(row.payment_date-ASOF).days/365.))
