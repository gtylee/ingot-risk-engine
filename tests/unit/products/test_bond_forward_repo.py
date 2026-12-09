"""Independent native QuantLib cashflow and hand pricing references.

The native ORE ForwardBond engine chooses maturity for forward valuation
and bond spot settlement for accrual/discount. Its repo discounting engine
adds only the remaining financing payments and optional security asset.
These tests construct the QL cashflows independently from INGOT.
"""
from dataclasses import replace
from datetime import date, timedelta
from math import fsum

import QuantLib as ql
import pytest

from ingot.products.bond_forward import price_bond_forward
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo import price_bond_repo
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.products.bond_terms import BondExCouponTerms
from ingot.products.principal_schedule import PrincipalRepayment, PrincipalSchedule
from tests.unit.products.test_bond import (
    ASOF, FACE, ISSUE, END, contract, coupon_terms, flat, market, qd, pd, ql_date, ql_flat,
)


def inputs(asof=ASOF, currency="EUR", fixings=None):
    m = market(asof=asof, currency=currency, fixings=fixings)
    return replace(m, curves=(*m.curves, flat(asof, "forward-discount", currency, -.005)))


def forward(bond=None, **changes):
    return BondForwardContract(**(dict(
        trade_id="forward", bond=bond or contract(income_curve_id="income", holdings=2.5),
        forward_maturity=date(2025, 11, 18), settlement_type="Physical",
        strike=102.1, strike_unit="per100", price_basis="clean",
        long_in_forward=True, discount_curve_id="forward-discount",
    ) | changes))


def native_fixed(bond, rate=.021):
    schedule = ql.Schedule(qd(ISSUE), qd(END), ql.Period("6M"), ql.TARGET(),
                           ql.Following, ql.Following, ql.DateGeneration.Forward, False)
    if bond.principal_schedule is None:
        result = ql.FixedRateBond(bond.settlement_days, FACE, schedule, [.03],
                                  ql.ActualActual(ql.ActualActual.ISDA), ql.Following,
                                  bond.redemption_per100, qd(ISSUE), ql.TARGET())
    else:
        balances = [bond.principal_schedule.coupon_balance(pd(d)) for d in list(schedule)[:-1]]
        leg = ql.FixedRateLeg(schedule, ql.ActualActual(ql.ActualActual.ISDA), balances, [.03])
        result = ql.Bond(bond.settlement_days, ql.TARGET(), qd(ISSUE), leg)
    result.setPricingEngine(ql.DiscountingBondEngine(ql_flat(ASOF, rate)))
    return result


@pytest.mark.parametrize("physical", [True, False])
@pytest.mark.parametrize("price_basis", ["clean", "dirty"])
@pytest.mark.parametrize("long", [True, False])
def test_forward_reference_income_and_payoff_discount_are_distinct(physical, price_basis, long):
    spec = forward(settlement_type="Physical" if physical else "Cash",
        cash_settlement_date=None if physical else date(2025,11,25),
        price_basis=price_basis, long_in_forward=long,
        compensation_amount=4000., compensation_date=date(2025,7,7))
    got = price_bond_forward(contract=spec, market=inputs(), security_spread=.004)
    with ql_date(ASOF):
        bond = native_fixed(spec.bond, rate=.025)
        maturity = qd(spec.forward_maturity)
        settle = bond.settlementDate(maturity)
        qty = spec.bond.holdings
        ref = ql_flat(ASOF,.025)
        income = ql_flat(ASOF,.031)
        discount = ql_flat(ASOF,-.005)
        carried = fsum(cf.amount()*ref.discount(cf.date()) for cf in bond.cashflows()
                       if qd(ASOF) < cf.date() <= maturity)*qty
        delivered = fsum(cf.amount()*ref.discount(cf.date()) for cf in bond.cashflows()
                         if cf.date() > maturity)*qty
        fwd = delivered / income.discount(maturity)
        accrued = bond.accruedAmount(settle)*bond.notional(settle)*qty/100
        strike = bond.notional(settle)*qty*spec.strike/100 + (accrued if price_basis=="clean" else 0)
        payoff_day = settle if physical else qd(spec.cash_settlement_date)
        expected = (1 if long else -1)*((fwd-strike)*discount.discount(payoff_day)
                                -4000*discount.discount(qd(spec.compensation_date)))
        assert got.dirty_forward_amount == pytest.approx(fwd, abs=1e-8)
        assert got.clean_forward_amount == pytest.approx(fwd-accrued, abs=1e-8)
        assert got.accrued_amount_at_delivery == pytest.approx(accrued, abs=1e-8)
        assert got.dirty_strike_amount == pytest.approx(strike, abs=1e-8)
        assert got.carry_npv == pytest.approx(carried, abs=1e-8)
        assert got.bond_delivery_date == pd(settle)
        assert got.payoff_date == pd(payoff_day)
        assert got.signed_npv == pytest.approx(expected, abs=1e-8)
        assert fsum(row.signed_npv for row in got.cashflows) == pytest.approx(expected,abs=1e-8)
    assert len({got.reference_curve_identity,got.income_curve_identity,got.forward_discount_curve_identity}) == 3
    assert got.carry_cashflows[-1].payment_date == spec.forward_maturity
    assert all(row.payment_date > spec.forward_maturity for row in got.entitled_cashflows)


def test_amortising_forward_unit_quote_and_compensation_settled():
    repayment = PrincipalSchedule(initial_balance=FACE, repayments=(
        PrincipalRepayment(effective_date=date(2025,11,18), payment_date=date(2025,11,18),
                           amount=250000.),
        PrincipalRepayment(effective_date=END,payment_date=END,amount=1000000.),
    ))
    bond = contract(income_curve_id="income", holdings=3., principal_schedule=repayment)
    spec = forward(bond=bond, compensation_amount=4000., compensation_date=ASOF)
    got = price_bond_forward(contract=spec, market=inputs(), security_spread=.004,
                             spread_on_income_curve=True)
    with ql_date(ASOF):
        native = native_fixed(bond, rate=.025)
        maturity = qd(spec.forward_maturity)
        delivery = native.settlementDate(maturity)
        expected_face = native.notional(delivery)*bond.holdings
        ref = ql_flat(ASOF,.025)
        repo = ql_flat(ASOF,.035)
        expected_forward = fsum(cf.amount()*ref.discount(cf.date()) for cf in native.cashflows()
                                if cf.date()>maturity)*bond.holdings/repo.discount(maturity)
        assert got.effective_face_at_delivery == expected_face == 3_000_000.
        assert got.dirty_forward_amount == pytest.approx(expected_forward,abs=1e-8)
    assert any(row.flow_type=="AmortizingPayment" for row in got.carry_cashflows)
    assert len(got.cashflows)==1  # ORE excludes a compensation paid on today
    par = replace(spec, strike=got.clean_forward_amount, strike_unit="amount")
    assert price_bond_forward(contract=par,market=inputs(), security_spread=.004,
           spread_on_income_curve=True).signed_npv == pytest.approx(0.,abs=1e-8)


def test_bond_forward_between_maturity_and_delivery_coupon_not_silently_removed():
    # Native engine chooses the forward maturity for coupon cutoff, even
    # though settlement subsequently rolls across a coupon payment.
    spec = forward(forward_maturity=date(2025,5,16), price_basis="dirty")
    got = price_bond_forward(contract=spec, market=inputs())
    assert got.bond_delivery_date==date(2025,5,20)
    assert got.entitled_cashflows[0].payment_date==date(2025,5,19)
    assert not got.carry_cashflows


def test_zero_coupon_forward_with_distinct_currency_curve_roles():
    spec = forward(bond=contract(currency="GBP",income_curve_id="income",coupon_terms=None,
                  holdings=1.4), settlement_type="Cash", cash_settlement_date=date(2025,11,20),
                  strike=1_500_000., strike_unit="amount", price_basis="dirty")
    got = price_bond_forward(contract=spec,market=inputs(currency="GBP"))
    with ql_date(ASOF):
        ref, inc, discount = ql_flat(ASOF,.021),ql_flat(ASOF,.031),ql_flat(ASOF,-.005)
        expected=FACE*1.4*ref.discount(qd(END))/inc.discount(qd(spec.forward_maturity))
        assert got.dirty_forward_amount==pytest.approx(expected,abs=1e-8)
        assert got.signed_npv==pytest.approx((expected-spec.strike)*discount.discount(qd(spec.cash_settlement_date)),abs=1e-8)
    assert got.accrued_amount_at_delivery == 0.
    assert not got.carry_cashflows


def repo(**changes):
    terms = coupon_terms(start=date(2024,12,18),end=date(2026,6,18),
                         tenor="3M",payer=True,notional=1_100_000.,fixed_rate=-.002,
                         coupon_day_count="ACT/360")
    return BondRepoContract(**(dict(trade_id="repo",bond=contract(income_curve_id="income",
                            holdings=1.2),cash_leg=terms,include_security_leg=True)|changes))


@pytest.mark.parametrize("cash_payer", [True,False])
@pytest.mark.parametrize("include_security", [True,False])
def test_repo_remaining_cashflows_notional_and_security_leg_native(cash_payer,include_security):
    spec=repo(include_security_leg=include_security)
    spec=replace(spec,cash_leg=replace(spec.cash_leg,payer=cash_payer))
    got=price_bond_repo(contract=spec,market=inputs(),security_spread=.004)
    terms=spec.cash_leg
    with ql_date(ASOF):
        schedule=ql.Schedule(qd(terms.start),qd(terms.end),ql.Period("3M"),ql.TARGET(),
                             ql.Following,ql.Following,ql.DateGeneration.Forward,False)
        cash_leg=tuple(ql.FixedRateLeg(schedule,ql.Actual360(),[terms.notional],[terms.fixed_rate]))
        cash_leg+= (ql.SimpleCashFlow(terms.notional,cash_leg[-1].date()),)
        direction=-1 if cash_payer else 1
        cash_value=direction*ql.CashFlows.npv(cash_leg,ql_flat(ASOF,.031).currentLink(),False)
        security_value=-direction*native_fixed(spec.bond,rate=.025).NPV()*spec.bond.holdings
        expected=cash_value+(security_value if include_security else 0.)
        assert got.cash_leg_npv==pytest.approx(cash_value,abs=1e-8)
        assert got.security_leg_npv==pytest.approx(security_value,abs=1e-8)
        assert got.signed_npv==pytest.approx(expected,abs=1e-8)
        expected_flows=[(pd(cf.date()),direction*cf.amount()) for cf in cash_leg if cf.date()>qd(ASOF)]
        assert [row.payment_date for row in got.financing_cashflows]==[row[0] for row in expected_flows]
        assert [row.signed_amount for row in got.financing_cashflows]==pytest.approx([row[1] for row in expected_flows],abs=1e-8)
    assert got.financing_cashflows[-1].signed_amount == direction * terms.notional
    assert got.financing_curve_identity==got.underlying_price.income_curve_identity


def test_floating_repo_native_fixings_and_independent_forecast():
    spec=repo()
    terms=replace(spec.cash_leg,fixed_rate=None,index_name="EUR-EURIBOR-3M",spread=.002)
    spec=replace(spec,cash_leg=terms)
    with ql_date(ASOF):
        schedule=ql.Schedule(qd(terms.start),qd(terms.end),ql.Period("3M"),ql.TARGET(),
                             ql.Following,ql.Following,ql.DateGeneration.Forward,False)
        index=ql.Euribor3M(ql_flat(ASOF,.046))
        fixing=index.fixingDate(schedule[1])
        index.addFixing(fixing,.017,True)
        try:
            got=price_bond_repo(contract=spec,market=inputs(fixings={("EUR-EURIBOR-3M",pd(fixing)):.017}),
                                cash_projection_curve_id="forecast")
            cash_leg=tuple(ql.IborLeg([terms.notional],schedule,index,ql.Actual360(),
                         spreads=[.002]))
            ql.setCouponPricer(cash_leg,ql.BlackIborCouponPricer())
            cash_leg+=(ql.SimpleCashFlow(terms.notional,cash_leg[-1].date()),)
            expected=-ql.CashFlows.npv(cash_leg,ql_flat(ASOF,.031).currentLink(),False)
            assert got.cash_leg_npv==pytest.approx(expected,abs=1e-8)
            assert got.financing_cashflows[0].fixing_source=="global"
            assert got.financing_cashflows[0].coupon_rate==pytest.approx(.019)
            assert got.financing_projection_curve_identity!=got.financing_curve_identity
        finally:
            index.clearFixings()


def test_unsupported_financing_terms_and_wrong_market_are_rejected():
    for bond,field in (
        (contract(income_curve_id=None),"income curve"),
        (contract(income_curve_id="income",holdings=-1.),"quantity"),
        (contract(income_curve_id="income",credit_curve_id="credit"),"credit"),
        (contract(income_curve_id="income",ex_coupon_terms=BondExCouponTerms("5D","TARGET","F")),"ex-coupon"),
    ):
        with pytest.raises(ValueError,match=field):
            forward(bond=bond)
        with pytest.raises(ValueError,match=field):
            repo(bond=bond)
    with pytest.raises(ValueError,match="cash settlement"):
        forward(settlement_type="Cash")
    with pytest.raises(ValueError,match="physical"):
        forward(cash_settlement_date=date(2025,11,20))
    with pytest.raises(ValueError,match="compensation"):
        forward(compensation_amount=100.)
    with pytest.raises(ValueError,match="pre-maturity"):
        price_bond_forward(contract=forward(),market=inputs(date(2025,11,18)))
    with pytest.raises(ValueError,match="curve"):
        price_bond_forward(contract=forward(discount_curve_id="absent"),market=inputs())
    with pytest.raises(ValueError,match="established"):
        price_bond_repo(contract=repo(),market=inputs(date(2024,12,17)))
    with pytest.raises(ValueError,match="exchanges"):
        repo(cash_leg=replace(repo().cash_leg,notional_final_exchange=True))
    with pytest.raises(ValueError,match="projection"):
        price_bond_repo(contract=repo(),market=inputs(),cash_projection_curve_id="forecast")
    with pytest.raises(ValueError,match="projection"):
        price_bond_repo(contract=repo(cash_leg=replace(repo().cash_leg,
            fixed_rate=None,index_name="EUR-EURIBOR-3M")),market=inputs())


def test_floating_bond_forward_accrual_uses_valuation_date_forecasts_and_native_ql():
    terms = coupon_terms(fixed_rate=None,index_name="EUR-EURIBOR-6M",spread=.003,
                         coupon_day_count="ACT/360")
    bond = contract(coupon_terms=terms,income_curve_id="income",holdings=2.)
    spec = forward(bond=bond,forward_maturity=date(2026,2,9),price_basis="clean")
    with ql_date(ASOF):
        schedule = ql.Schedule(qd(ISSUE),qd(END),ql.Period("6M"),ql.TARGET(),
                               ql.Following,ql.Following,ql.DateGeneration.Forward,False)
        forecast=ql_flat(ASOF,.046)
        index=ql.Euribor6M(forecast)
        historic=index.fixingDate(schedule[0])
        index.addFixing(historic,.018,True)
        try:
            got=price_bond_forward(contract=spec,
                market=inputs(fixings={("EUR-EURIBOR-6M",pd(historic)):.018}),
                projection_curve_ids={"EUR-EURIBOR-6M":"forecast"})
            leg=ql.IborLeg([FACE],schedule,index,ql.Actual360(),spreads=[.003])
            ql.setCouponPricer(leg,ql.BlackIborCouponPricer())
            oracle=ql.Bond(2,ql.TARGET(),qd(ISSUE),leg)
            ref=ql_flat(ASOF,.021)
            income=ql_flat(ASOF,.031)
            maturity=qd(spec.forward_maturity)
            delivery=oracle.settlementDate(maturity)
            expected=fsum(cf.amount()*ref.discount(cf.date()) for cf in oracle.cashflows()
                if cf.date()>maturity)*bond.holdings/income.discount(maturity)
            accrual=oracle.accruedAmount(delivery)*oracle.notional(delivery)*bond.holdings/100
            assert got.dirty_forward_amount==pytest.approx(expected,abs=1e-8)
            assert got.accrued_amount_at_delivery==pytest.approx(accrual,abs=1e-8)
            assert got.carry_cashflows[0].fixing_source=="global"
            assert got.projection_curve_identities[0][0]=="EUR-EURIBOR-6M"
        finally:
            index.clearFixings()


def test_compounded_overnight_repo_explicit_projection_native_ql():
    terms=replace(repo().cash_leg,start=ASOF,end=date(2025,10,9),tenor="3M",
                  fixed_rate=None,index_name="EUR-ESTER",spread=.001)
    spec=repo(cash_leg=terms)
    got=price_bond_repo(contract=spec,market=inputs(),cash_projection_curve_id="forecast",
                        today_fixing="projected")
    with ql_date(ASOF):
        index=ql.Estr(ql_flat(ASOF,.046))
        schedule=ql.Schedule(qd(terms.start),qd(terms.end),ql.Period("3M"),ql.TARGET(),
                             ql.Following,ql.Following,ql.DateGeneration.Forward,False)
        leg=tuple(ql.OvernightLeg([terms.notional],schedule,index,ql.Actual360(),
                                 spreads=[terms.spread]))
        leg+=(ql.SimpleCashFlow(terms.notional,leg[-1].date()),)
        expected=-ql.CashFlows.npv(leg,ql_flat(ASOF,.031).currentLink(),False)
        assert got.cash_leg_npv==pytest.approx(expected,abs=1e-8)
        assert [row.signed_amount for row in got.financing_cashflows]==pytest.approx(
            [-cf.amount() for cf in leg],abs=1e-8)
    with pytest.raises(ValueError,match="overnight"):
        forward(bond=contract(income_curve_id="income",coupon_terms=coupon_terms(
            fixed_rate=None,index_name="EUR-ESTER",spread=.001)))
