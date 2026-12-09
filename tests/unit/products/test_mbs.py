"""Pass-through mortgage mechanics checked against hand algebra and native QL."""
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal, localcontext
from math import exp, fsum, prod, ulp

import QuantLib as ql
import pytest

from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.mbs import price_mbs
from ingot.products.mbs_terms import (
    MbsPoolContract, MbsConstantCPR, MbsPSA, MbsRefinancingCPR,
)
from tests.unit.products.test_bond import qd, ql_date

ASOF = date(2025, 1, 31)


def pool(**changes):
    return MbsPoolContract(**(dict(
        trade_id="pool-position", security_id="mortgage-pool", currency="GBP",
        balance_date=ASOF, outstanding_face=1_000_000.0, holdings=1.0,
        age_months=60, remaining_periods=24, period_months=1,
        annual_wac=.048, annual_pass_through_rate=.041,
        payment_calendar="NullCalendar", payment_convention="F",
        payment_delay_days=15, end_of_month=True, discount_curve_id="discount",
        prepayment=MbsConstantCPR(0.0),
    ) | changes))


def market(rate=.032, currency="GBP", *, asof=ASOF, years=40):
    horizon = asof + timedelta(days=365 * years)
    return MarketInputs(asof, (DatedCurve(
        "discount",currency,((asof,1.),(horizon,exp(-rate*years)))),),{},
        "independent flat continuous zero rate")


def independent_hand_rows(spec, annual_cpr):
    """Use loan payment annuity and ordinary balance recursion independently."""
    balance = spec.outstanding_face
    period = spec.period_months / 12.
    r = spec.annual_wac * period
    p = 1. - (1. - annual_cpr)**period
    rows = []
    for remaining in range(spec.remaining_periods,0,-1):
        interest = balance*r
        payment = balance/remaining if r==0. else balance*r/(1.-(1.+r)**(-remaining))
        scheduled = min(balance,payment-interest)
        prepaid = (balance-scheduled)*p
        investor_interest = balance*spec.annual_pass_through_rate*period
        rows.append((balance, interest, payment, scheduled, prepaid, investor_interest))
        balance -= scheduled+prepaid
        if abs(balance)<1e-9:
            break
    return rows


@pytest.mark.parametrize(("wac","pass_through","discount_rate","period_months"), [
    (.048,.041,.032,1), (0.,-.002,.03,1), (-.024,-.028,-.015,3), (.048,.041,.032,6),
])
def test_zero_cpr_annuity_and_native_discounted_cashflows(wac,pass_through,discount_rate,period_months):
    spec = pool(annual_wac=wac,annual_pass_through_rate=pass_through,
                period_months=period_months)
    value = price_mbs(spec,market(discount_rate))
    expected = independent_hand_rows(spec,0.)
    assert len(value.cashflows) == spec.remaining_periods
    for actual, hand in zip(value.cashflows,expected,strict=True):
        assert (actual.opening_face,actual.borrower_interest,actual.borrower_scheduled_payment,
                actual.scheduled_principal,actual.prepaid_principal,actual.pass_through_interest
                ) == pytest.approx(hand,abs=1e-7)
        assert actual.prepaid_principal == 0.
        assert actual.balloon_principal == 0.
        assert actual.principal_payment == pytest.approx(actual.scheduled_principal,abs=1e-8)
        assert value.principal_schedule.coupon_balance(actual.accrual_start) == actual.opening_face
        assert value.principal_schedule.coupon_balance(actual.accrual_end) == actual.closing_face
    assert value.cashflows[-1].closing_face == 0.
    assert fsum(row.principal_payment for row in value.cashflows) == pytest.approx(spec.outstanding_face,abs=1e-8)
    assert value.signed_principal == pytest.approx(spec.outstanding_face,abs=1e-8)
    expected_amounts = [r[3]+r[4]+r[5] for r in expected]
    with ql_date(ASOF):
        cashflows = [ql.SimpleCashFlow(a,qd(row.payment_date))
                     for a,row in zip(expected_amounts,value.cashflows,strict=True)]
        curve = ql.FlatForward(qd(ASOF),discount_rate,ql.Actual365Fixed())
        native = ql.CashFlows.npv(cashflows,curve,False,qd(ASOF),qd(ASOF))
    assert value.signed_npv == pytest.approx(native,abs=2e-7)
    assert value.price_per100 == pytest.approx(100.*native/spec.outstanding_face,abs=2e-10)
    assert fsum(r.signed_npv for r in value.cashflows) == pytest.approx(value.signed_npv,abs=1e-8)


def test_constant_cpr_applies_after_scheduled_principal_to_surviving_balance():
    spec = pool(prepayment=MbsConstantCPR(.12))
    value = price_mbs(spec,market())
    expected = independent_hand_rows(spec,.12)
    for actual, hand in zip(value.cashflows,expected,strict=True):
        assert (actual.opening_face,actual.borrower_interest,actual.borrower_scheduled_payment,
                actual.scheduled_principal,actual.prepaid_principal,actual.pass_through_interest
                ) == pytest.approx(hand,abs=1e-7)
        assert actual.period_prepayment_probability == pytest.approx(1.-.88**(1./12.))
        assert actual.pass_through_interest == pytest.approx(actual.opening_face*.041/12)
    slow = price_mbs(replace(spec,prepayment=MbsConstantCPR(0.)),market())
    assert value.weighted_average_life_years < slow.weighted_average_life_years
    assert value.cashflows[-1].closing_face == 0.
    assert fsum(r.principal_payment for r in value.cashflows) == pytest.approx(spec.outstanding_face)


def test_full_cpr_retires_first_period_without_future_cashflows():
    spec = pool(prepayment=MbsConstantCPR(1.),remaining_periods=360)
    value = price_mbs(spec,market())
    assert len(value.cashflows) == len(value.principal_schedule.repayments) == 1
    row = value.cashflows[0]
    assert row.period_prepayment_probability == 1.
    assert row.prepaid_principal == pytest.approx(spec.outstanding_face-row.scheduled_principal)
    assert row.principal_payment == spec.outstanding_face
    assert row.closing_face == 0.
    assert row.pass_through_interest == pytest.approx(spec.outstanding_face*.041/12)
    assert value.final_payment_date == row.payment_date


def test_psa_ramp_uses_seasoning_and_multimonth_survival_compounding():
    spec = pool(age_months=0,remaining_periods=12,period_months=3,
                prepayment=MbsPSA(1.))
    value = price_mbs(spec,market())
    first = 1.-prod((1.-.002*m)**(1./12.) for m in (1,2,3))
    ninth = 1.-prod((1.-.002*m)**(1./12.) for m in (25,26,27))
    tenth = 1.-prod((1.-.002*m)**(1./12.) for m in (28,29,30))
    mature = 1.-.94**.25
    assert value.cashflows[0].period_prepayment_probability == pytest.approx(first,abs=1e-16)
    assert value.cashflows[8].period_prepayment_probability == pytest.approx(ninth,abs=1e-16)
    assert value.cashflows[9].period_prepayment_probability == pytest.approx(tenth,abs=2e-16)
    assert value.cashflows[10].period_prepayment_probability == pytest.approx(mature,abs=2e-16)
    assert value.cashflows[11].period_prepayment_probability == pytest.approx(mature,abs=2e-16)
    assert value.cashflows[0].pass_through_interest == pytest.approx(spec.outstanding_face*.041/4)


def test_refinancing_assumption_is_explicit_bounded_and_not_discount_curve_proxy():
    explicit = MbsRefinancingCPR(mortgage_rate=.01,base_cpr=.06,
        incentive_sensitivity=100.,min_cpr=.03,max_cpr=.25)
    spec = pool(prepayment=explicit)
    result = price_mbs(spec,market())
    other_discount = price_mbs(spec,market(rate=-.02))
    assert result.principal_schedule == other_discount.principal_schedule
    assert result.signed_npv != other_discount.signed_npv
    assert result.cashflows[0].period_prepayment_probability == pytest.approx(1.-.75**(1./12.))
    out_of_money = price_mbs(replace(spec,prepayment=replace(explicit,mortgage_rate=.07)),market())
    assert out_of_money.cashflows[0].period_prepayment_probability == pytest.approx(1.-.94**(1./12.))
    assert out_of_money.weighted_average_life_years > result.weighted_average_life_years


def test_fixed_contractual_payment_balloon_requires_explicit_consent():
    spec = pool(outstanding_face=1000.,remaining_periods=2,annual_wac=.12,
                annual_pass_through_rate=.10,contractual_payment=100.)
    with pytest.raises(ValueError,match="does not retire principal"):
        price_mbs(spec,market())
    result = price_mbs(replace(spec,allow_final_balloon=True),market())
    first, final = result.cashflows
    assert first.borrower_interest == pytest.approx(10.)
    assert first.borrower_scheduled_payment == pytest.approx(100.)
    assert first.scheduled_principal == pytest.approx(90.)
    assert final.opening_face == pytest.approx(910.)
    assert final.borrower_interest == pytest.approx(9.1)
    assert final.scheduled_principal == pytest.approx(90.9)
    assert final.balloon_principal == pytest.approx(819.1)
    assert final.closing_face == 0.
    assert result.signed_principal == pytest.approx(1000.)
    with pytest.raises(ValueError,match="negative amortisation"):
        price_mbs(replace(spec,contractual_payment=5.),market())


def test_final_residual_and_near_zero_wac_no_arbitrary_balance_truncation():
    spec = pool(outstanding_face=1234.567890123,remaining_periods=360,
                annual_wac=1e-11,annual_pass_through_rate=0.)
    result = price_mbs(spec,market())
    with localcontext() as ctx:
        ctx.prec=65
        b=Decimal(str(spec.outstanding_face))
        r=Decimal(str(spec.annual_wac))/Decimal(12)
        scheduled=b*r/((Decimal(1)+r)**360-Decimal(1))
        assert result.cashflows[0].scheduled_principal == pytest.approx(float(scheduled),abs=1e-13)
    assert len(result.cashflows)==360
    assert result.cashflows[-1].closing_face == 0.
    assert result.signed_principal == pytest.approx(spec.outstanding_face,abs=8*ulp(spec.outstanding_face))
    tiny = price_mbs(replace(spec,outstanding_face=.002),market())
    assert len(tiny.cashflows)==360
    assert tiny.signed_principal == pytest.approx(.002)
    accelerated=price_mbs(replace(spec,prepayment=MbsConstantCPR(.9999999999)),market())
    assert accelerated.cashflows[-1].closing_face==0.
    assert 0.0 < fsum(r.rounding_principal for r in accelerated.cashflows) <= 8*ulp(spec.outstanding_face)
    assert accelerated.signed_principal == pytest.approx(spec.outstanding_face,abs=8*ulp(spec.outstanding_face))


def test_end_of_month_calendar_delay_and_holdings_are_explicit():
    # 2024 leap month; calendar-day remittance delay followed by UK holiday adjustment.
    asof=date(2024,1,31)
    spec=pool(balance_date=asof,remaining_periods=3,payment_calendar="UK",
              payment_delay_days=3,holdings=-2.)
    actual=price_mbs(spec,market(asof=asof))
    assert [r.accrual_end for r in actual.cashflows]==[
        date(2024,2,29),date(2024,3,31),date(2024,4,30)]
    assert [r.payment_date for r in actual.cashflows]==[
        date(2024,3,4),date(2024,4,3),date(2024,5,3)]
    assert actual.signed_principal == -2*spec.outstanding_face
    zero=price_mbs(replace(spec,holdings=0.),market(asof=asof))
    assert zero.signed_npv == zero.signed_principal == zero.signed_interest == 0.
    assert actual.price_per100 == zero.price_per100
    assert actual.weighted_average_life_years == pytest.approx(fsum(
        r.principal_payment/spec.outstanding_face*((r.payment_date-asof).days/365.)
        for r in actual.cashflows))


@pytest.mark.parametrize("changes,match",[
    ({"remaining_periods":0},"remaining_periods"),
    ({"period_months":5},"divisor"),
    ({"payment_delay_days":-1},"payment_delay_days"),
    ({"annual_wac":-13.},"periodic WAC"),
    ({"annual_pass_through_rate":.06},"pass-through coupon"),
    ({"outstanding_face":0.},"outstanding face"),
    ({"prepayment":None},"prepayment"),
    ({"allow_final_balloon":True},"fixed contractual"),
])
def test_invalid_pool_inputs_rejected(changes,match):
    with pytest.raises((TypeError,ValueError),match=match):
        pool(**changes)


def test_invalid_model_and_market_inputs_rejected():
    with pytest.raises(ValueError,match="between zero and one"):
        MbsConstantCPR(1.01)
    with pytest.raises(ValueError,match="PSA multiplier"):
        MbsPSA(17.)
    with pytest.raises(ValueError,match="must contain base"):
        MbsRefinancingCPR(.03,.06,1.,.01,.05)
    with pytest.raises(ValueError,match="wrong currency"):
        price_mbs(pool(),market(currency="USD"))
    with pytest.raises(ValueError,match="missing bond curve"):
        price_mbs(pool(discount_curve_id="missing"),market())
    with pytest.raises(ValueError,match="must equal"):
        price_mbs(pool(),market(asof=date(2025,2,1)))
    with pytest.raises((ValueError,RuntimeError),match="past max|exceeds|outside"):
        price_mbs(pool(remaining_periods=360),market(years=1))


def test_interest_only_periods_and_explicit_balloon_have_no_phantom_principal():
    spec = pool(outstanding_face=1000.,remaining_periods=3,annual_wac=.12,
                annual_pass_through_rate=.10,contractual_payment=10.,allow_final_balloon=True)
    value = price_mbs(spec,market())
    assert len(value.cashflows)==3
    assert len(value.principal_schedule.repayments)==1
    assert [r.principal_payment for r in value.cashflows]==[0.,0.,1000.]
    assert [r.opening_face for r in value.cashflows]==[1000.]*3
    assert [r.servicing_interest for r in value.cashflows]==pytest.approx([1000.*.02/12]*3)
    assert value.cashflows[-1].balloon_principal==1000.
    assert all(r.borrower_scheduled_payment==pytest.approx(10.) for r in value.cashflows)


def test_pass_through_coupon_and_discount_spread_do_not_change_principal_path():
    spec = pool(prepayment=MbsConstantCPR(.08))
    base = price_mbs(spec,market())
    lower_coupon = price_mbs(replace(spec,annual_pass_through_rate=.02),market())
    assert lower_coupon.principal_schedule == base.principal_schedule
    assert lower_coupon.signed_interest < base.signed_interest
    assert lower_coupon.signed_npv < base.signed_npv
    for r in base.cashflows:
        assert r.borrower_interest == pytest.approx(r.pass_through_interest+r.servicing_interest)
    spread = .015
    spreaded = price_mbs(spec,market(),discount_spread=spread)
    assert spreaded.principal_schedule == base.principal_schedule
    independent = fsum(
        row.signed_amount*exp(-(.032+spread)*(row.payment_date-ASOF).days/365.)
        for row in base.cashflows)
    assert spreaded.signed_npv == pytest.approx(independent,abs=1e-8)
    assert spreaded.discount_spread == spread


def test_preceding_payment_cannot_pay_unearned_future_accrual():
    # 30 March 2025 is Sunday, with preceding adjustment payment would
    # precede 31 March/30 March effective period end.
    asof=date(2025,1,30)
    spec=pool(balance_date=asof,end_of_month=False,payment_delay_days=0,
              payment_calendar="UK",payment_convention="P")
    with pytest.raises(ValueError,match="cannot precede accrual end"):
        price_mbs(spec,market(asof=asof))
