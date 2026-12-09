"""Independent QuantLib CPIBond and native ORE convention regressions."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, fsum

import QuantLib as ql
import pytest

from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationCurve
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.products.bond_terms import BondContract
from ingot.products.inflation_bond import InflationBondContract, price_inflation_bond


ASOF = date(2025, 6, 10)
ISSUE = date(2024, 9, 18)
MATURITY = date(2027, 9, 18)
FACE = 1_000_000.0
BASE = 100.0


def market(currency, asof=ASOF, rate=.025, income_rate=None):
    end = asof + timedelta(days=365 * 15)
    return MarketInputs(asof, (DatedCurve("selected-nominal", currency, ((asof, 1), (end, exp(-rate*15)))),
        DatedCurve("selected-income", currency, ((asof, 1), (end, exp(-(rate if income_rate is None else income_rate)*15))))),
        {}, "test explicit nominal roles")


def inflation(index, currency, *, asof=ASOF, rate=.03, history=None):
    base_date = (ql.Date.from_date(asof) - ql.Period("2M")).to_date().replace(day=1)
    return InflationCurve("selected-inflation", index, currency, asof, "ZC", base_date, "2M",
        "ACT/365F", ((base_date, rate), (date(2040, 1, 1), rate)),
        history or ((base_date, 120.0),), None, True, "explicit CPI curve")


def terms(index, currency, calendar, *, interpolation="Flat", **changes):
    schedule = ScheduleTerms(ISSUE, MATURITY, "6M", calendar, "Following", "Following", "Forward",
        False, 0, calendar, "Following", "ACT/365F", FACE, False, fixed_rate=.02)
    bond = BondContract("CPI position", "security", currency, ISSUE, MATURITY, 2, calendar,
        FACE, 1.0, "selected-nominal", coupon_terms=schedule, income_curve_id="selected-income")
    spec = InflationBondContract(bond, index, "selected-inflation", BASE, "2M", interpolation, True, True, False)
    return replace(spec, **changes)


@pytest.mark.parametrize("index,currency,calendar,ql_calendar,constructor,interpolation", [
    ("UKRPI","GBP","UK",ql.UnitedKingdom,ql.UKRPI,"Flat"),
    ("EUHICPXT","EUR","TARGET",ql.TARGET,ql.EUHICPXT,"Linear"),
])
def test_independent_quantlib_cpi_bond(index,currency,calendar,ql_calendar,constructor,interpolation):
    spec = terms(index,currency,calendar,interpolation=interpolation)
    spec = replace(spec,bond=replace(spec.bond, holdings=-2.5))
    market_input = market(currency)
    curve = inflation(index,currency,history=((date(2025,4,1),120),(date(2025,5,1),124)))
    qasof = ql.Date.from_date(ASOF)
    qissue = ql.Date.from_date(ISSUE)
    qmat = ql.Date.from_date(MATURITY)
    result = price_inflation_bond(spec,market_input,curve)
    with inflation_fixing_scope(ASOF,index,curve.history):
        z = ql.ZeroInflationCurve(qasof, [ql.Date(1,4,2025),ql.Date(1,1,2040)],
                                 [.03,.03], ql.Monthly,ql.Actual365Fixed())
        z.enableExtrapolation()
        idx = constructor(ql.ZeroInflationTermStructureHandle(z))
        schedule = ql.Schedule(qissue,qmat,ql.Period("6M"),ql_calendar(),ql.Following,ql.Following,
                               ql.DateGeneration.Forward,False)
        oracle = ql.CPIBond(2,FACE,False,BASE,ql.Period("2M"),idx,
            ql.CPI.Flat if interpolation=="Flat" else ql.CPI.Linear,schedule,[.02],ql.Actual365Fixed(),
            ql.Following,qissue,ql_calendar())
        oracle.setPricingEngine(ql.DiscountingBondEngine(ql.YieldTermStructureHandle(
            ql.FlatForward(qasof,.025,ql.Actual365Fixed()))))
        assert result.signed_npv == pytest.approx(-2.5*oracle.NPV(),abs=2e-8)
        assert result.signed_settlement_value == pytest.approx(-2.5*oracle.settlementValue(),abs=2e-8)
        assert result.dirty_price_per100 == pytest.approx(oracle.dirtyPrice(),abs=1e-11)
        assert result.clean_price_per100 == pytest.approx(oracle.cleanPrice(),abs=1e-11)
        assert result.accrued_per100 == pytest.approx(oracle.accruedAmount(),abs=1e-11)
        expected = [(cf.date().to_date(),-2.5*cf.amount()) for cf in oracle.cashflows() if cf.date()>qasof]
        assert [x.payment_date for x in result.cashflows] == [d for d,_ in expected]
        assert [x.signed_amount for x in result.cashflows] == pytest.approx([x for _,x in expected])
    assert result.signed_npv == pytest.approx(fsum(r.signed_npv for r in result.cashflows))
    assert result.contractual_base_cpi == BASE != curve.base_cpi
    assert result.inflation_curve_identity == curve.source_identity
    assert result.cashflows[-1].flow_type == "InflationRedemption"
    # Quotation is holding-independent but coupon/redemption currency signs reverse.
    zero = price_inflation_bond(replace(spec,bond=replace(spec.bond,holdings=0)),market_input,curve)
    assert zero.signed_npv == zero.signed_settlement_value == zero.signed_accrued_amount == 0
    assert zero.clean_price_per100 == result.clean_price_per100


def test_principal_and_coupon_indexation_independent_and_settlement_accrued():
    spec = terms("UKRPI","GBP","UK")
    curve = inflation("UKRPI","GBP")
    inputs = market("GBP",income_rate=.04)
    both = price_inflation_bond(spec,inputs,curve)
    nominal_principal = price_inflation_bond(replace(spec,redemption_indexed=False),inputs,curve)
    nominal_coupons = price_inflation_bond(replace(spec,coupon_indexed=False),inputs,curve)
    assert nominal_principal.cashflows[-1].signed_amount == FACE
    assert nominal_principal.cashflows[:-1] == both.cashflows[:-1]
    assert nominal_coupons.cashflows[-1] == both.cashflows[-1]
    next_coupon = both.cashflows[0]
    assert next_coupon.fixing_source == "projected"
    # Accrued uses known settlement-date CPI, not the future coupon's CPI.
    accrued = FACE*.02*1.2*(both.settlement_date-next_coupon.accrual_start).days/365
    assert both.signed_accrued_amount == pytest.approx(accrued)
    expected = both.signed_npv / exp(-.04*(both.settlement_date-ASOF).days/365)
    assert both.signed_settlement_value == pytest.approx(expected)


def test_ore_redemption_observation_separate_from_payment_lag():
    spec = terms("UKRPI","GBP","UK",interpolation="Linear")
    end = date(2025,6,30)
    schedule = replace(spec.bond.coupon_terms,end=end,payment_lag=3)
    spec = replace(spec,bond=replace(spec.bond,coupon_terms=schedule,maturity_date=end))
    curve = inflation("UKRPI","GBP",history=((date(2025,4,1),120),(date(2025,5,1),126)))
    result = price_inflation_bond(spec,market("GBP"),curve)
    principal = result.cashflows[-1]
    assert principal.payment_date == date(2025,7,3)
    assert principal.fixing_date == date(2025,4,30)
    assert principal.fixing_value == pytest.approx(120+29/30*6)
    assert principal.signed_amount == pytest.approx(FACE*(120+29/30*6)/BASE)
    assert result.cashflows[-2].fixing_value == principal.fixing_value


def test_redemption_only_deflation_floor_known_and_unknown():
    spec = terms("UKRPI","GBP","UK")
    bond = replace(spec.bond,coupon_terms=None,maturity_date=date(2025,6,18))
    spec = replace(spec,bond=bond,coupon_indexed=False)
    curve = inflation("UKRPI","GBP",history=((date(2025,4,1),90),))
    result = price_inflation_bond(spec,market("GBP"),curve)
    floored = price_inflation_bond(replace(spec,deflation_floor=True),market("GBP"),curve)
    assert result.cashflows[0].signed_amount == pytest.approx(.9*FACE)
    assert floored.cashflows[0].signed_amount == FACE
    assert floored.signed_accrued_amount == 0
    assert floored.cashflows[0].fixing_source == "global"
    future = replace(spec,bond=replace(bond,maturity_date=date(2026,6,18)),deflation_floor=True)
    with pytest.raises(UnsupportedInputError,match="option model"):
        price_inflation_bond(future,market("GBP"),curve)
    # A linear index with a missing next month is still a forecast, not a known floor.
    partly_future = replace(spec,interpolation="Linear",deflation_floor=True)
    with pytest.raises(UnsupportedInputError,match="option model"):
        price_inflation_bond(partly_future,market("GBP"),curve)


def test_missing_historical_fixings_and_state_restored_on_error():
    spec = terms("UKRPI","GBP","UK",observation_lag="3M")
    curve = inflation("UKRPI","GBP")
    with inflation_fixing_scope(date(2026,3,5),"UKRPI",((date(2026,1,1),999),)):
        named = inflation_index("UKRPI")
        prior = tuple(zip(named.timeSeries().dates(),named.timeSeries().values()))
        before = ql.Settings.instance().evaluationDate
        with pytest.raises(RuntimeError,match="Missing"):
            price_inflation_bond(spec,market("GBP"),curve)
        assert ql.Settings.instance().evaluationDate == before
        assert tuple(zip(named.timeSeries().dates(),named.timeSeries().values())) == prior


def test_explicit_role_and_contract_rejections():
    spec = terms("UKRPI","GBP","UK")
    curve = inflation("UKRPI","GBP")
    for change in [dict(curve_id="other"),dict(kind="YY")]:
        with pytest.raises(ValueError,match="identity, index, currency and asof"):
            price_inflation_bond(spec,market("GBP"),replace(curve,**change))
    with pytest.raises(ValueError,match="wrong currency"):
        price_inflation_bond(spec,market("USD"),curve)
    with pytest.raises(UnsupportedInputError,match="credit/recovery"):
        replace(spec,bond=replace(spec.bond,credit_curve_id="credit"))
    with pytest.raises(ValueError,match="positive"):
        replace(spec,base_cpi=0)
    with pytest.raises(ValueError,match="indexed redemption"):
        replace(spec,redemption_indexed=False,deflation_floor=True)
    with pytest.raises(ValueError,match="must index"):
        replace(spec,coupon_indexed=False,redemption_indexed=False)
    with pytest.raises(UnsupportedInputError,match="positive months"):
        replace(spec,observation_lag="10D")


def test_payment_before_settlement_and_maturity_inclusion():
    spec = terms("UKRPI","GBP","UK")
    bond = replace(spec.bond,coupon_terms=None,maturity_date=date(2025,6,11))
    spec = replace(spec,bond=bond,coupon_indexed=False)
    curve = inflation("UKRPI","GBP")
    result = price_inflation_bond(spec,market("GBP"),curve)
    assert result.signed_npv > 0
    assert result.cashflows[0].before_settlement
    assert result.signed_settlement_value == result.dirty_price_per100 == 0
    mature = date(2025,6,11)
    paid_curve = inflation("UKRPI","GBP",asof=mature)
    paid = price_inflation_bond(spec,market("GBP",asof=mature),paid_curve)
    assert not paid.cashflows and paid.signed_npv == 0
    included = price_inflation_bond(spec,market("GBP",asof=mature),paid_curve,include_reference_date_flows=True)
    assert included.signed_npv == pytest.approx(1.2*FACE)
