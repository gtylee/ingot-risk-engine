"""Independent native QL references for in-memory bond financing dispatch."""
from dataclasses import replace
from datetime import date
from math import fsum

import QuantLib as ql
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, BondContract, BondForwardContract,
    BondForwardPrice, BondRepoContract, BondRepoPrice, MarketConfiguration,
    MarketInputs, NativeBondSecuritySettings, NativeProductMarketInputs,
    Portfolio, ValuationContext, ValuationSettings, run,
)
from ingot.errors import UnsupportedAnalyticsError
from tests.unit.products.test_bond import ASOF, ISSUE, END, FACE, flat, qd, pd, ql_date, ql_flat, coupon_terms


def _request():
    bond = BondContract(
        trade_id="underlying", security_id="issuer", currency="EUR", issue_date=ISSUE,
        maturity_date=END, settlement_days=2, settlement_calendar="TARGET",
        face_amount=FACE, holdings=2.5, reference_curve_id="reference", income_curve_id="income",
        coupon_terms=coupon_terms(fixed_rate=None,index_name="EUR-EURIBOR-6M",
                                  coupon_day_count="ACT/360",spread=.003),
    )
    forward = BondForwardContract(
        trade_id="forward", bond=bond, forward_maturity=date(2026,2,9),
        settlement_type="Cash", cash_settlement_date=date(2026,2,12),
        strike=100.5, strike_unit="per100", price_basis="clean", long_in_forward=True,
        discount_curve_id="forward-discount", compensation_amount=3200.,
        compensation_date=date(2025,7,9),
    )
    repo = BondRepoContract(
        trade_id="repo", bond=bond,
        cash_leg=coupon_terms(
            start=date(2024,12,18), end=date(2026,6,18), tenor="3M",
            coupon_day_count="ACT/360", notional=2_500_000., payer=True,
            fixed_rate=None, index_name="EUR-EURIBOR-3M", spread=.002,
        ), include_security_leg=True,
    )
    with ql_date(ASOF):
        i6, i3 = ql.Euribor6M(), ql.Euribor3M()
        dates = (pd(i6.fixingDate(qd(ISSUE))),pd(i3.fixingDate(qd(date(2025,3,18)))))
    fixings = {("EUR-EURIBOR-6M",dates[0]):.018,("EUR-EURIBOR-3M",dates[1]):.017}
    inputs = MarketInputs(
        asof=ASOF, curves=tuple(flat(ASOF,curve,"EUR",rate) for curve,rate in (
            ("reference",.021),("income",.031),("forward-discount",.01),
            ("bond-projection",.046),("repo-projection",.037))),
        fixings=fixings, provenance="independent two-index financing market")
    request = AnalyticsRequest(
        context=ValuationContext(asof=ASOF,base_currency="EUR"),
        portfolio=Portfolio(trades=(bond,forward,repo)), market=inputs,
        market_configuration=MarketConfiguration(
            configuration_id="explicit", discount_curves={},
            projection_curves={"EUR-EURIBOR-6M":"bond-projection","EUR-EURIBOR-3M":"repo-projection"}),
        product_market=NativeProductMarketInputs(bond_security=(
            NativeBondSecuritySettings(security_id="issuer",security_spread=.004,
                                       spread_on_income_curve=False),)),
        settings=ValuationSettings(today_fixing="historical",include_settlement_date_flows=False,
                                   use_at_par_coupons_curves=True,use_at_par_coupons_trades=True),
        analytics=AnalyticsSelection(),
    )
    return request


def test_native_forward_repo_mixed_portfolio_native_ql_and_market_receipts():
    request = _request()
    bond,forward,repo = request.portfolio.trades
    result = run(request)
    pricing=result.pricing
    assert [row.product_type for row in pricing.trades]==["Bond","BondForward","BondRepo"]
    assert len(pricing.bonds)==len(pricing.bond_forwards)==len(pricing.bond_repos)==1
    fw, rp = pricing.bond_forwards[0],pricing.bond_repos[0]
    assert isinstance(fw,BondForwardPrice) and isinstance(rp,BondRepoPrice)
    source=dict(result.market.curve_identities)
    assert fw.reference_curve_identity==source["reference"]
    assert fw.income_curve_identity==source["income"]
    assert fw.forward_discount_curve_identity==source["forward-discount"]
    assert dict(fw.projection_curve_identities)=={"EUR-EURIBOR-6M":source["bond-projection"]}
    assert rp.financing_curve_identity==source["income"]
    assert rp.financing_projection_curve_identity==source["repo-projection"]
    assert dict(rp.underlying_price.projection_curve_identities)==dict(fw.projection_curve_identities)
    assert rp.underlying_price==pricing.bonds[0]
    assert fw.spread_on_income_curve is False
    assert not pricing.cashflows   # dedicated product receipts, not fake swap coupons

    with ql_date(ASOF):
        calendar=ql.TARGET()
        i6=ql.Euribor6M(ql_flat(ASOF,.046))
        i3=ql.Euribor3M(ql_flat(ASOF,.037))
        indexes={"EUR-EURIBOR-6M":i6,"EUR-EURIBOR-3M":i3}
        for (name,d),fix in request.market.fixings.items():
            indexes[name].addFixing(qd(d),fix,True)
        try:
            bond_schedule=ql.Schedule(qd(ISSUE),qd(END),ql.Period("6M"),calendar,
                                      ql.Following,ql.Following,ql.DateGeneration.Forward,False)
            coupons=ql.IborLeg([FACE],bond_schedule,i6,ql.Actual360(),spreads=[.003])
            ql.setCouponPricer(coupons,ql.BlackIborCouponPricer())
            native_bond=ql.Bond(2,calendar,qd(ISSUE),coupons)
            reference=ql_flat(ASOF,.025)
            income=ql_flat(ASOF,.031)
            settlement=ql_flat(ASOF,.01)
            native_bond.setPricingEngine(ql.DiscountingBondEngine(reference))
            qty=bond.holdings
            pv=native_bond.NPV()*qty
            delivery=native_bond.settlementDate(qd(forward.forward_maturity))
            fwd=qty*fsum(cf.amount()*reference.discount(cf.date()) for cf in native_bond.cashflows()
                if cf.date()>qd(forward.forward_maturity))/income.discount(qd(forward.forward_maturity))
            accrued=native_bond.accruedAmount(delivery)*native_bond.notional(delivery)*qty/100
            strike=forward.strike*qty*native_bond.notional(delivery)/100+accrued
            expected_fw=(fwd-strike)*settlement.discount(qd(forward.cash_settlement_date))
            expected_fw-=forward.compensation_amount*settlement.discount(qd(forward.compensation_date))
            cash=repo.cash_leg
            cash_schedule=ql.Schedule(qd(cash.start),qd(cash.end),ql.Period("3M"),calendar,
                                      ql.Following,ql.Following,ql.DateGeneration.Forward,False)
            leg=tuple(ql.IborLeg([cash.notional],cash_schedule,i3,ql.Actual360(),spreads=[.002]))
            ql.setCouponPricer(leg,ql.BlackIborCouponPricer())
            leg+=(ql.SimpleCashFlow(cash.notional,leg[-1].date()),)
            cash_npv=-ql.CashFlows.npv(leg,income.currentLink(),False)
            assert dict(pricing.npvs)==pytest.approx(
                {"underlying":pv,"forward":expected_fw,"repo":pv+cash_npv},abs=1e-7)
            assert fw.accrued_amount_at_delivery==pytest.approx(accrued,abs=1e-8)
            assert fsum(row.signed_npv for row in fw.cashflows)==pytest.approx(expected_fw,abs=1e-8)
            assert fsum(row.signed_npv for row in rp.financing_cashflows)==pytest.approx(cash_npv,abs=1e-8)
        finally:
            i6.clearFixings()
            i3.clearFixings()

    no_rows=run(replace(request,analytics=AnalyticsSelection(cashflows=False))).pricing
    assert dict(no_rows.npvs)==dict(pricing.npvs)
    f=no_rows.bond_forwards[0]
    assert not f.cashflows and not f.carry_cashflows and not f.entitled_cashflows
    r=no_rows.bond_repos[0]
    assert not r.financing_cashflows and not r.underlying_price.cashflows
    assert f.carry_npv==fw.carry_npv and r.security_leg_npv==rp.security_leg_npv


def test_financing_request_and_detail_integrity_fail_closed():
    req=_request()
    bond,forward,repo=req.portfolio.trades
    with pytest.raises(ValueError,match="bond forward payoff discount"):
        replace(req,portfolio=Portfolio(trades=(replace(forward,discount_curve_id="not-supplied"),)))
    with pytest.raises(ValueError,match="repo financing projection binding"):
        replace(req,market_configuration=MarketConfiguration(
            configuration_id="missing",discount_curves={},
            projection_curves={"EUR-EURIBOR-6M":"bond-projection"}))
    wrong=replace(req.market,curves=(*req.market.curves,flat(ASOF,"wrong","GBP",.02)))
    with pytest.raises(ValueError,match="repo financing projection.*currency"):
        replace(req,market=wrong,market_configuration=MarketConfiguration(
            configuration_id="wrong",discount_curves={},
            projection_curves={"EUR-EURIBOR-6M":"bond-projection","EUR-EURIBOR-3M":"wrong"}))
    with pytest.raises(ValueError,match="payoff discount.*currency"):
        replace(req,market=wrong,portfolio=Portfolio(
            trades=(replace(forward,discount_curve_id="wrong"),)))
    with pytest.raises(ValueError,match="reporting currency"):
        replace(req,context=ValuationContext(asof=ASOF,base_currency="GBP"))
    with pytest.raises(ValueError,match="security recovery timestep"):
        replace(req,product_market=NativeProductMarketInputs(bond_security=(
            NativeBondSecuritySettings(security_id="issuer",security_spread=.004,recovery_timestep="1M"),)))
    with pytest.raises(UnsupportedAnalyticsError,match="ex-payment"):
        run(replace(req,settings=replace(req.settings,include_settlement_date_flows=True)))
    for flag in ("simulation","exposure","xva","sensitivity"):
        with pytest.raises(UnsupportedAnalyticsError,match="deterministic pricing only"):
            run(replace(req,analytics=AnalyticsSelection(**{flag:True})))
    priced=run(req).pricing
    with pytest.raises(ValueError,match="bond_forwards details"):
        replace(priced,bond_forwards=())
    with pytest.raises(ValueError,match="bond_repos details"):
        replace(priced,bond_repos=(replace(priced.bond_repos[0],signed_npv=123.),))
