"""Independent local yield roles and event/query geometries for bond financing."""
from dataclasses import FrozenInstanceError, replace
from datetime import date

import numpy as np
import pytest
import QuantLib as ql

from ingot import DatedCurve
from ingot.domain.trades import Swap, FXForward
from ingot.native_scenarios import build_native_lgm_market, compile_native_swap_cashflows
from ingot.native_coupon_bindings import (
    bind_native_coupon_paths, native_swap_fixing_days, select_native_coupon_bindings,
)
from ingot.scenario_pricing.lgm_market import LgmCurveBinding
from ingot.scenario_pricing.lgm_yield_roles import yield_role_fingerprint_key
from ingot.scenario_pricing.native_financing_payments import (
    LocalPayment, price_local_payment_ledger, iter_native_coupon_local_amounts,
)
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
from ingot.simulation.lgm import LGM1F
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def _book(reporting="GBP"):
    req=cross_request(reporting,paths=32)
    foreign=req.model.currencies[-1]
    asof=req.context.asof
    ref=DatedCurve(
        curve_id="financing-reference",currency=foreign,
        knots=((asof,1.),(date(2025,6,1),.965),(date(2028,6,1),.82),
               (date(2035,6,1),.54)),day_count="A360",
        extrapolate=False,provenance="independent security yield")
    income=DatedCurve(
        curve_id="financing-income",currency=foreign,
        knots=((asof,1.),(date(2025,6,1),.978),(date(2028,6,1),.91)),
        day_count="A365F",extrapolate=False,provenance="independent funding yield")
    payoff=DatedCurve(
        curve_id="financing-payoff",currency=foreign,
        knots=((asof,1.),(date(2025,6,1),.984),(date(2028,6,1),.92)),
        day_count="A365F",extrapolate=False,provenance="independent settlement discount")
    req=replace(req,market=replace(req.market,curves=(*req.market.curves,ref,income,payoff)))
    swaps=tuple(t for t in req.portfolio.trades if isinstance(t,Swap))
    forwards=tuple(t for t in req.portfolio.trades if isinstance(t,FXForward))
    flows=compile_native_swap_cashflows(swaps,req.settings)
    spots={factor.pair:spot.rate for factor,spot in zip(req.model.fx_factors,req.spots,strict=True)}
    curves={curve.curve_id:curve.resolve(asof) for curve in req.market.curves}
    roles={curve.curve_id:curve.currency for curve in (ref,income,payoff)}
    return req,swaps,forwards,flows,spots,curves,roles,(ref,income,payoff)


def _ql_curve(curve):
    dc=ql.Actual360() if curve.day_count=="A360" else ql.Actual365Fixed()
    return ql.DiscountCurve([ql.Date.from_date(day) for day,_ in curve.knots],
                            [value for _,value in curve.knots],dc)


def _same_state(left,right):
    assert left.paths.grid.calendar_dates==right.paths.grid.calendar_dates
    assert left.paths.grid.model_times==right.paths.grid.model_times
    for key in ("rate_states","fx_spots","numeraires"):
        a,b=getattr(left.paths,key),getattr(right.paths,key)
        assert tuple(a)==tuple(b)
        for axis in a:
            np.testing.assert_array_equal(a[axis],b[axis])


@pytest.mark.parametrize("reporting",["GBP","USD"])
def test_role_query_only_security_maturity_reuses_exact_grid_and_local_model(reporting):
    req,swaps,fx,flows,spots,views,roles,source_curves=_book(reporting)
    foreign=req.model.currencies[-1]
    # Four exact financing events; underlying fixed-security maturity is
    # queried far beyond their expiry/repayment horizon, not simulated.
    compensation=date(2025,1,7)
    expiry=date(2025,7,17)
    settlement=date(2025,7,21)
    repayment=date(2025,10,14)
    actual_events=(compensation,expiry,settlement,repayment,*tuple(t.maturity for t in fx))
    security_maturity=date(2032,6,15)
    old,_=build_native_lgm_market(req,flows,views,initial_fx_spots=spots,
                                additional_payment_dates=actual_events)
    empty,_=build_native_lgm_market(req,flows,views,initial_fx_spots=spots,
        additional_payment_dates=actual_events,additional_yield_curves={},additional_curve_query_dates=())
    assert old.paths.identity==empty.paths.identity
    assert dict(old.paths.curve_fingerprints)==dict(empty.paths.curve_fingerprints)
    market,_=build_native_lgm_market(req,flows,views,initial_fx_spots=spots,
        additional_payment_dates=actual_events,additional_yield_curves=roles,
        additional_curve_query_dates={"financing-reference":(security_maturity,)})
    _same_state(old,market)
    assert market.paths.identity!=old.paths.identity
    assert all(day in market.paths.grid.calendar_dates for day in actual_events)
    assert security_maturity not in market.paths.grid.calendar_dates
    assert set(market.additional_yield_curves)==set(roles)
    for key,code in roles.items():
        receipt=yield_role_fingerprint_key(key,code)
        assert market.paths.curve_fingerprints[receipt]==market.paths.curve_fingerprints[key]
        assert market.yield_curve(code,curve_id=key).currency==code
    # Independent actual QL curve and analytical LGM factor. Reference
    # valuation at expiry may query a payment beyond model-discount horizon.
    local_model=LGM1F(req.model.rate_parameters[foreign])
    row=market.paths.grid.calendar_dates.index(expiry)
    t=market.paths.grid.model_times[row]
    maturity=t+ql.ActualActual(ql.ActualActual.ISDA).yearFraction(
        ql.Date.from_date(expiry),ql.Date.from_date(security_maturity))
    h,m=local_model.H(t),local_model.H(maturity)
    ql_reference=_ql_curve(source_curves[0])
    expected=(ql_reference.discount(ql.Date.from_date(security_maturity))/
              ql_reference.discount(ql.Date.from_date(expiry)))*np.exp(
        -(m-h)*market.paths.rate_states[foreign][row]-.5*(m*m-h*h)*local_model.zeta(t))
    actual=market.conditional_yield_bond(foreign,expiry,security_maturity,curve_id="financing-reference")
    np.testing.assert_allclose(actual,expected,atol=2e-15,rtol=2e-15)
    with pytest.raises((ValueError,RuntimeError)):
        market.conditional_yield_bond(foreign,expiry,security_maturity,curve_id="financing-payoff")
    with pytest.raises(ValueError,match="exact scenario grid"):
        market.conditional_yield_bond(foreign,security_maturity,security_maturity,
                                      curve_id="financing-reference")
    # The other local yield roles share the same path factor: the per-path
    # ratio reduces to a deterministic carry ratio, not a new random spread.
    a=market.conditional_yield_bond(foreign,expiry,repayment,curve_id="financing-income")
    b=market.conditional_yield_bond(foreign,expiry,repayment,curve_id="financing-payoff")
    qla,qlb=map(_ql_curve,source_curves[1:])
    carry=(qla.discount(ql.Date.from_date(repayment))/qla.discount(ql.Date.from_date(expiry)))/(
        qlb.discount(ql.Date.from_date(repayment))/qlb.discount(ql.Date.from_date(expiry)))
    np.testing.assert_allclose(a/b,carry,atol=5e-15,rtol=0.)
    amount=1e6
    local=market.local_cashflow_mark(foreign,amount,expiry,repayment,curve_id="financing-income")
    raw=market.local_to_reporting(foreign,local,expiry)
    np.testing.assert_array_equal(local,amount*a)
    np.testing.assert_array_equal(raw,local*market.fx_spot(foreign,reporting,expiry))
    assert not local.flags.writeable and not raw.flags.writeable


def test_local_payment_ledger_exact_entitlement_and_explicit_role_checks():
    req,_,fx,flows,spots,views,roles,_=_book()
    code=req.model.currencies[-1]
    valuation=date(2025,7,17)
    settle=date(2025,7,21)
    repay=date(2025,10,14)
    market,_=build_native_lgm_market(req,flows,views,initial_fx_spots=spots,
        additional_payment_dates=(valuation,settle,repay,*tuple(t.maturity for t in fx)),
        additional_yield_curves=roles)
    rows=(LocalPayment(payment_date=valuation,currency=code,signed_amount=-1200.,
                       curve_id="financing-payoff",kind="Compensation"),
          LocalPayment(payment_date=settle,currency=code,signed_amount=400.,
                       curve_id="financing-payoff",kind="Delivery"),
          LocalPayment(payment_date=repay,currency=code,signed_amount=-5000.,
                       curve_id="financing-income",kind="Repayment"))
    local=price_local_payment_ledger(rows,market,currency=code,valuation_date=valuation)
    expected=400.*market.conditional_yield_bond(code,valuation,settle,curve_id="financing-payoff")-(
        5000.*market.conditional_yield_bond(code,valuation,repay,curve_id="financing-income"))
    np.testing.assert_array_equal(local,expected)
    assert np.count_nonzero(price_local_payment_ledger(rows,market,currency=code,valuation_date=repay))==0
    with pytest.raises(FrozenInstanceError):
        rows[0].signed_amount=200.
    with pytest.raises(ValueError,match="wrong currency"):
        market.yield_curve(req.context.base_currency,curve_id="financing-payoff")
    with pytest.raises(ValueError,match="matching selected"):
        market.local_cashflow_mark(code,1.,valuation,valuation,curve_id="unselected")
    with pytest.raises(ValueError,match="one currency"):
        price_local_payment_ledger((replace(rows[0],currency=req.context.base_currency),),
                                    market,currency=code,valuation_date=valuation)


def test_indexed_local_coupon_amounts_reuse_exact_same_observed_reset_path():
    req,swaps,fx,flows,spots,views,roles,_=_book()
    code=req.model.currencies[-1]
    market,_=build_native_lgm_market(req,flows,views,initial_fx_spots=spots,
        additional_payment_dates=tuple(t.maturity for t in fx),additional_yield_curves=roles)
    combined=bind_native_coupon_paths(flows=flows,market=market,
        fixing_days_by_leg=native_swap_fixing_days(swaps),
        fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    swap_bound=select_native_coupon_bindings(combined,flows=flows,as_swaps=True)
    swap_marks=price_lgm_swap_path_marks(swap_bound)
    # Local financing coupons retain the selected actual resetting history,
    # but can now be discounted on income instead of ordinary model yield.
    local_results={key:np.zeros_like(value) for key,value in swap_marks.marks.items()}
    dates=market.paths.grid.calendar_dates
    for flow,row,amount in iter_native_coupon_local_amounts(combined):
        valuation=dates[row]
        raw=market.cashflow_mark(flow.currency,amount,valuation,flow.pay_date)
        local_results[flow.trade_id][row]+=raw
        if flow.index is None or flow.currency!=code:
            continue
        if flow.fixing_date<=dates[0]:
            observed=combined.observed_fixings[(flow.index,flow.fixing_date)]
        else:
            observed=market.forward_rate(flow.index,min(flow.fixing_date,valuation),
                flow.index_value_date,flow.index_maturity_date,flow.index_accrual)
        scale=(-1. if flow.payer else 1.)*flow.notional*flow.accrual
        np.testing.assert_array_equal(amount,scale*(observed+flow.spread))
        pv=market.local_cashflow_mark(code,amount,valuation,flow.pay_date,
                                     curve_id="financing-income")
        expected=amount*market.conditional_yield_bond(code,valuation,flow.pay_date,
                                                     curve_id="financing-income")
        np.testing.assert_array_equal(pv,expected)
    for key,expected in swap_marks.marks.items():
        np.testing.assert_array_equal(local_results[key],expected)


def test_roles_query_geometry_and_mutated_source_fail_before_scenario_generation():
    req,_,fx,flows,spots,views,roles,_=_book()
    code=req.model.currencies[-1]
    kwargs={"initial_fx_spots":spots,"additional_payment_dates":tuple(t.maturity for t in fx)}
    with pytest.raises(ValueError,match="modeled currency"):
        build_native_lgm_market(req,flows,views,additional_yield_curves={"financing-reference":"JPY"},**kwargs)
    with pytest.raises(ValueError,match="currency/source/asof"):
        build_native_lgm_market(req,flows,views,
            additional_yield_curves={"financing-reference":req.context.base_currency},**kwargs)
    corrupted=views["financing-reference"]
    altered=replace(corrupted,knots=(*corrupted.knots[:-1],
        (corrupted.knots[-1][0],corrupted.knots[-1][1]*.99)))
    assert altered.source_identity==corrupted.source_identity
    with pytest.raises(ValueError,match="differs from its supplied dated source"):
        build_native_lgm_market(req,flows,{**views,"financing-reference":altered},
            additional_yield_curves=roles,**kwargs)
    with pytest.raises(ValueError,match="selected physical"):
        build_native_lgm_market(req,flows,views,additional_yield_curves=roles,
            additional_curve_query_dates={"unselected":(date(2030,1,1),)},**kwargs)
    with pytest.raises(ValueError,match="query dates"):
        build_native_lgm_market(req,flows,views,additional_yield_curves=roles,
            additional_curve_query_dates=("2030-01-01",),**kwargs)
    # A common (rather than role-specific) overlong query is not allowed
    # to force non-extrapolating ordinary curves past their source horizon.
    with pytest.raises(ValueError,match="scenario horizon exceeds"):
        build_native_lgm_market(req,flows,views,additional_yield_curves=roles,
            additional_curve_query_dates=(date(2030,1,1),),**kwargs)
    market,_=build_native_lgm_market(req,flows,views,additional_yield_curves=roles,**kwargs)
    reference=market.additional_yield_curves["financing-reference"]
    mismatched=LgmCurveBinding(req.context.base_currency,reference.reference,reference.curve)
    with pytest.raises(ValueError,match="differs from the generated paths"):
        replace(market,additional_yield_curves={**market.additional_yield_curves,
            "financing-reference":mismatched})


def test_explicit_role_query_horizon_expands_only_selected_extrapolating_view():
    req,_,fx,flows,spots,_,roles,source_curves=_book()
    ref=replace(source_curves[0],knots=source_curves[0].knots[:-1],extrapolate=True)
    req=replace(req,market=replace(req.market,curves=tuple(
        ref if c.curve_id==ref.curve_id else c for c in req.market.curves)))
    views={curve.curve_id:curve.resolve(req.context.asof) for curve in req.market.curves}
    kwargs={"initial_fx_spots":spots,"additional_payment_dates":tuple(t.maturity for t in fx),
            "additional_yield_curves":roles}
    first,_=build_native_lgm_market(req,flows,views,**kwargs)
    target=date(2032,6,15)
    second,_=build_native_lgm_market(req,flows,views,
        additional_curve_query_dates={ref.curve_id:(target,)},**kwargs)
    _same_state(first,second)
    assert first.paths.identity!=second.paths.identity
    assert target not in second.paths.grid.calendar_dates
    role1=first.yield_curve(ref.currency,curve_id=ref.curve_id)
    role2=second.yield_curve(ref.currency,curve_id=ref.curve_id)
    assert role1.curve.horizon<role2.curve.horizon
    assert role2.curve.horizon==second.process_time_at(target)
    for key in ("financing-income","financing-payoff"):
        assert first.paths.curve_fingerprints[key]==second.paths.curve_fingerprints[key]
    native=_ql_curve(ref)
    native.enableExtrapolation()
    actual=second.conditional_yield_bond(ref.currency,req.context.asof,target,curve_id=ref.curve_id)
    np.testing.assert_allclose(actual,native.discount(ql.Date.from_date(target)),atol=1e-14,rtol=0.)
