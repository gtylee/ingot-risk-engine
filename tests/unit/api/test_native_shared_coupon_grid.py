"""A single common LGM state for mixed coupon and principal/FX payment events."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot.domain.trades import Swap, FXForward
from ingot.native_coupon_bindings import bind_native_coupon_paths, native_swap_fixing_days
from ingot.native_scenarios import (
    build_native_lgm_market, compile_native_swap_cashflows, _bindings,
)
from ingot.native_cross_currency import resolve_cross_currency_source, run_cross_currency_lgm
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmCouponPathBindings, LgmSwapPathBindings, price_lgm_swap_path_marks,
    iter_swap_path_contributions,
)
from tests.unit.api.test_native_analytics import _request
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def _curves(request):
    return {item.curve_id:item.resolve(request.context.asof) for item in request.market.curves}


def _spots(request):
    return {factor.pair:spot.rate for factor,spot in zip(
        request.model.fx_factors,getattr(request,"spots",()),strict=True)}


def _make_bond_like_coupon_ledger(request,swap):
    """Single-leg compiled coupon geometry independent of portfolio trade type."""
    shifted=replace(swap,trade_id="bond-like",legs=tuple(
        replace(leg,start=date(2024,4,9),end=date(2026,4,9))
        for leg in swap.legs))
    flows=compile_native_swap_cashflows(trades=(shifted,),settings=request.settings)
    floating=tuple(flow for flow in flows if flow.index is not None)
    return floating,native_swap_fixing_days((shifted,))


def _compare_paths(left,right):
    assert left.paths.identity==right.paths.identity
    assert left.paths.grid.calendar_dates==right.paths.grid.calendar_dates
    for name in ("rate_states","fx_spots","numeraires"):
        a,b=getattr(left.paths,name),getattr(right.paths,name)
        assert tuple(a)==tuple(b)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])


def _price_coupons(bound):
    market=bound.market
    dates=market.paths.grid.calendar_dates
    result=np.zeros((len(dates),len(market.paths.path_ids)))
    with market.reuse_bonds_by_row():
        for _,row,contribution in iter_swap_path_contributions(
                bound.cashflows,dates,market,bound.observed_fixings,
                bound.index_periods,bound.index_backfills,bound.asof_fixing_treatment):
            result[row]+=contribution
    return result


def test_single_currency_one_leg_coupon_bindings_same_grid_and_ordinary_swap_marks():
    req=_request(alpha=.019)
    flows=compile_native_swap_cashflows(trades=req.portfolio.trades,settings=req.settings)
    extra,lag=_make_bond_like_coupon_ledger(req,req.portfolio.trades[0])
    principal_date=date(2025,8,15)
    all_flows=flows+extra
    market,_=build_native_lgm_market(req,all_flows,_curves(req),
        initial_fx_spots={},additional_payment_dates=(principal_date,))
    grid=market.paths.grid.calendar_dates
    assert set(grid)==set(req.scenario.observation_dates)|{
        flow.pay_date for flow in all_flows if flow.pay_date>req.context.asof
    }|{
        flow.fixing_date for flow in all_flows
        if flow.fixing_date is not None and flow.fixing_date>req.context.asof
    }|{principal_date}
    assert principal_date in grid and principal_date not in req.scenario.observation_dates

    # Ordinary route deliberately freezes the exact expanded union grid.
    # No change in random paths or legacy marks from adding bond geometry.
    ordinary=replace(req,scenario=replace(req.scenario,observation_dates=grid))
    legacy,_=build_native_lgm_market(ordinary,flows,_curves(ordinary),initial_fx_spots={})
    _compare_paths(market,legacy)
    mixed_marks=price_lgm_swap_path_marks(_bindings(req,flows,market))
    legacy_marks=price_lgm_swap_path_marks(_bindings(ordinary,flows,legacy))
    for trade in mixed_marks.marks:
        np.testing.assert_array_equal(mixed_marks.marks[trade],legacy_marks.marks[trade])

    bound=bind_native_coupon_paths(flows=extra,market=market,fixing_days_by_leg=lag,
        fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    assert type(bound) is LgmCouponPathBindings
    with pytest.raises(TypeError,match="requires LgmSwapPathBindings.*omit principal"):
        price_lgm_swap_path_marks(bound)
    assert all(update.update_date==update.forecast_fixing_date for update in bound.index_backfills.values())
    assert {key[0] for key in bound.index_periods}=={"bond-like"}
    with pytest.raises(ValueError,match="at least two legs"):
        LgmSwapPathBindings(
            bound.market,bound.cashflows,bound.ibor_indices,bound.fixing_days_by_leg,
            bound.observed_fixings,bound.index_periods,bound.index_backfills,bound.asof_fixing_treatment)
    marks=_price_coupons(bound)
    final=max(flow.pay_date for flow in extra)
    assert np.count_nonzero(marks[grid.index(final):])==0
    # Between fixing and payment the forecast is fixed from its actual
    # fixing event. Independently compute the final coupon PV for every path.
    coupon=extra[-1]
    fixing=coupon.fixing_date
    rate=market.forward_rate(coupon.index,fixing,coupon.index_value_date,
                             coupon.index_maturity_date,coupon.index_accrual)
    row=max(i for i,day in enumerate(grid) if day<coupon.pay_date)
    assert grid[row]>=fixing
    expected=market.cashflow_mark(coupon.currency,
        coupon.notional*coupon.accrual*(rate+coupon.spread),grid[row],coupon.pay_date)
    np.testing.assert_allclose(marks[row],expected,rtol=0.,atol=1e-8)


@pytest.mark.parametrize("reporting",["GBP","USD"])
def test_ordered_multicurrency_shared_coupon_grid_preserves_swap_and_fx_mark_paths(reporting):
    req=cross_request(reporting,paths=32)
    swaps=tuple(t for t in req.portfolio.trades if isinstance(t,Swap))
    forwards=tuple(t for t in req.portfolio.trades if isinstance(t,FXForward))
    swap_flows=compile_native_swap_cashflows(trades=swaps,settings=req.settings)
    extra,lag=_make_bond_like_coupon_ledger(req,swaps[-1])
    principal=date(2025,8,15)
    payments=tuple(t.maturity for t in forwards)+(principal,)
    market,_=build_native_lgm_market(req,swap_flows+extra,_curves(req),
        initial_fx_spots=_spots(req),additional_payment_dates=payments)
    grid=market.paths.grid.calendar_dates
    assert all(day in grid for day in payments)
    frozen=replace(req,scenario=replace(req.scenario,observation_dates=grid))
    legacy,_,_,_=resolve_cross_currency_source(frozen)
    _compare_paths(market, legacy)
    old_paths,old_exposure,_=run_cross_currency_lgm(frozen)
    assert old_paths.identity==market.paths.identity
    mixed_marks=dict(price_lgm_swap_path_marks(_bindings(req,swap_flows,market)).marks)
    for trade in forwards:
        mixed_marks[trade.trade_id]=price_lgm_fx_forward(trade,trade.maturity,market)
    for row,trade in enumerate(req.portfolio.trades):
        np.testing.assert_array_equal(mixed_marks[trade.trade_id].T,old_exposure.raw_cube.marks.array[row])
    # Changing coupon quantity or direction cannot perturb the model state.
    scaled=tuple(replace(flow,notional=2*flow.notional) for flow in extra)
    shifted,_=build_native_lgm_market(req,swap_flows+scaled,_curves(req),
        initial_fx_spots=_spots(req),additional_payment_dates=payments)
    _compare_paths(market,shifted)
    bound=bind_native_coupon_paths(flows=extra,market=market,
        fixing_days_by_leg=lag,fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    shifted_bound=bind_native_coupon_paths(flows=scaled,market=shifted,
        fixing_days_by_leg=lag,fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    np.testing.assert_array_equal(_price_coupons(shifted_bound),2*_price_coupons(bound))


def test_missing_explicit_payment_or_projection_or_index_roles_fail_closed():
    req=_request()
    flows=compile_native_swap_cashflows(req.portfolio.trades,req.settings)
    curves=_curves(req)
    extra,lag=_make_bond_like_coupon_ledger(req,req.portfolio.trades[0])
    market,_=build_native_lgm_market(req,flows,curves,initial_fx_spots={})
    with pytest.raises(ValueError,match="payment date"):
        bind_native_coupon_paths(flows=extra,market=market,fixing_days_by_leg=lag,
            fixings=req.market.fixings,today_fixing=req.settings.today_fixing)
    with pytest.raises(ValueError,match="horizon"):
        build_native_lgm_market(req,flows,curves,initial_fx_spots={},
            additional_payment_dates=(date(2030,1,1),))
    with pytest.raises(ValueError,match="calendar dates"):
        build_native_lgm_market(req,flows,curves,initial_fx_spots={},
            additional_payment_dates=("2025-08-15",))
    with pytest.raises(ValueError,match="model currency"):
        build_native_lgm_market(req,(replace(flows[0],currency="EUR"),),curves,
            initial_fx_spots={})
    with pytest.raises(ValueError,match="projection role"):
        build_native_lgm_market(req,(replace(extra[0],index="GBP-LIBOR-6M"),),curves,
            initial_fx_spots={})
    with pytest.raises(ValueError,match="currency/source/asof"):
        build_native_lgm_market(req,flows,{**curves,"collateral-discount":
            replace(curves["collateral-discount"],source_id="misbound")},
            initial_fx_spots={})
    original=curves["collateral-discount"]
    changed=replace(original,knots=(*original.knots[:-1],
        (original.knots[-1][0],original.knots[-1][1]*.995)))
    assert changed.source_identity==original.source_identity
    with pytest.raises(ValueError,match="differs from its supplied dated source"):
        build_native_lgm_market(req,flows,{**curves,"collateral-discount":changed},
            initial_fx_spots={})
    with pytest.raises(ValueError,match="positive oriented initial spots"):
        build_native_lgm_market(req,flows,curves,initial_fx_spots={"EURGBP":.9})
    market,_=build_native_lgm_market(req,flows+extra,curves,initial_fx_spots={})
    with pytest.raises(ValueError,match="fixing-day settings"):
        bind_native_coupon_paths(flows=extra,market=market,fixing_days_by_leg={},
            fixings={},today_fixing="historical")
    with pytest.raises(ValueError,match="unique"):
        bind_native_coupon_paths(flows=extra+(extra[0],),market=market,fixing_days_by_leg=lag,
            fixings={},today_fixing="historical")


def test_combined_binding_subsets_share_exact_today_fixing_and_reject_conflicting_geometry(monkeypatch):
    from datetime import timedelta
    from ingot.conventions.indices import resolve_index_dates
    from ingot.native_coupon_bindings import select_native_coupon_bindings
    from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
    req=_request()
    flows=compile_native_swap_cashflows(req.portfolio.trades,req.settings)
    row=next(flow for flow in flows if flow.index is not None)
    asof=req.context.asof
    period=resolve_index_dates(row.index,asof)
    today=replace(row,fixing_date=asof,index_value_date=period.value_date,
                  index_maturity_date=period.maturity_date,index_accrual=period.index_accrual)
    swap_flows=tuple(today if flow==row else flow for flow in flows)
    bond_like=replace(today,trade_id="bond",leg_no=1,cashflow_no=1)
    flags={**native_swap_fixing_days(req.portfolio.trades),
           ("bond",1):native_swap_fixing_days(req.portfolio.trades)[(row.trade_id,row.leg_no)]}
    market,_=build_native_lgm_market(req,swap_flows+(bond_like,),_curves(req),initial_fx_spots={})
    call_count=0
    real_forward=LgmScenarioMarket.forward_rate
    def counted_forward(self,index,valuation_date,*args,**kwargs):
        nonlocal call_count
        if valuation_date==asof and index==row.index:
            call_count+=1
        return real_forward(self,index,valuation_date,*args,**kwargs)
    monkeypatch.setattr(LgmScenarioMarket,"forward_rate",counted_forward)
    combined=bind_native_coupon_paths(
        flows=swap_flows+(bond_like,),market=market,fixing_days_by_leg=flags,
        fixings={},today_fixing="projected")
    assert call_count==1
    swap_bindings=select_native_coupon_bindings(combined,flows=swap_flows,as_swaps=True)
    bond_bindings=select_native_coupon_bindings(combined,flows=(bond_like,))
    assert type(swap_bindings) is LgmSwapPathBindings
    assert type(bond_bindings) is LgmCouponPathBindings
    assert swap_bindings.market is bond_bindings.market is combined.market
    assert swap_bindings.observed_fixings==bond_bindings.observed_fixings==combined.observed_fixings
    assert call_count==1
    with pytest.raises(ValueError,match="exact bound rows"):
        select_native_coupon_bindings(combined,flows=(replace(bond_like,notional=2*bond_like.notional),))
    with pytest.raises(ValueError,match="exact bound rows"):
        select_native_coupon_bindings(combined,flows=tuple(reversed(swap_flows)),as_swaps=True)
    conflicting=replace(bond_like,index_maturity_date=bond_like.index_maturity_date+timedelta(days=1))
    with pytest.raises(ValueError,match="conflicting index periods"):
        bind_native_coupon_paths(flows=swap_flows+(conflicting,),market=market,
            fixing_days_by_leg=flags,fixings={},today_fixing="projected")
