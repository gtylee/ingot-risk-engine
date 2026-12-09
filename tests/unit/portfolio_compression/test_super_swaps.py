"""Native source parity, exact contractual audit, and legal-net isolation."""
from dataclasses import replace
from datetime import date
from math import fsum

import numpy as np
import pytest

from ingot import Portfolio, Swap, run as ingot_run, prepare_compressed_portfolio, CompressedAnalyticsRequest
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.errors import UnsupportedAnalyticsError
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def compress(req):
    return prepare_compressed_portfolio(req.portfolio,context=req.context,
        market_configuration=req.market_configuration,fixings=req.market.fixings,settings=req.settings)


def execution(req, portfolio, **kwargs):
    return CompressedAnalyticsRequest(portfolio,req.market,req.model,req.scenario,req.credit,req.spots,**kwargs)


def compressed_run(req, **kwargs):
    return ingot_run(execution(req,compress(req),**kwargs))


def repeated_request():
    req = cross_request(paths=31)
    trades = []
    for i in range(12):
        for j, template in enumerate(req.portfolio.trades):
            common = dict(trade_id=f"trade-{i}-{j}", netting_set="second" if i % 2 else "net")
            scale = 1 + .035 * i
            if isinstance(template, Swap):
                trades.append(replace(template, **common, legs=tuple(
                    replace(leg, notional=scale * leg.notional, payer=leg.payer ^ (i % 3 == 0),
                            fixed_rate=leg.fixed_rate + i * .0001 if leg.leg_type == "fixed" else None,
                            spread=leg.spread + i * .00002 if leg.leg_type == "float" else 0.)
                    for leg in template.legs)))
            else:
                trades.append(replace(template, **common, bought_amount=template.bought_amount * scale,
                                      sold_amount=template.sold_amount * scale))
    return replace(req, portfolio=Portfolio(tuple(trades)), credit=NativeCreditConfiguration((
        req.credit.netting_sets[0], replace(req.credit.netting_sets[0], netting_set="second"))))


def compare_native(result, paths, exposure, xva):
    assert result.paths.identity == paths.identity
    assert result.raw_net_cube.dates == exposure.raw_cube.dates
    trades = result.portfolio.source.portfolio.trades
    for i, net in enumerate(result.portfolio.netting_sets):
        rows = [j for j,t in enumerate(trades) if t.netting_set == net]
        np.testing.assert_allclose(result.raw_net_cube.values.array[i],
            exposure.raw_cube.marks.array[rows].sum(axis=0), atol=2e-7, rtol=1e-11)
        np.testing.assert_allclose(result.deflated_net_cube.values.array[i],
            exposure.deflated_cube.values.array[rows].sum(axis=0), atol=2e-7, rtol=1e-11)
        for actual, expected in ((result.profiles[net], exposure.profiles[net]),
                                 (result.deflated_profiles[net], exposure.deflated_profiles[net])):
            for name in ("epe", "ene", "pfe"):
                if hasattr(expected, name):
                    np.testing.assert_allclose(getattr(actual,name), getattr(expected,name),
                                               atol=2e-7, rtol=1e-11)
        for metric in ("cva", "dva"):
            assert getattr(result.xva.by_netting_set[net],metric) == pytest.approx(
                getattr(xva.by_netting_set[net],metric), abs=2e-7, rel=1e-11)
    assert not hasattr(result, "trade_cube")
    for j in dict.fromkeys((*range(min(4,len(trades))), len(trades)-1)):
        trade = trades[j]
        detail = result.drilldown(trade.trade_id)
        assert detail.trade_id == trade.trade_id and detail.netting_set == trade.netting_set
        assert detail.identity == paths.identity
        np.testing.assert_allclose(detail.raw_marks.array, exposure.raw_cube.marks.array[j],
                                   atol=1e-7, rtol=1e-11)
        np.testing.assert_allclose(detail.deflated_marks.array, exposure.deflated_cube.values.array[j],
                                   atol=1e-7, rtol=1e-11)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_source_contracts_compress_without_cross_netting_or_native_path_drift(backend):
    if backend == "torch-cpu":
        pytest.importorskip("torch")
    req = repeated_request()
    plan = compress(req)
    assert plan.audit.trade_ids == tuple(t.trade_id for t in req.portfolio.trades)
    assert plan.compression_ratio >= 6
    assert plan.schedule_geometry_count == 4
    assert len(plan.netting_sets) == 2
    for i, bucket in enumerate(plan.buckets):
        rows = plan.audit.bucket_ids == i
        assert sum(rows) == bucket.contribution_count
        assert fsum(plan.audit.constants[rows]) == pytest.approx(bucket.constant, abs=1e-10)
        assert fsum(plan.audit.rate_slopes[rows]) == pytest.approx(bucket.rate_slope, abs=1e-7)
        if bucket.key.kind == "simulated":
            assert bucket.key.projection_curve == req.market_configuration.projection_curves[bucket.key.index]
            assert bucket.key.fixing_date <= bucket.key.index_value_date < bucket.key.index_maturity_date
            assert bucket.key.coupon_day_count and bucket.key.index_day_count
        assert bucket.key.discount_curve == req.market_configuration.discount_curves[bucket.key.currency]
    for i, trade in enumerate(req.portfolio.trades):
        assert all(plan.buckets[a.bucket_id].key.netting_set == trade.netting_set
                   for a in plan.audit.contributions_for(trade.trade_id))
    with pytest.raises(ValueError):
        plan.audit.constants[0] = 1.
    view = plan.audit.constants
    view.shape = (len(view), 1)
    assert plan.audit.constants.ndim == 1
    with pytest.raises(KeyError):
        plan.audit.contributions_for("nonexistent")
    paths, exposure, xva = run_cross_currency_lgm(req)
    result = ingot_run(execution(req,plan,backend=backend,workspace_bytes=1024**2))
    compare_native(result, paths, exposure, xva)


def test_exact_cancellation_keeps_all_original_events_and_never_crosses_legal_nets():
    req = cross_request(paths=31)
    swap = req.portfolio.trades[0]
    opposite = replace(swap, trade_id="opposite", legs=tuple(
        replace(leg, payer=not leg.payer) for leg in swap.legs))
    pair = replace(req, portfolio=Portfolio((swap, opposite)))
    result = compressed_run(pair)
    paths, exposure, xva = run_cross_currency_lgm(pair)
    compare_native(result, paths, exposure, xva)
    np.testing.assert_array_equal(result.raw_net_cube.values.array, 0.)
    assert result.portfolio.audit.contribution_count > 0
    assert result.portfolio.buckets
    assert result.portfolio.pricing_buckets
    cross = replace(pair, portfolio=Portfolio((swap, replace(opposite, netting_set="second"))),
                    credit=NativeCreditConfiguration((req.credit.netting_sets[0],
                        replace(req.credit.netting_sets[0], netting_set="second"))))
    cross_result = compressed_run(cross)
    np.testing.assert_allclose(cross_result.raw_net_cube.values.array[0],
                               -cross_result.raw_net_cube.values.array[1], atol=1e-10)
    assert cross_result.xva.by_netting_set["net"].cva > 0
    assert cross_result.xva.by_netting_set["second"].dva > 0


def test_historical_fixing_stays_frozen_and_spread_is_exact_intercept():
    req = cross_request(paths=31)
    swap = req.portfolio.trades[0]
    floating = swap.legs[1]
    # Force an already-published first fixing with live future payment.
    start = date(2023,12,4)
    historical = replace(swap, legs=tuple(replace(leg, start=start) for leg in swap.legs))
    from ingot.cashflows.native_swaps import native_swap_schedule
    from ingot.cashflows.schedules import compile_schedule
    past = [f.index_dates.fixing_date for f in compile_schedule(native_swap_schedule(historical.legs[1]))
            if f.payment_date > req.context.asof and f.index_dates.fixing_date < req.context.asof]
    assert past
    req = replace(req, portfolio=Portfolio((historical,)),
                  market=replace(req.market, fixings={(floating.index, d): .021 for d in past}))
    result = compressed_run(req)
    paths, exposure, xva = run_cross_currency_lgm(req)
    assert result.paths.identity == paths.identity
    np.testing.assert_allclose(result.raw_net_cube.values.array[0], exposure.raw_cube.marks.array[0],
                               atol=1e-8, rtol=1e-12)
    observed = [b for b in result.portfolio.buckets if b.key.kind == "observed"]
    assert observed and all(b.rate_slope == 0. and b.key.observed_fixing == .021 for b in observed)
    assert any(b.key.kind == "simulated" and b.rate_slope for b in result.portfolio.buckets)
    with pytest.raises(ValueError, match="missing historical"):
        compress(replace(req, market=replace(req.market, fixings={})))


def test_backend_and_scope_guards():
    req = cross_request(paths=31)
    with pytest.raises(ValueError, match="numpy or torch-cpu"):
        compressed_run(req, backend="gpu")
    with pytest.raises(TypeError):
        prepare_compressed_portfolio(object(),context=req.context,
            market_configuration=req.market_configuration,fixings={})


def test_compiled_plan_cannot_be_replaced_with_stale_audit_or_source():
    req = repeated_request()
    plan = compress(req)
    shape = replace(plan.pricing_buckets[0],constant=plan.pricing_buckets[0].constant+1e6)
    with pytest.raises(ValueError,match="created by prepare_compressed_portfolio"):
        replace(plan,pricing_buckets=(shape,*plan.pricing_buckets[1:]))
    with pytest.raises(ValueError,match="created by prepare_compressed_portfolio"):
        replace(plan,source=replace(plan.source,fixings={("fake",req.context.asof):.01}))
    with pytest.raises(TypeError):
        req.market.fixings[("bad",req.context.asof)] = 1.
    with pytest.raises(TypeError):
        req.market_configuration.discount_curves["fake"] = "curve"
    # Even the internal factory validates independent arithmetic totals.
    with pytest.raises(ValueError,match="pricing shape totals"):
        type(plan)._from_compiler(plan.source,plan.buckets,(shape,*plan.pricing_buckets[1:]),
            plan.bucket_to_pricing,plan.audit,plan.netting_sets,plan.market_grid_flows,
            plan.fx_payment_dates,plan.schedule_geometry_count)
    with pytest.raises(ValueError,match="event grid"):
        type(plan)._from_compiler(plan.source,plan.buckets,plan.pricing_buckets,plan.bucket_to_pricing,
            plan.audit,plan.netting_sets,plan.market_grid_flows[:-1],plan.fx_payment_dates,
            plan.schedule_geometry_count)
    assert plan.identity == compress(req).identity
    altered = replace(req,scenario=replace(req.scenario,seed=req.scenario.seed+1))
    assert plan.identity == compress(altered).identity
    assert execution(req,plan).identity != execution(altered,plan).identity


def test_generic_executable_request_reuses_portfolio_across_model_market_scenarios(monkeypatch):
    req = repeated_request()
    portfolio = compress(req)
    first = execution(req,portfolio)
    monkeypatch.setattr("ingot.portfolio_compression.compiler.prepare_compressed_portfolio",
                        lambda *args,**kw: pytest.fail("execution recompiled the portfolio"))
    result = ingot_run(first)
    changed_curve=replace(req.market.curves[0],knots=tuple(
        (day,df*.999 if i else df) for i,(day,df) in enumerate(req.market.curves[0].knots)))
    shifted=replace(req,market=replace(req.market,curves=(changed_curve,*req.market.curves[1:])),
                    scenario=replace(req.scenario,path_count=17))
    second=execution(shifted,portfolio)
    changed=ingot_run(second)
    assert result.portfolio is changed.portfolio is portfolio
    assert result.request.identity==first.identity and changed.request.identity==second.identity
    assert first.identity!=second.identity
    paths,exposure,xva=run_cross_currency_lgm(shifted)
    compare_native(changed,paths,exposure,xva)
    assert len(changed.paths.path_ids)==17 and len(result.paths.path_ids)==31
    with pytest.raises(UnsupportedAnalyticsError,match="no compressed analytics implementation"):
        replace(second,model_kind="unsupported-model")
    with pytest.raises(ValueError,match="recompile the portfolio"):
        replace(second,market=replace(second.market,fixings={("fake",req.context.asof):.02}))
