"""Exact normal optionlet slabs, independent source controls and foreign conversion."""
from dataclasses import replace

import numpy as np
import pytest

from ingot import Portfolio, ValuationContext, ValuationSettings
from ingot.aad import prepare_capfloor_npv, evaluate_capfloor_npv
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market_risk.batched_exact import prepare_batched_exact, reprice_batched_exact
from ingot.market_risk.batched_bridge import run_batched_market_risk
from ingot.numerical.backend import NumericalBackend
from tests.unit.market_risk.test_gradient_surrogate import resolved_source, make_batch
from tests.unit.numerical.test_capfloor_aad import source as native_source, oracle


def mixed_source():
    book, original = resolved_source()
    caps = book.plans[-2:]
    source = dict(original,
        portfolio=Portfolio((*original["portfolio"].trades, *(p.trade for p in caps))),
        optionlet_vols={p.trade.trade_id: p.quote for p in caps})
    return book, source


@pytest.mark.parametrize("backend_name", ["numpy", "torch"])
def test_mixed_normal_optionlets_exact_on_bound_source_and_receipts(backend_name):
    if backend_name == "torch":
        pytest.importorskip("torch")
    backend = (NumericalBackend.numpy() if backend_name == "numpy"
               else NumericalBackend.torch("cpu"))
    book, source = mixed_source()
    plan = prepare_batched_exact(**source)
    assert plan.risk_axis == book.risk_axis and plan.base_values == book.base_values
    assert plan.optionlet_count == 16
    assert sum(k.kind == "OPTIONLET_VOLATILITY" for k in plan.factor_keys) == 1
    batch = make_batch(book, "mixed", 19, 29, stress=True, zero=True)
    target = batch.scenario_value_matrix()
    oracle_result = book.exact_risk(batch, (.8, .95))
    raw = reprice_batched_exact(
        plan, batch.scenario_ids, batch.factor_keys, target,
        base_id=batch.base_id, workspace_bytes=64*1024, return_trade_npvs=True,
        optionlet_backend=backend)
    assert raw.slab_rows < len(batch.scenario_ids)
    assert raw.optionlet_backend == backend.identity
    assert raw.representation.endswith("flat_normal_vol")
    np.testing.assert_allclose(raw.portfolio_npvs.array, oracle_result.npvs, atol=2e-7, rtol=1e-12)
    assert raw.losses[0] == 0.
    # Independent scalar product graph on each row verifies cap/floor
    # amounts separately, not only the potentially near-offset total.
    positions = {k:i for i,k in enumerate(plan.factor_keys)}
    for j, product in enumerate(book.plans[-2:], start=2):
        cols = tuple(positions[k] for k in product.risk_axis.keys)
        expected = [float(evaluate_capfloor_npv(
            product, backend=NumericalBackend.numpy(), factor_values=row[list(cols)]))
            for row in target]
        np.testing.assert_allclose(raw.trade_npvs.array[:,j], expected, atol=1e-7, rtol=1e-12)
    wide = reprice_batched_exact(plan, batch.scenario_ids, batch.factor_keys, target,
                                 base_id=batch.base_id, return_trade_npvs=True,
                                 optionlet_backend=backend)
    np.testing.assert_allclose(wide.trade_npvs.array, raw.trade_npvs.array, atol=1e-8, rtol=1e-14)
    risk = run_batched_market_risk(plan, batch, (.8,.95),
                                  workspace_bytes=64*1024, optionlet_backend=backend)
    assert risk.batch_digest == batch.digest and risk.scenario_ids == batch.scenario_ids
    np.testing.assert_array_equal(risk.weights, batch.weights)
    np.testing.assert_allclose(risk.npvs, raw.portfolio_npvs.array, atol=1e-8, rtol=1e-14)
    for actual, expected in zip(risk.tail_risk, oracle_result.tail_risk, strict=True):
        assert actual.var == pytest.approx(expected.var, abs=2e-7, rel=1e-12)
        assert actual.expected_shortfall == pytest.approx(expected.expected_shortfall, abs=2e-7, rel=1e-12)
    assert plan.evaluate_absolute(batch.base_values, optionlet_backend=backend).npv == pytest.approx(
        risk.base.npv, abs=1e-8, rel=1e-14)


@pytest.mark.parametrize("at_par,alias", [(False,False),(True,True)])
def test_foreign_negative_rate_historical_known_and_future_optionlets_native(at_par,alias):
    raw = native_source("GBP-LIBOR-3M", "normal", True, at_par, True, alias, "cap", 1.)
    cap, context, market, config, vol, _ = raw
    floor = replace(cap, trade_id="short-negative-gearing-floor", option_type="floor",
                    position=-1., gearing=-1.2, strike=-.004)
    cap_plans = tuple(prepare_capfloor_npv(
        t,context,market,config,quote=vol,at_par=at_par) for t in (cap,floor))
    assert all(any(row.observed_fixing is not None for row in p.optionlets) for p in cap_plans)
    assert all(any(row.observed_fixing is None for row in p.optionlets) for p in cap_plans)
    reciprocal = FxSpotQuote("USD","GBP",.8,"direct quote inverted for reporting USD",context.asof)
    plan = prepare_batched_exact(
        Portfolio((floor,cap)), context=ValuationContext(context.asof,"USD"),
        market=market, market_configuration=config, spots=(reciprocal,),
        optionlet_vols={cap.trade_id:vol,floor.trade_id:vol},
        settings=ValuationSettings(use_at_par_coupons_trades=at_par))
    positions = {key:j for j,key in enumerate(plan.factor_keys)}
    spot_pos = positions[reciprocal.definition.key]
    vol_pos = positions[vol.definition.key]
    rows = np.repeat(np.asarray(plan.base_values)[None,:],4,axis=0)
    rows[1,:len(plan.node_times)] -= .006
    rows[2,:len(plan.node_times)] += .012
    rows[3,:len(plan.node_times)] += .001
    rows[1:,spot_pos] = (.72,.95,.85)
    rows[1:,vol_pos] *= (.5,1.5,1e-3)
    # QL's raw Floor rejects negative coupon gearing. The algebraically
    # equivalent positive-gearing cap flips both spread and strike; this
    # independent QL instrument has the same signed economic payoff.
    equivalent = replace(floor, option_type="cap", gearing=-floor.gearing,
                         strike=-floor.strike, spread=-floor.spread)
    equivalent_plan = prepare_capfloor_npv(
        equivalent,context,market,config,quote=vol,at_par=at_par)
    expected = []
    for row in rows:
        expected.append(tuple(oracle(
            p, [row[positions[k]] for k in p.risk_axis.keys],
            (p.trade,context,market,config,vol,at_par))/row[spot_pos]
            for p in (equivalent_plan, cap_plans[0])))
    result = reprice_batched_exact(
        plan, ("base-like","down","up","deep-tail"), plan.factor_keys, rows,
        base_id="source", return_trade_npvs=True, workspace_bytes=48*1024)
    np.testing.assert_allclose(result.trade_npvs.array,np.asarray(expected),atol=2e-7,rtol=1e-12)
    assert result.trade_ids == (floor.trade_id,cap.trade_id)
    assert np.all(result.trade_npvs.array[:,0] <= 0.)
    assert np.all(result.trade_npvs.array[:,1] >= 0.)


def test_exact_optionlet_source_and_raw_vol_guards():
    book, source = mixed_source()
    quotes = source["optionlet_vols"]
    cap,floor = source["portfolio"].trades[-2:]
    for wrong in ({}, {cap.trade_id:quotes[cap.trade_id]},
                  {**quotes,"extra":quotes[cap.trade_id]}):
        with pytest.raises(ValueError,match="exactly the cap/floor trade IDs"):
            prepare_batched_exact(**dict(source,optionlet_vols=wrong))
    shifted = replace(quotes[cap.trade_id],model="shifted_lognormal",volatility=.2,displacement=.05)
    with pytest.raises(UnsupportedAnalyticsError,match="flat normal volatility"):
        prepare_batched_exact(**dict(source,optionlet_vols={**quotes,cap.trade_id:shifted}))
    inconsistent = replace(quotes[floor.trade_id],volatility=.008)
    with pytest.raises(ValueError,match="conflicting flat optionlet source"):
        prepare_batched_exact(**dict(source,optionlet_vols={**quotes,floor.trade_id:inconsistent}))
    for setting in (ValuationSettings(today_fixing="projected"),
                    ValuationSettings(include_settlement_date_flows=True)):
        with pytest.raises(UnsupportedAnalyticsError,match="historical-today"):
            prepare_batched_exact(**dict(source,settings=setting))
    plan = prepare_batched_exact(**source)
    batch = make_batch(book,"zero-vol",2,20)
    vol_column = next(j for j,k in enumerate(plan.factor_keys) if k.kind=="OPTIONLET_VOLATILITY")
    shocks = batch.shocks.copy()
    shocks[0,vol_column] = -1.
    with pytest.raises(ValueError,match="flat normal optionlet vols must be positive"):
        run_batched_market_risk(plan,replace(batch,shocks=shocks))
    with pytest.raises(ValueError,match="optionlet backend"):
        run_batched_market_risk(plan,batch,optionlet_backend="torch")


def test_known_only_live_optionlet_is_not_reforecast_or_vol_sensitive():
    from datetime import date
    raw = native_source("GBP-LIBOR-3M", "normal", True, False, True, False, "floor", 1.)
    trade, context, market, config, vol, at_par = raw
    trade = replace(trade, end=date(2025,2,4))
    exact = prepare_capfloor_npv(trade,context,market,config,quote=vol,at_par=False)
    assert len(exact.optionlets) == 1 and exact.optionlets[0].observed_fixing is not None
    kwargs = dict(portfolio=Portfolio((trade,)), context=context, market=market,
                  market_configuration=config, optionlet_vols={trade.trade_id:vol})
    plan = prepare_batched_exact(**kwargs)
    values = np.repeat(np.asarray(plan.base_values)[None,:],2,axis=0)
    values[1,-1] *= 1.8
    result = reprice_batched_exact(plan,("one","two"),plan.factor_keys,values,
                                   base_id="before-pay",return_trade_npvs=True)
    assert result.trade_npvs[0,0] == result.trade_npvs[1,0]
    assert result.base_npv == pytest.approx(oracle(
        exact,exact.factor_values,(trade,context,market,config,vol,at_par)),abs=1e-7)
    with pytest.raises(ValueError,match="missing supplied historical fixing"):
        prepare_batched_exact(**dict(kwargs,market=replace(market,fixings={})))
