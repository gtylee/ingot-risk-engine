from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import QuantLib as ql
import pytest

from ingot.market_builders.exposure_assembly import assemble_exposure_market
from ingot.products.raw_capfloor import read_raw_usd_capfloor_case
from ingot.products.raw_capfloor_pricing import _source_fixings
from ingot.scenario_pricing.capfloor import (
    capfloor_to_trade_mark_cube, exposure_capfloor_scenario_curves,
    price_capfloor_paths, price_exposure_capfloor_paths)
from ingot.simulation import (LGMParams, MultiCcyLgmParams, SimulationConfig,
                              SimulationGrid, simulate)


ORE = Path('/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples/Exposure/Input/ore_capfloor.xml')


@pytest.fixture(scope='module')
def scenario():
    if not ORE.exists():
        pytest.skip('pinned original Exposure source unavailable')
    assembly = assemble_exposure_market(ORE)
    case = read_raw_usd_capfloor_case(ORE)
    fixings, _digest = _source_fixings(case)
    old_date = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date.from_date(case.asof)
        ql.IborCoupon.createAtParCoupons()
        calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
        schedule = ql.Schedule(ql.Date.from_date(case.trades[0].start),
            ql.Date.from_date(case.trades[0].end), ql.Period('3M'), calendar,
            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        index = ql.USDLibor(ql.Period('3M'))
        coupons = tuple(ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg(
            [1.0], schedule, index, ql.Actual360(), ql.ModifiedFollowing,
            [2], [1.0], [0.0], withIndexedCoupons=False))
    finally:
        ql.Settings.instance().evaluationDate = old_date
        if old_at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()
    active = tuple(c for c in coupons if c.date() > ql.Date.from_date(case.asof))
    grid_dates = {case.asof}
    for coupon in active:
        fixing = coupon.fixingDate()
        if fixing > ql.Date.from_date(case.asof):
            grid_dates.add(date(fixing.year(), fixing.month(), fixing.dayOfMonth()))
        payment = coupon.date()
        grid_dates.add(date(payment.year(), payment.month(), payment.dayOfMonth()))
    grid_dates = tuple(sorted(grid_dates))
    discount, _projection = exposure_capfloor_scenario_curves(assembly, grid_dates)
    grid = SimulationGrid(grid_dates, tuple(discount.time_from_date(d) for d in grid_dates),
                          'ACT/365F')
    params = LGMParams.constant(.003, .03, model_reference_date=case.asof,
        model_day_counter='ACT/365F', provenance='manual-test-exposure-capfloor')
    paths = simulate(MultiCcyLgmParams({'USD': params}, {}, ((1.0,),)),
        {'USD': discount}, {}, grid,
        SimulationConfig(4, 17, 'USD', 'USD', 'LGM', run_id='exposure-capfloor-test'))
    return assembly, case, fixings, params, paths


def test_original_cap_floor_collar_cancel_exactly_on_shared_paths(scenario):
    assembly, _case, fixings, params, paths = scenario
    results = price_exposure_capfloor_paths(assembly, paths, params,
                                            historical_fixings=fixings)
    by_id = {row.trade_id: row for row in results}
    assert set(by_id) == {'cap_01', 'floor_01', 'collar_02'}
    assert all(row.values.shape == (len(paths.grid.calendar_dates),4) for row in results)
    # ORE source positions: short cap + long floor + long (cap - floor).
    # Each primitive is evaluated from the same paths, normal surface and schedule.
    np.testing.assert_allclose(by_id['cap_01'].values + by_id['floor_01'].values
                               + by_id['collar_02'].values, 0.0, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(by_id['cap_01'].paid_cashflows
                               + by_id['floor_01'].paid_cashflows
                               + by_id['collar_02'].paid_cashflows, 0.0,
                               rtol=0.0, atol=1e-9)
    assert by_id['cap_01'].volatility_convention == (
        'frozen-source-normal-volatility-on-LGM-payment-measure-forwards')
    assert by_id['cap_01'].source_surface == (
        'pinned_raw_QuantExt_Cubic_Cubic_mathematical_diagnostic')
    assert len(by_id['cap_01'].source_sha256) == 7
    assert 'USD-IN-EUR' in by_id['cap_01'].discount_curve_provenance
    assert 'USD3M' in by_id['cap_01'].projection_curve_provenance
    cube = capfloor_to_trade_mark_cube(by_id['collar_02'])
    assert cube.trade_ids == ('collar_02',)
    assert cube.identity == paths.identity


def test_zero_normal_vol_is_deterministic_coupon_limit(scenario):
    assembly, case, fixings, _stochastic_params, paths = scenario
    discount, projection = exposure_capfloor_scenario_curves(
        assembly, paths.grid.calendar_dates)
    zero_params = LGMParams.constant(0.0, .03, model_reference_date=case.asof,
        model_day_counter='ACT/365F', provenance='manual-zero-vol-limit-test')
    zero_paths = simulate(MultiCcyLgmParams({'USD': zero_params}, {}, ((1.0,),)),
        {'USD': discount}, {}, paths.grid,
        SimulationConfig(3, 29, 'USD', 'USD', 'LGM', run_id='exposure-capfloor-zero-vol'))
    source_surface = assembly.cubic_optionlet_diagnostic
    zeros = tuple(tuple(0.0 for _ in source_surface.strikes)
                  for _ in source_surface.fixing_dates)
    zero_surface = replace(source_surface, volatilities=zeros,
                           pillar_volatilities=zeros)
    source_run = replace(assembly, cubic_optionlet_diagnostic=zero_surface)
    results = price_exposure_capfloor_paths(source_run, zero_paths, zero_params,
                                             historical_fixings=fixings)

    # Independent t0 cashflow sum from QL at-par coupon fixings and source
    # discounting. With zero LGM alpha and zero optionlet vol, every path is
    # this same deterministic sum.
    ql_discount = assembly.roles['pricing'].discount_curves['USD']
    ql_projection = assembly.roles['pricing'].index_curves['USD-LIBOR-3M']
    expected = {}
    old_date = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date.from_date(case.asof)
        ql.IborCoupon.createAtParCoupons()
        calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
        index = ql.USDLibor(ql.Period('3M'), ql.YieldTermStructureHandle(ql_projection))
        for trade in case.trades:
            schedule = ql.Schedule(ql.Date.from_date(trade.start),ql.Date.from_date(trade.end),
                ql.Period('3M'),calendar,ql.ModifiedFollowing,ql.ModifiedFollowing,
                ql.DateGeneration.Forward,False)
            leg = ql.IborLeg([trade.notional],schedule,index,ql.Actual360(),
                ql.ModifiedFollowing,[2],[1.0],[0.0],withIndexedCoupons=False)
            total = 0.0
            for cashflow in leg:
                coupon = ql.as_floating_rate_coupon(cashflow)
                if coupon.date() <= ql.Date.from_date(case.asof):
                    continue
                fixing = date(coupon.fixingDate().year(),coupon.fixingDate().month(),
                              coupon.fixingDate().dayOfMonth())
                rate = (fixings[fixing] if fixing <= case.asof else float(coupon.indexFixing()))
                df = float(ql_discount.discount(coupon.date(), True))
                accrual = float(coupon.accrualPeriod())
                if trade.cap_strike is not None:
                    total += trade.position*trade.notional*accrual*df*max(rate-trade.cap_strike,0.0)
                if trade.floor_strike is not None:
                    floor_sign = -1 if trade.cap_strike is not None else 1
                    total += trade.position*floor_sign*trade.notional*accrual*df*max(trade.floor_strike-rate,0.0)
            expected[trade.trade_id] = total
    finally:
        ql.Settings.instance().evaluationDate = old_date
        if old_at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()
    for result in results:
        np.testing.assert_allclose(result.values[0], expected[result.trade_id],
                                   rtol=0.0, atol=1e-7)
        assert np.max(np.ptp(result.values,axis=1)) < 1e-10


def test_missing_or_changed_raw_inputs_and_alternate_vol_source_fail_closed(scenario,tmp_path):
    assembly, case, fixings, params, paths = scenario
    discount, projection = exposure_capfloor_scenario_curves(
        assembly,paths.grid.calendar_dates)
    with pytest.raises(ValueError, match='missing raw historical'):
        price_capfloor_paths(case,'cap_01',paths,discount,projection,params,
            assembly.cubic_optionlet_diagnostic,historical_fixings={})
    with pytest.raises(ValueError, match='exactly match the pinned raw source'):
        price_exposure_capfloor_paths(assembly,paths,params,historical_fixings={})
    altered = replace(assembly.cubic_optionlet_diagnostic,source='model-consistent-normal-vols')
    with pytest.raises(ValueError, match='pinned raw cubic'):
        price_exposure_capfloor_paths(replace(assembly,cubic_optionlet_diagnostic=altered),
                                      paths,params,historical_fixings=fixings)
    raw_portfolio = case.source_paths[1]
    mutated_portfolio = tmp_path/'portfolio_capfloor.xml'
    mutated_portfolio.write_text(raw_portfolio.read_text().replace(
        '<Payer>true</Payer>','<Payer>false</Payer>',1))
    source_paths = list(case.source_paths); source_paths[1] = mutated_portfolio
    with pytest.raises(ValueError,match='Payer=true only'):
        price_capfloor_paths(replace(case,source_paths=tuple(source_paths)),
            'cap_01',paths,discount,projection,params,
            assembly.cubic_optionlet_diagnostic,historical_fixings=fixings)
