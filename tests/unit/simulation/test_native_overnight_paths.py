"""Independent QuantLib conditional revaluation of exact native ON fixing paths."""
from dataclasses import replace
from datetime import date
from math import fsum

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsSelection, IndexConventionRegistry, IndexOverrideSpec, ModelConfiguration,
    Portfolio, ValuationSettings, prepare, run, simulate, value,
)
from ingot.aad_lgm import prepare_lgm_xva
from ingot.cashflows.native_path_book import compile_native_swap_path_book
from ingot.errors import UnsupportedAnalyticsError
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.native_cross_currency import resolve_cross_currency_source, run_cross_currency_lgm
from ingot.native_scenarios import _market
from ingot.simulation.lgm import LGMParams
from tests.unit.conventions.test_native_index_registry import _native_request
from tests.unit.numerical.test_lgm_xva_aad import request, ASOF
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request


def _oracle_index(code, declaration, handle):
    # Independent calendar/currency/index construction for the exact fixtures.
    # No INGOT compiler or index registry resolution in this valuation.
    calendar = {"CAD": ql.Canada(), "USD": ql.UnitedStates(ql.UnitedStates.Settlement)}[code]
    currency = {"CAD": ql.CADCurrency(), "USD": ql.USDCurrency()}[code]
    dc = ql.Actual365Fixed() if declaration.day_counter == "A365F" else ql.Actual360()
    return ql.OvernightIndex(f"independent-{code}-overnight", declaration.settlement_days,
                             currency, calendar, dc, handle)


def _oracle_coupons(trade, declaration, handle):
    code = trade.legs[0].currency
    index = _oracle_index(code, declaration, handle)
    calendar = index.fixingCalendar()
    result = []
    for leg in trade.legs:
        dc = ql.Actual360() if leg.day_count == "A360" else ql.Actual365Fixed()
        schedule = ql.Schedule(ql.Date.from_date(leg.start), ql.Date.from_date(leg.end),
            ql.Period(leg.tenor), calendar, ql.ModifiedFollowing, ql.ModifiedFollowing,
            ql.DateGeneration.Forward, False)
        for start,end in zip(list(schedule), list(schedule)[1:]):
            pay = calendar.advance(end, leg.payment_lag, ql.Days, ql.ModifiedFollowing)
            if leg.leg_type == "fixed":
                coupon = ql.FixedRateCoupon(pay,leg.notional,leg.fixed_rate,dc,start,end)
            else:
                coupon = ql.OvernightIndexedCoupon(pay,leg.notional,start,end,index,1.,leg.spread,
                                                   dayCounter=dc)
            result.append((-1. if leg.payer else 1.,coupon))
    return index,result


def _oracle_conditional_marks(req, market, trade, declaration):
    """Reconstruct exact conditional curves at each path/date and reprice QL coupons.

    Fixings are independently forecast on the released event's own QL
    curve, then loaded as historical observations for later revaluations.
    """
    dates = market.paths.grid.calendar_dates
    count = len(market.paths.path_ids)
    code = trade.legs[0].currency
    handle = ql.YieldTermStructureHandle()
    index, coupons = _oracle_coupons(trade,declaration,handle)
    on_coupons = [c for _,c in coupons if isinstance(c,ql.OvernightIndexedCoupon)]
    fixing_dates = {d.to_date() for c in on_coupons for d in c.fixingDates()}
    all_values = {d.to_date() for c in on_coupons for d in c.valueDates()}
    assert {d for d in fixing_dates if d>=dates[0]} <= set(dates)
    pay_dates = {c.date().to_date() for _,c in coupons}
    history = [{ql.Date.from_date(d):x for (name,d),x in req.market.fixings.items()
                if name == declaration.identifier and
                (d<dates[0] or req.settings.today_fixing=="historical" and d==dates[0])}
               for _ in range(count)]
    result = np.zeros((len(dates),count))
    paid = np.zeros_like(result)
    date_rows = {day: row for row, day in enumerate(dates)}
    raw_curves = market.projection_curves[declaration.identifier].curve
    for row,day in enumerate(dates):
        if not any(pay>day for pay in pay_dates):
            break
        qday = ql.Date.from_date(day)
        pdates = sorted({day,*(d for d in all_values if d>day)})
        ddates = sorted({day,*(d for d in pay_dates if d>day)})
        # Ensure QL has at least two nodes even after every fixing is known.
        if len(pdates)<2:
            pdates=ddates
        pvalues = np.array([market.conditional_bond(code,day,d,curve=raw_curves) for d in pdates])
        dvalues = np.array([market.conditional_bond(code,day,d) for d in ddates])
        spot = market.fx_spot(code,req.context.base_currency,day) if code!=req.context.base_currency else np.ones(count)
        with source_curve_ql_state(day,at_par_coupons=False):
            for path in range(count):
                pcurve=ql.DiscountCurve(list(map(ql.Date.from_date,pdates)),pvalues[:,path].tolist(),
                                        ql.Actual365Fixed(),ql.NullCalendar())
                qindex,rows=_oracle_coupons(trade,declaration,ql.YieldTermStructureHandle(pcurve))
                # Today's publication on later event rows is its own scenario
                # fixing; do not copy a future observation or reforecast history.
                if day in fixing_dates and qday not in history[path]:
                    history[path][qday]=qindex.fixing(qday,True)
                with _exact_history(qindex,history[path]):
                    dcurve=ql.DiscountCurve(list(map(ql.Date.from_date,ddates)),dvalues[:,path].tolist(),
                                            ql.Actual365Fixed(),ql.NullCalendar())
                    total=0.
                    for sign,coupon in rows:
                        if coupon.date()>qday:
                            signed = sign * coupon.amount()
                            total += signed * dcurve.discount(coupon.date())
                            last_fixing = (coupon.fixingDates()[-1].to_date()
                                           if isinstance(coupon, ql.OvernightIndexedCoupon)
                                           else dates[0])
                            if day == max(dates[0], last_fixing):
                                paid[date_rows[coupon.date().to_date()], path] += signed
                    result[row,path]=total*spot[path]
    return result,paid,fixing_dates,pay_dates


def _single_request(*, historical_today=True):
    declaration=IndexOverrideSpec("CAD-LOCALON","CA","A365F",1,overnight=True)
    source=_native_request(declaration,on=True)
    t=source.portfolio.trades[0]
    legs=tuple(replace(leg,start=date(2024,2,26),end=date(2024,4,26),tenor="1M",
                        day_count="A360",payment_lag=2) for leg in t.legs)
    t=replace(t,legs=legs)
    _,coupons=_oracle_coupons(t,declaration,ql.YieldTermStructureHandle())
    history={(declaration.identifier,d.to_date()): .044+(d.serialNumber()%9)*.0001
             for _,c in coupons if isinstance(c, ql.OvernightIndexedCoupon)
             for d in c.fixingDates() if d.to_date()<ASOF or historical_today and d.to_date()==ASOF}
    credit=request("GBP").credit
    model=ModelConfiguration({"CAD":LGMParams.constant(.016,.03,model_reference_date=ASOF,
        model_day_counter="ACT/365F")},{"CAD":"discount"},("CAD",),(),((1.,),),"CAD","ACT/ACT")
    scenario=replace(request("GBP").scenario,path_count=7,
                     observation_dates=(ASOF,date(2024,3,2),date(2024,3,15),date(2024,5,10)))
    req=replace(source,portfolio=Portfolio((t,)),market=replace(source.market,fixings=history),
        settings=ValuationSettings(today_fixing="historical" if historical_today else "projected"),
        model=model,scenario=scenario,credit=credit,analytics=AnalyticsSelection(
            pricing=True,cashflows=True,simulation=True,exposure=True,xva=True))
    return req,declaration


def _check_exposure(req,paths,exposure,xva):
    marks=exposure.raw_cube.marks.array
    num=paths.numeraires[req.context.base_currency].T
    stored=marks/num[None,:,:]
    np.testing.assert_allclose(stored,exposure.deflated_cube.values.array,atol=1e-9,rtol=1e-13)
    for credit in req.credit.netting_sets:
        indices=[i for i,t in enumerate(req.portfolio.trades) if t.netting_set==credit.netting_set]
        net=marks[indices].sum(axis=0)
        discounted=stored[indices].sum(axis=0)
        raw=exposure.profiles[credit.netting_set]
        np.testing.assert_allclose(np.maximum(net,0.).mean(axis=0),raw.epe,atol=1e-9)
        np.testing.assert_allclose(np.maximum(-net,0.).mean(axis=0),raw.ene,atol=1e-9)
        dates=paths.grid.calendar_dates
        cp=np.array([credit.counterparty_curve.survival(d) for d in dates])
        own=np.array([credit.own_curve.survival(d) for d in dates])
        cva=(1-credit.counterparty_recovery)*np.sum(np.maximum(discounted[:,1:],0.).mean(axis=0)*-np.diff(cp))
        dva=(1-credit.own_recovery)*np.sum(np.maximum(-discounted[:,1:],0.).mean(axis=0)*-np.diff(own))
        assert xva.by_netting_set[credit.netting_set].cva==pytest.approx(cva,abs=1e-8)
        assert xva.by_netting_set[credit.netting_set].dva==pytest.approx(dva,abs=1e-8)


@pytest.mark.parametrize("historical_today",[True,False])
def test_configured_cad_overnight_partial_fixings_full_path_quantlib_repricing(historical_today):
    req,declaration=_single_request(historical_today=historical_today)
    result=run(req)
    initial_date=ql.Settings.instance().evaluationDate
    initial_histories=tuple(ql.IndexManager.instance().histories())
    book=compile_native_swap_path_book(req.portfolio.trades,req.settings,
                                       req.market.index_conventions,allow_overnight=True)
    assert ql.Settings.instance().evaluationDate==initial_date
    assert tuple(ql.IndexManager.instance().histories())==initial_histories
    for c in book.overnight_coupons:
        assert c.rate_basis in {"index","coupon"}
        assert c.rate_accrual==pytest.approx(fsum(c.weights) if c.rate_basis=="index" else c.accrual,
                                           abs=1e-13)
        assert c.accrual!=pytest.approx(fsum(c.weights),abs=1e-5)
    plan = prepare(request=req)
    scenarios = simulate(plan=plan)
    staged = value(plan=plan, scenarios=scenarios.market)
    oracle, paid, fixing_dates, pay_dates = _oracle_conditional_marks(
        req, scenarios.market, req.portfolio.trades[0], declaration)
    np.testing.assert_allclose(result.exposure.raw_cube.marks.array[0].T,oracle,atol=1e-7,rtol=1e-12)
    np.testing.assert_array_equal(staged.raw_cube.marks.array, result.exposure.raw_cube.marks.array)
    # QuantLib independently materializes coupon amounts after replaying the
    # fixing history. Every non-pay row must be zero and no flow is counted twice.
    np.testing.assert_allclose(staged.paid_flows["trade"], paid, atol=1e-7, rtol=1e-12)
    assert result.pricing.npvs["trade"]==pytest.approx(oracle[0,0],abs=1e-7)
    assert result.simulation.grid.calendar_dates==tuple(sorted(set(req.scenario.observation_dates) |
        {d for d in fixing_dates|pay_dates if d>ASOF}))
    assert result.exposure.observations==req.scenario.observation_dates
    assert date(2024,3,2) in result.exposure.observations # Saturday outside fixing grid
    assert any(w>3/365 for c in book.overnight_coupons for w in c.weights) # Easter closure
    _check_exposure(req,result.simulation,result.exposure,result.xva)
    with pytest.raises(UnsupportedAnalyticsError,match="overnight path coupons"):
        prepare_lgm_xva(req)


def test_staged_cad_overnight_fully_fixed_unpaid_coupon_matches_run_paid_flow():
    req, declaration = _single_request()
    trade = req.portfolio.trades[0]
    legs = tuple(replace(leg, start=date(2024, 1, 29)) for leg in trade.legs)
    trade = replace(trade, legs=legs)
    _, coupons = _oracle_coupons(trade, declaration, ql.YieldTermStructureHandle())
    fixings = {
        (declaration.identifier, day.to_date()): .044 + (day.serialNumber() % 9) * .0001
        for _, coupon in coupons if isinstance(coupon, ql.OvernightIndexedCoupon)
        for day in coupon.fixingDates() if day.to_date() <= ASOF
    }
    req = replace(req, portfolio=Portfolio((trade,)),
                  market=replace(req.market, fixings=fixings))

    plan = prepare(request=req)
    coupon = next(c for c in plan.overnight_coupons
                  if c.fixing_dates[-1] < ASOF < c.pay_date)
    scenarios = simulate(plan=plan)
    staged = value(plan=plan, scenarios=scenarios)
    ordinary = run(req)
    np.testing.assert_array_equal(scenarios.market.paths.array_fingerprint,
                                  ordinary.simulation.array_fingerprint)
    np.testing.assert_array_equal(staged.raw_cube.marks.array,
                                  ordinary.exposure.raw_cube.marks.array)

    native_cashflow = next(row for row in ordinary.pricing.cashflows
                           if row.trade_id == coupon.trade_id
                           and row.leg_number == coupon.leg_no
                           and row.payment_date == coupon.pay_date
                           and row.accrual_start == coupon.accrual_start
                           and row.accrual_end == coupon.accrual_end)
    payment = staged.dates.index(coupon.pay_date)
    same_day_paid = sum(row.signed_amount for row in ordinary.pricing.cashflows
                        if row.trade_id == coupon.trade_id
                        and row.payment_date == coupon.pay_date)
    assert native_cashflow.signed_amount > 0.0  # receiver flow retains its contractual sign
    np.testing.assert_allclose(staged.paid_flows[coupon.trade_id][payment],
                               same_day_paid, atol=1e-10, rtol=0)


def _cross_overnight_request(*,paths=5):
    req=cross_request("GBP",paths=paths)
    declaration=IndexOverrideSpec("USD-LOCALON","US-SET","A360",0,overnight=True)
    foreign=req.portfolio.trades[1]
    legs=tuple(replace(leg,start=date(2024,3,1),end=date(2024,4,1),tenor="1M",
                       calendar="US-SET",payment_calendar="US-SET",payment_lag=2,
                       fixing_days_explicit=False,index=declaration.identifier if leg.leg_type=="float" else None)
               for leg in foreign.legs)
    foreign=replace(foreign,legs=legs)
    projections=dict(req.market_configuration.projection_curves)
    projections[declaration.identifier]=projections.pop(req.portfolio.trades[1].legs[1].index)
    req=replace(req,portfolio=Portfolio((req.portfolio.trades[0],foreign,*req.portfolio.trades[2:])),
        market=replace(req.market,index_conventions=IndexConventionRegistry({declaration.identifier:declaration})),
        market_configuration=replace(req.market_configuration,projection_curves=projections))
    return req,declaration,foreign


def test_native_mixed_currencies_overnight_foreign_mark_conversion_and_shared_net():
    req,declaration,foreign=_cross_overnight_request()
    paths,ex,xva=run_cross_currency_lgm(req)
    market,_,bindings,_=resolve_cross_currency_source(req,allow_overnight=True)
    oracle,_,_,_=_oracle_conditional_marks(req,market,foreign,declaration)
    np.testing.assert_allclose(ex.raw_cube.marks.array[1].T,oracle,atol=1e-7,rtol=1e-12)
    assert len(bindings.overnight_coupons)==1
    assert set(ex.raw_cube.trade_ids)=={t.trade_id for t in req.portfolio.trades}
    _check_exposure(req,paths,ex,xva)
    from ingot.aad_model_xva import PreparedCrossAssetModelXva
    with pytest.raises(UnsupportedAnalyticsError,match="overnight path coupons"):
        PreparedCrossAssetModelXva(req)


def test_overnight_missing_source_fixing_and_mismatching_effective_lag_fail_closed():
    req,_=_single_request()
    one=dict(req.market.fixings)
    one.pop(next(iter(one)))
    with pytest.raises(ValueError,match="missing historical overnight fixing"):
        run(replace(req,market=replace(req.market,fixings=one),
                    analytics=replace(req.analytics,pricing=False,cashflows=False)))
    trade=req.portfolio.trades[0]
    trade=replace(trade,legs=(trade.legs[0],replace(trade.legs[1],
                   fixing_days=2,fixing_days_explicit=True)))
    with pytest.raises(UnsupportedAnalyticsError,match="declared index fixing lag"):
        run(replace(req,portfolio=Portfolio((trade,)),
                    analytics=replace(req.analytics,pricing=False,cashflows=False)))


def test_negative_rates_two_overnight_legs_without_term_cashflows():
    req,declaration=_single_request()
    first=req.portfolio.trades[0].legs[1]
    second=replace(first,payer=True,notional=1.2*first.notional,spread=.002)
    trade=replace(req.portfolio.trades[0],legs=(second,first))
    curves=tuple(replace(c,knots=tuple((day,1./df) for day,df in c.knots))
                  for c in req.market.curves)
    req=replace(req,portfolio=Portfolio((trade,)),
        market=replace(req.market,curves=curves,fixings={k:-v for k,v in req.market.fixings.items()}))
    book=compile_native_swap_path_book(req.portfolio.trades,req.settings,
                                       req.market.index_conventions,allow_overnight=True)
    assert not book.term_cashflows
    native=run(req)
    market=_market(req,(),{c.curve_id:c.resolve(ASOF) for c in curves},
                   overnight_coupons=book.overnight_coupons)
    oracle,_,_,_=_oracle_conditional_marks(req,market,trade,declaration)
    np.testing.assert_allclose(native.exposure.raw_cube.marks.array[0].T,oracle,atol=1e-7,rtol=1e-12)
    assert native.pricing.npvs[trade.trade_id]==pytest.approx(oracle[0,0],abs=1e-7)
    _check_exposure(req,native.simulation,native.exposure,native.xva)


def test_direct_overnight_binding_rejects_sampled_ore_grid_and_duplicate_coupon_ids():
    from hashlib import sha256
    from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
    from ingot.native_scenarios import _bindings
    from tests.unit.scenario_pricing.test_lgm_conditional_market import _market_with_moving_grid
    req,_=_single_request()
    book=compile_native_swap_path_book(req.portfolio.trades,req.settings,
                                       req.market.index_conventions,allow_overnight=True)
    market=_market(req,book.term_cashflows,{c.curve_id:c.resolve(ASOF) for c in req.market.curves},
                   overnight_coupons=book.overnight_coupons)
    bindings=_bindings(req,book.term_cashflows,market,overnight_coupons=book.overnight_coupons)
    grid=ScenarioCurveGrid(("3M","6M","1Y","2Y","5Y"),"LogLinear","FlatFwd",
                           sha256(b"overnight unsupported moving grid").hexdigest())
    sampled,_,_=_market_with_moving_grid(grid)
    with pytest.raises(ValueError,match="do not support sampled ORE conditional curve grids"):
        replace(bindings,market=sampled)
    with pytest.raises(ValueError,match="coupon identities must be unique"):
        replace(bindings,overnight_coupons=(*bindings.overnight_coupons,bindings.overnight_coupons[0]))
    collision=replace(bindings.overnight_coupons[0],leg_no=bindings.cashflows[0].leg_no,
                     cashflow_no=bindings.cashflows[0].cashflow_no)
    with pytest.raises(ValueError,match="coupon identities must be unique"):
        replace(bindings,overnight_coupons=(collision,*bindings.overnight_coupons[1:]))


def test_native_term_only_financing_consumers_cannot_silently_omit_overnight_rows():
    from ingot.native_coupon_bindings import select_native_coupon_bindings
    from ingot.native_scenarios import _bindings
    from ingot.scenario_pricing.native_financing_payments import iter_native_coupon_local_amounts
    req,_=_single_request()
    book=compile_native_swap_path_book(req.portfolio.trades,req.settings,
                                       req.market.index_conventions,allow_overnight=True)
    market=_market(req,book.term_cashflows,{c.curve_id:c.resolve(ASOF) for c in req.market.curves},
                   overnight_coupons=book.overnight_coupons)
    bindings=_bindings(req,book.term_cashflows,market,overnight_coupons=book.overnight_coupons)
    with pytest.raises(ValueError,match="cannot drop native overnight"):
        select_native_coupon_bindings(bindings,flows=bindings.cashflows)
    with pytest.raises(ValueError,match="cannot drop native overnight"):
        next(iter_native_coupon_local_amounts(bindings))


def test_overnight_only_binding_checks_source_registry_even_without_term_ledger():
    from ingot.native_coupon_bindings import bind_native_swap_paths,native_swap_fixing_days
    from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
    req,_=_single_request()
    trade=req.portfolio.trades[0]
    first=trade.legs[1]
    second=replace(first,payer=True,notional=first.notional*.8)
    trade=replace(trade,legs=(first,second))
    req=replace(req,portfolio=Portfolio((trade,)))
    registry=req.market.index_conventions
    book=compile_native_swap_path_book(req.portfolio.trades,req.settings,
                                       registry,allow_overnight=True)
    assert not book.term_cashflows
    market=_market(req,book.term_cashflows,{c.curve_id:c.resolve(ASOF) for c in req.market.curves},
                   overnight_coupons=book.overnight_coupons)
    assert market.paths.index_convention_identity==registry.identity
    kwargs=dict(flows=(),market=market,fixing_days_by_leg=native_swap_fixing_days(
        req.portfolio.trades,registry),fixings=req.market.fixings,today_fixing=req.settings.today_fixing,
        overnight_coupons=book.overnight_coupons)
    bound=bind_native_swap_paths(**kwargs,index_conventions=registry)
    assert price_lgm_swap_path_marks(bound).marks[trade.trade_id].shape[1]==len(market.paths.path_ids)
    with pytest.raises(ValueError,match="index convention registry differs"):
        bind_native_swap_paths(**kwargs)
    changed=IndexConventionRegistry({first.index:replace(registry.definitions[first.index],
                                                         settlement_days=0)})
    with pytest.raises(ValueError,match="index convention registry differs"):
        bind_native_swap_paths(**kwargs,index_conventions=changed)
