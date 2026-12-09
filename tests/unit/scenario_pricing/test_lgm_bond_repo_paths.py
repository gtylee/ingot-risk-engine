"""Established financing path marks checked independently from dated QL cashflows."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, expm1

import numpy as np
import pytest
import QuantLib as ql

from ingot import (
    AnalyticsRequest, DatedCurve, MarketConfiguration, MarketInputs,
    ModelConfiguration, NativeScenarioConfiguration, Portfolio, ValuationContext,
)
from ingot.cashflows.schedules import ScheduleTerms
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_coupon_bindings import bind_native_coupon_paths
from ingot.native_scenarios import build_native_lgm_market
from ingot.products.bond_repo import price_bond_repo
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.products.bond_terms import BondContract
from ingot.scenario_pricing.lgm_bond_repo_paths import (
    compile_lgm_bond_repo_path_plan, price_lgm_bond_repo_path_marks,
)
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams

ASOF = date(2024, 2, 29)
ISSUE = date(2024, 1, 2)
CASH_END = date(2024, 10, 2)
BOND_END = date(2026, 1, 2)
HORIZON = date(2027, 1, 2)
QDATE = ql.Date.from_date
INDEX = "GBP-LIBOR-3M"
FIXINGS = {(INDEX, ISSUE): -.027}


def schedule_terms(*, currency, end, tenor, notional, payer, rate=None,
                   index=None, spread=0., lag=2, start=ISSUE):
    calendar = "UK" if currency == "GBP" else "US"
    return ScheduleTerms(
        start=start, end=end, tenor=tenor, calendar=calendar, convention="MF",
        term_convention="MF", rule="Forward", end_of_month=False, payment_lag=lag,
        payment_calendar=calendar, payment_convention="MF",
        coupon_day_count="ACT/365F" if currency == "GBP" else "ACT/360",
        notional=notional, payer=payer, fixed_rate=rate, index_name=index, spread=spread,
    )


def repo(trade_id, *, currency="GBP", payer=True, include_security=True,
         zero=False, floating=False):
    bond = BondContract(
        trade_id=f"security-{trade_id}", security_id=f"ISIN-{trade_id}",
        currency=currency, issue_date=ISSUE, maturity_date=BOND_END,
        settlement_days=2, settlement_calendar="UK" if currency == "GBP" else "US",
        face_amount=100_000., holdings=1.75,
        reference_curve_id=f"{currency}-reference", income_curve_id=f"{currency}-income",
        redemption_per100=103.25,
        coupon_terms=None if zero else schedule_terms(
            currency=currency, end=BOND_END, tenor="6M", notional=100_000.,
            payer=False, rate=-.013, lag=1),
    )
    terms = schedule_terms(
        currency=currency, end=CASH_END, tenor="3M", notional=91_500.,
        payer=payer, rate=None if floating else -.014,
        index=INDEX if floating else None, spread=.002 if floating else 0.
    )
    return BondRepoContract(trade_id=trade_id, bond=bond, cash_leg=terms,
                            include_security_leg=include_security)


def curve(curve_id, currency, rate, *, basis):
    return DatedCurve(
        curve_id=curve_id, currency=currency, day_count="ACT/360" if basis == 360 else "ACT/365F",
        knots=tuple((day, exp(-rate * (day-ASOF).days / basis))
                    for day in (ASOF, date(2024,12,31), HORIZON)),
    )


def compile_repo(contract, **kwargs):
    return compile_lgm_bond_repo_path_plan(
        contract, asof=ASOF, cash_projection_curve_id="GBP-cash-forward"
        if contract.cash_leg.index_name else None, **kwargs)


def market_for(plans, *, omit_roles=()):
    sources = (
        curve("GBP-model", "GBP", .012, basis=360),
        curve("GBP-reference", "GBP", -.018, basis=365),
        curve("GBP-income", "GBP", -.009, basis=360),
        curve("GBP-cash-forward", "GBP", -.024, basis=365),
        curve("USD-model", "USD", .032, basis=365),
        curve("USD-reference", "USD", .027, basis=360),
        curve("USD-income", "USD", .044, basis=365),
    )
    inputs = MarketInputs(asof=ASOF, curves=sources, fixings=FIXINGS,
                         provenance="independent repo tests")
    params = {
        "GBP": LGMParams.constant(.014, .03, model_reference_date=ASOF, model_day_counter="ACT/360"),
        "USD": LGMParams.constant(.017, .04, model_reference_date=ASOF, model_day_counter="ACT/365F"),
    }
    discount_ids = {"GBP": "GBP-model", "USD": "USD-model"}
    model = ModelConfiguration(
        rate_parameters=params, model_discount_curves=discount_ids, currencies=("GBP", "USD"),
        fx_factors=(FxLgmFactor("USD", "GBP", (), (.12,)),),
        correlation=((1., .15, -.2), (.15, 1., .1), (-.2, .1, 1.)),
        measure_currency="GBP", process_clock="ACT/ACT",
    )
    events = {ASOF}
    payments = set()
    queries = set()
    roles = {}
    for plan in plans:
        payments.update(plan.payment_dates)
        queries.update(plan.query_dates)
        roles.update(plan.yield_curve_roles)
        for payment in plan.payment_dates:
            events.update(payment + timedelta(days=k) for k in (-1, 0, 1))
        for flow in plan.cashflows:
            if flow.fixing_date is not None and flow.fixing_date > ASOF:
                events.update(flow.fixing_date + timedelta(days=k) for k in (-1, 0, 1))
    request = AnalyticsRequest(
        context=ValuationContext(ASOF, "GBP"),
        portfolio=Portfolio((plans[0].contract.bond,)), market=inputs,
        market_configuration=MarketConfiguration("repo market", discount_ids, {INDEX:"GBP-cash-forward"}),
        model=model, scenario=NativeScenarioConfiguration(tuple(sorted(events)), 4, 42),
    )
    flows = tuple(flow for plan in plans for flow in plan.cashflows)
    market, _ = build_native_lgm_market(
        request, flows, {source.curve_id: source.resolve(ASOF) for source in sources},
        initial_fx_spots={"USDGBP": .79}, additional_payment_dates=tuple(payments),
        additional_curve_query_dates=tuple(queries),
        additional_yield_curves={key: value for key,value in roles.items() if key not in omit_roles},
    )
    bindings = bind_native_coupon_paths(
        flows, market, fixing_days_by_leg={key:value for plan in plans for key,value in plan.fixing_days_by_leg.items()},
        fixings=FIXINGS, today_fixing="projected",
    )
    return inputs, market, bindings


def calendar(terms):
    return ql.UnitedKingdom() if terms.calendar == "UK" else ql.UnitedStates(ql.UnitedStates.Settlement)


def native_schedule(terms):
    cal = calendar(terms)
    dates = tuple(ql.Schedule(QDATE(terms.start), QDATE(terms.end), ql.Period(terms.tenor),
        cal, ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False))
    return [(a,b,cal.advance(b,terms.payment_lag,ql.Days,ql.ModifiedFollowing))
            for a,b in zip(dates,dates[1:])]


def ql_curve(source):
    days, dfs = zip(*source.knots)
    counter = ql.Actual360() if source.day_count == "A360" else ql.Actual365Fixed()
    return ql.DiscountCurve([QDATE(day) for day in days], list(dfs), counter)


def conditional_df(initial, market, *, currency, row, path, payment):
    # Independent closed-form H(t)/zeta(t) discount equation, with initial
    # curve queried by exact dates rather than conflating the curve/model DC.
    clock = ql.ActualActual(ql.ActualActual.ISDA)
    val = market.paths.grid.calendar_dates[row]
    t = clock.yearFraction(QDATE(ASOF), QDATE(val))
    maturity = clock.yearFraction(QDATE(ASOF), payment)
    p = dict(market.spec.rate_params)[currency]
    alpha, kappa = p.alpha_values[0], p.kappa_values[0]
    h_t, h_end = (-expm1(-kappa*time)/kappa for time in (t,maturity))
    x = market.paths.rate_states[currency][row,path]
    return (initial.discount(payment) / initial.discount(QDATE(val))
            * exp(-(h_end-h_t)*x - .5*(h_end**2-h_t**2)*alpha**2*t))


def independent_oracle(contract, inputs, market):
    """Construct financing and security cashflows from QL schedules, not plan rows."""
    bond, terms = contract.bond, contract.cash_leg
    sources = {c.curve_id: ql_curve(c) for c in inputs.curves}
    cash_curve, reference_curve = sources[bond.income_curve_id], sources[bond.reference_curve_id]
    cash_periods = native_schedule(terms)
    repayment = cash_periods[-1][2]
    cash_sign = -1. if terms.payer else 1.
    security_sign = -cash_sign
    coupon_dc = ql.Actual365Fixed() if bond.currency == "GBP" else ql.Actual360()
    index = ql.GBPLibor(ql.Period("3M")) if terms.index_name else None
    security_payments = []
    if bond.coupon_terms is None:
        maturity = (ql.UnitedKingdom() if bond.currency == "GBP" else
                    ql.UnitedStates(ql.UnitedStates.Settlement)).adjust(QDATE(BOND_END))
    else:
        security_schedule = native_schedule(bond.coupon_terms)
        maturity = security_schedule[-1][2]
        for start,end,payment in security_schedule:
            ql_coupon = ql.FixedRateCoupon(payment, bond.face_amount, bond.coupon_terms.fixed_rate,
                                           coupon_dc, start,end)
            security_payments.append((payment, bond.holdings * ql_coupon.amount()))
    security_payments.append((maturity, bond.holdings*bond.face_amount*bond.redemption_per100/100.))
    dates = market.paths.grid.calendar_dates
    shape = len(dates), len(market.paths.path_ids)
    cash, security, reporting = (np.zeros(shape) for _ in range(3))
    for r, valuation in enumerate(dates):
        if QDATE(valuation) >= repayment:
            continue
        for p in market.paths.path_ids:
            def df(initial, payment, row=r):
                return conditional_df(initial,market,currency=bond.currency,row=row,path=p,payment=payment)
            cash_pv = terms.notional * df(cash_curve,repayment)
            for start,end,payment in cash_periods:
                if payment <= QDATE(valuation):
                    continue
                if index is None:
                    amount = ql.FixedRateCoupon(payment,terms.notional,terms.fixed_rate,coupon_dc,start,end).amount()
                else:
                    fixing = index.fixingDate(start).to_date()
                    if fixing < ASOF:
                        rate = inputs.fixings[(terms.index_name,fixing)]
                    else:
                        reset_row = dates.index(fixing) if fixing < valuation else r
                        value = index.valueDate(QDATE(fixing))
                        end_index = index.maturityDate(value)
                        projection = sources["GBP-cash-forward"]
                        rate = (df(projection,value,reset_row)/df(projection,end_index,reset_row)-1.) / (
                            index.dayCounter().yearFraction(value,end_index))
                    amount = terms.notional*coupon_dc.yearFraction(start,end)*(rate+terms.spread)
                cash_pv += amount*df(cash_curve,payment)
            cash[r,p] = cash_sign*cash_pv
            if contract.include_security_leg:
                security[r,p] = security_sign*sum(amount*df(reference_curve,payment)
                    for payment,amount in security_payments if payment > QDATE(valuation))
            fx = 1. if bond.currency == "GBP" else market.paths.fx_spots["USDGBP"][r,p]
            reporting[r,p] = (cash[r,p]+security[r,p])*fx
    return cash,security,reporting,repayment.to_date(),maturity.to_date()


def test_fixed_and_zero_financing_long_short_cash_only_and_foreign_termination():
    contracts = (
        repo("long-fixed",payer=True),
        repo("short-fixed",payer=False),
        repo("cash-only",payer=False,include_security=False),
        repo("foreign-zero",currency="USD",payer=True,zero=True),
    )
    plans = tuple(compile_repo(c) for c in contracts)
    inputs, market, bindings = market_for(plans)
    result = price_lgm_bond_repo_path_marks(plans,market,coupon_bindings=bindings)
    assert set(result.marks)=={c.trade_id for c in contracts}
    assert result.identity==market.paths.identity
    for plan in plans:
        contract = plan.contract
        cash,security,reporting,repayment,maturity = independent_oracle(contract,inputs,market)
        key = contract.trade_id
        np.testing.assert_allclose(result.cash_local_marks[key],cash,atol=2e-9,rtol=2e-14)
        np.testing.assert_allclose(result.security_local_marks[key],security,atol=2e-9,rtol=2e-14)
        np.testing.assert_allclose(result.marks[key],reporting,atol=2e-9,rtol=2e-14)
        assert result.repayment_dates[key]==repayment==plan.repayment_date
        assert max(plan.payment_dates)==repayment < maturity
        assert maturity not in market.paths.grid.calendar_dates
        if contract.include_security_leg:
            assert maturity in plan.query_dates
        else:
            assert plan.query_dates==() and plan.reference_curve_id not in plan.yield_curve_roles
        assert not np.any(result.marks[key][result.dates.index(repayment):])
        # t0 deterministic monetary NPV, not settlement clean/dirty price per 100.
        deterministic = price_bond_repo(contract,inputs,use_at_par_coupons_trades=False,today_fixing="projected")
        assert cash[0,0]==pytest.approx(deterministic.cash_leg_npv,abs=2e-9)
        expected_security = deterministic.security_leg_npv if contract.include_security_leg else 0.
        assert security[0,0]==pytest.approx(expected_security,abs=2e-9)
        fx = 1. if contract.currency=="GBP" else .79
        assert reporting[0,0]==pytest.approx(deterministic.signed_npv*fx,abs=2e-9)
    np.testing.assert_array_equal(result.marks["short-fixed"], -result.marks["long-fixed"])
    assert result.mark_basis["cash-only"]=="cash_only"
    with pytest.raises(ValueError):
        result.marks["long-fixed"][0,0] = 0.
    with pytest.raises(ValueError,match="terminate"):
        replace(result,repayment_dates={**result.repayment_dates,"long-fixed":result.dates[1]})


def test_term_financing_reset_frozen_and_reference_bond_lives_beyond_repo():
    contract = repo("floating",floating=True)
    plan = compile_repo(contract)
    inputs,market,bindings = market_for((plan,))
    result = price_lgm_bond_repo_path_marks((plan,),market,coupon_bindings=bindings)
    cash,security,reporting,repayment,maturity = independent_oracle(contract,inputs,market)
    np.testing.assert_allclose(result.cash_local_marks["floating"],cash,atol=2e-9,rtol=3e-14)
    np.testing.assert_allclose(result.security_local_marks["floating"],security,atol=2e-9,rtol=3e-14)
    np.testing.assert_allclose(result.marks["floating"],reporting,atol=2e-9,rtol=3e-14)
    assert result.dates[-1] < maturity
    assert FIXINGS==dict(bindings.observed_fixings)
    assert all(flow.fixing_date in result.dates for flow in plan.cashflows if flow.fixing_date>ASOF)
    deterministic = price_bond_repo(contract,inputs,cash_projection_curve_id="GBP-cash-forward",
        use_at_par_coupons_trades=False,today_fixing="projected")
    assert result.marks["floating"][0,0]==pytest.approx(deterministic.signed_npv,abs=2e-9)
    altered = replace(plan,cash_projection_curve_id="GBP-reference")
    with pytest.raises(ValueError,match="financing projection role"):
        price_lgm_bond_repo_path_marks((altered,),market,coupon_bindings=bindings)
    with pytest.raises(ValueError,match="exact-event indexed"):
        price_lgm_bond_repo_path_marks((plan,),market,coupon_bindings=replace(bindings,index_backfills={}))


def test_repo_missing_role_and_out_of_scope_terms_fail_closed():
    contract = repo("repo")
    plan = compile_repo(contract)
    _, market, bindings = market_for((plan,),omit_roles=("GBP-reference",))
    with pytest.raises(ValueError,match="yield role"):
        price_lgm_bond_repo_path_marks((plan,),market,coupon_bindings=bindings)
    with pytest.raises(UnsupportedAnalyticsError,match="established"):
        compile_lgm_bond_repo_path_plan(contract,asof=date(2024,1,1))
    with pytest.raises(UnsupportedAnalyticsError,match="established"):
        compile_lgm_bond_repo_path_plan(contract,asof=plan.repayment_date)
    with pytest.raises(ValueError,match="outer trade ID"):
        compile_repo(replace(contract,trade_id=contract.bond.trade_id))
    with pytest.raises(UnsupportedAnalyticsError,match="spread"):
        compile_repo(contract,security_spread=.001)
    with pytest.raises(UnsupportedAnalyticsError,match="at-par"):
        compile_repo(contract,use_at_par_coupons_trades=True)
    floating = replace(contract.bond,coupon_terms=replace(
        contract.bond.coupon_terms,fixed_rate=None,index_name=INDEX))
    with pytest.raises(UnsupportedAnalyticsError,match="fixed-rate"):
        compile_repo(replace(contract,bond=floating))
    with pytest.raises(ValueError,match="projection curve"):
        compile_lgm_bond_repo_path_plan(repo("float",floating=True),asof=ASOF)
    too_late = replace(contract,cash_leg=replace(contract.cash_leg,payment_lag=600))
    with pytest.raises(UnsupportedAnalyticsError,match="repayment must precede"):
        compile_repo(too_late)


def test_projected_today_financing_fixing_is_bound_once_and_frozen():
    contract = repo("today",floating=True)
    contract = replace(contract,cash_leg=replace(contract.cash_leg,start=ASOF))
    plan = compile_repo(contract)
    assert plan.cashflows[0].fixing_date == ASOF
    inputs,market,bindings = market_for((plan,))
    assert set(bindings.observed_fixings) == {(INDEX,ASOF)}
    marks = price_lgm_bond_repo_path_marks((plan,),market,coupon_bindings=bindings)
    cash,security,reporting,_,_ = independent_oracle(contract,inputs,market)
    np.testing.assert_allclose(marks.cash_local_marks["today"],cash,atol=2e-9,rtol=3e-14)
    np.testing.assert_allclose(marks.marks["today"],reporting,atol=2e-9,rtol=3e-14)
    deterministic = price_bond_repo(contract,inputs,cash_projection_curve_id="GBP-cash-forward",
                                   today_fixing="projected",use_at_par_coupons_trades=False)
    assert marks.marks["today"][0,0] == pytest.approx(deterministic.signed_npv,abs=2e-9)
