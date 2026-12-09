"""Independent QL dated bond repricing on the shared native exact-event paths."""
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
from ingot.products.bond import price_bond
from ingot.products.bond_terms import BondContract, BondCouponLeg, BondExCouponTerms, BondRateStep
from ingot.products.principal_schedule import PrincipalRepayment, PrincipalSchedule
from ingot.scenario_pricing.lgm_bond_paths import (
    compile_lgm_bond_path_plan, price_lgm_bond_path_marks,
)
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams

ASOF = date(2024, 2, 29)
ISSUE = date(2024, 1, 2)
MATURITY = date(2025, 7, 2)
HORIZON = date(2026, 1, 2)
INDEX = "GBP-LIBOR-3M"
DISCOUNT = "sterling-model"
PROJECTION = "sterling-projection"
INCOME = "independent-income"
USD_DISCOUNT = "dollar-model"
USD_PROJECTION = "dollar-term-projection"
USD_INDEX = "USD-LIBOR-3M"
FACE = 137_500.
HISTORICAL = {
    (INDEX, ISSUE): -.027,
    (USD_INDEX, ql.USDLibor(ql.Period("3M")).fixingDate(ql.Date.from_date(ISSUE)).to_date()): .049,
}
PROJECTIONS = {INDEX: PROJECTION, USD_INDEX: USD_PROJECTION}
QDATE = ql.Date.from_date


def _terms(*, index=None, rate=.031, spread=0., start=ISSUE, payment_lag=2, currency="GBP"):
    calendar = "UK" if currency == "GBP" else "US"
    return ScheduleTerms(
        start=start, end=MATURITY, tenor="3M", calendar=calendar, convention="MF",
        term_convention="MF", rule="Forward", end_of_month=False,
        payment_lag=payment_lag, payment_calendar=calendar, payment_convention="MF",
        coupon_day_count="ACT/365F" if currency == "GBP" else "ACT/360", notional=FACE, payer=False,
        fixed_rate=rate if index is None else None, index_name=index, spread=spread,
    )


def _contract(trade_id, *, terms=None, currency="GBP", holdings=1.75):
    return BondContract(
        trade_id=trade_id, security_id="security-" + trade_id, currency=currency,
        issue_date=ISSUE, maturity_date=MATURITY, settlement_days=2,
        settlement_calendar="UK" if currency == "GBP" else "US",
        face_amount=FACE, holdings=holdings,
        reference_curve_id=DISCOUNT if currency == "GBP" else USD_DISCOUNT,
        coupon_terms=terms, redemption_per100=102.5, income_curve_id=INCOME if currency == "GBP" else None,
    )


def _calendar(terms):
    return ql.UnitedKingdom() if terms.calendar == "UK" else ql.UnitedStates(ql.UnitedStates.Settlement)


def _schedule(terms):
    return tuple(ql.Schedule(
        QDATE(terms.start), QDATE(terms.end), ql.Period(terms.tenor), _calendar(terms),
        ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False))


def _payment(accrual_end, terms):
    return _calendar(terms).advance(accrual_end, terms.payment_lag, ql.Days,
                                      ql.ModifiedFollowing)


def _amortising(trade_id, *, index=None, holdings=-1.25):
    terms = _terms(index=index, rate=.031, spread=.002 if index else 0.)
    schedule = _schedule(terms)
    # Known reduction/step on separate adjusted coupon boundaries.
    reductions = ((schedule[2], 37_500., 101.), (schedule[-1], 100_000., 103.))
    principal = PrincipalSchedule(FACE, tuple(
        PrincipalRepayment(day.to_date(), _payment(day, terms).to_date(), amount, redemption)
        for day, amount, redemption in reductions))
    step = .007 if index else -.012
    contract = replace(_contract(trade_id, holdings=holdings),
        coupon_legs=(BondCouponLeg(terms, (BondRateStep(schedule[3].to_date(), step),)),),
        principal_schedule=principal, redemption_per100=100.)
    return contract


def _dated_curve(identifier, currency, rate, day_count):
    divisor = 360 if day_count == "ACT/360" else 365
    days = (ASOF, date(2024, 12, 31), HORIZON)
    return DatedCurve(identifier, currency, tuple(
        (day, exp(-rate * (day - ASOF).days / divisor)) for day in days), day_count)


def _initial_curves():
    return (
        _dated_curve(DISCOUNT, "GBP", -.011, "ACT/360"),
        _dated_curve(PROJECTION, "GBP", -.024, "ACT/365F"),
        _dated_curve(INCOME, "GBP", .09, "ACT/365F"),
        _dated_curve(USD_DISCOUNT, "USD", .031, "ACT/365F"),
        _dated_curve(USD_PROJECTION, "USD", .043, "ACT/360"),
    )


def _compile(bond, **kwargs):
    return compile_lgm_bond_path_plan(
        bond, asof=ASOF, model_discount_curve_id=bond.reference_curve_id,
        projection_curve_ids={name: PROJECTIONS.get(name, PROJECTION) for name in bond.floating_indices}, **kwargs)


def _market(plans, *, path_count=4):
    curves = _initial_curves()
    dated = MarketInputs(ASOF, curves, HISTORICAL, "independent bond-path test")
    rate_parameters = {
        code: LGMParams.constant(alpha, kappa, model_reference_date=ASOF, model_day_counter=clock)
        for code, alpha, kappa, clock in (
            ("GBP", .014, .03, "ACT/360"), ("USD", .018, .045, "ACT/365F"))
    }
    discount_ids = {"GBP": DISCOUNT, "USD": USD_DISCOUNT}
    model = ModelConfiguration(
        rate_parameters=rate_parameters, model_discount_curves=discount_ids,
        currencies=("GBP", "USD"), fx_factors=(FxLgmFactor("USD", "GBP", (), (.12,)),),
        correlation=((1., .2, .15), (.2, 1., -.1), (.15, -.1, 1.)),
        measure_currency="GBP", process_clock="ACT/ACT",
    )
    # Explicit observation dates surround the first future reset and payment.
    events = {ASOF, date(2025, 8, 1)}
    for plan in plans:
        for flow in plan.cashflows:
            if flow.fixing_date is not None and flow.fixing_date > ASOF:
                events.update(flow.fixing_date + timedelta(days=k) for k in (-1, 0, 1))
        for payment in plan.payment_dates:
            events.update(payment + timedelta(days=k) for k in (-1, 0, 1))
    request = AnalyticsRequest(
        ValuationContext(ASOF, "GBP"), Portfolio((_contract("placeholder"),)),
        dated, MarketConfiguration("common-bond-market", discount_ids, PROJECTIONS),
        model=model, scenario=NativeScenarioConfiguration(tuple(sorted(events)), path_count, 42),
    )
    flows = tuple(flow for plan in plans for flow in plan.cashflows)
    market, _ = build_native_lgm_market(request, flows,
        {curve.curve_id: curve.resolve(ASOF) for curve in curves},
        initial_fx_spots={"USDGBP": .79},
        additional_payment_dates=tuple(day for plan in plans for day in plan.payment_dates))
    bindings = (bind_native_coupon_paths(
        flows, market,
        fixing_days_by_leg={key: value for plan in plans for key, value in plan.fixing_days_by_leg.items()},
        fixings=HISTORICAL, today_fixing="projected") if flows else None)
    return dated, market, bindings


def _initial_ql_curve(curve):
    days, discounts = zip(*curve.knots)
    counter = ql.Actual360() if curve.day_count == "A360" else ql.Actual365Fixed()
    return ql.DiscountCurve([QDATE(day) for day in days], list(discounts), counter)


def _conditional_ql_curve(initial, market, currency, row, path, future_dates):
    """Independent closed-form conditional discount nodes, not market methods."""
    value = market.paths.grid.calendar_dates[row]
    process_clock = ql.ActualActual(ql.ActualActual.ISDA)
    params = dict(market.spec.rate_params)[currency]
    alpha, kappa = params.alpha_values[0], params.kappa_values[0]
    t = process_clock.yearFraction(QDATE(ASOF), QDATE(value))
    x = market.paths.rate_states[currency][row, path]
    h_t = -expm1(-kappa*t)/kappa
    days = sorted({value, HORIZON, *(day for day in future_dates if day > value)})
    discounts = []
    for day in days:
        maturity = process_clock.yearFraction(QDATE(ASOF), QDATE(day))
        h_maturity = -expm1(-kappa*maturity)/kappa
        discounts.append(initial.discount(QDATE(day))/initial.discount(QDATE(value)) *
            exp(-(h_maturity-h_t)*x - .5*(h_maturity**2-h_t**2)*alpha**2*t))
    return ql.DiscountCurve([QDATE(day) for day in days], discounts, ql.Actual365Fixed())


def _oracle(bond, dated, market, *, amortising=False):
    """Actual QL coupon amounts and principal payments on each conditional row.

    Reconstruct independently from contract dates and fixture's explicit step
    and repayment terms. Historical/realised fixings are installed causally.
    No INGOT coupon plan, forward, cashflow mark or path binding is used.
    """
    ql_settings = ql.Settings.instance()
    old_date, old_par = ql_settings.evaluationDate, ql.IborCoupon.usingAtParCoupons()
    old_today_policy = ql_settings.enforcesTodaysHistoricFixings
    index_factory = ql.GBPLibor if bond.currency == "GBP" else ql.USDLibor
    index_template = index_factory(ql.Period("3M"))
    old_fixings = tuple(zip(index_template.timeSeries().dates(), index_template.timeSeries().values()))
    terms = bond.resolved_coupon_legs[0].terms if bond.resolved_coupon_legs else None
    schedule = _schedule(terms) if terms else ()
    periods = [(start, end, _payment(end, terms)) for start, end in zip(schedule, schedule[1:])]
    principal = (
        ((_payment(schedule[2], terms), 37_500.*1.01),
         (_payment(schedule[-1], terms), 100_000.*1.03)) if amortising else
        ((_payment(schedule[-1], terms) if terms else QDATE(MATURITY), FACE*1.025),)
    )
    is_float = terms is not None and terms.index_name is not None
    accrual_clock = ql.Actual365Fixed() if bond.currency == "GBP" else ql.Actual360()
    projection_dates = []
    fixing_dates = set()
    if is_float:
        for start, _, _ in periods:
            fixing = index_template.fixingDate(start)
            value = index_template.valueDate(fixing)
            maturity = index_template.maturityDate(value)
            fixing_dates.add(fixing)
            projection_dates.extend((value.to_date(), maturity.to_date()))
    payment_dates = [pay.to_date() for _, _, pay in periods] + [pay.to_date() for pay, _ in principal]
    source_curves = {curve.curve_id: _initial_ql_curve(curve) for curve in dated.curves}
    dates = market.paths.grid.calendar_dates
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    try:
        ql.IborCoupon.createIndexedCoupons()
        ql_settings.enforcesTodaysHistoricFixings = False
        for path in range(len(market.paths.path_ids)):
            index_template.clearFixings()
            if is_float:
                for (name, fixing_date), observed in HISTORICAL.items():
                    if name == terms.index_name and QDATE(fixing_date) in fixing_dates:
                        index_template.addFixing(QDATE(fixing_date), observed)
            for row, day in enumerate(dates):
                ql_settings.evaluationDate = QDATE(day)
                disc = _conditional_ql_curve(source_curves[bond.reference_curve_id], market,
                    bond.currency, row, path, payment_dates)
                if is_float:
                    proj = _conditional_ql_curve(source_curves[PROJECTIONS[terms.index_name]], market,
                        bond.currency, row, path, projection_dates)
                    index = index_factory(ql.Period("3M"), ql.YieldTermStructureHandle(proj))
                    if QDATE(day) in fixing_dates:
                        index.addFixing(QDATE(day), index.fixing(QDATE(day), True))
                total = 0.
                for n, (start, end, pay) in enumerate(periods):
                    if pay <= QDATE(day):
                        continue
                    nominal = 100_000. if amortising and n >= 2 else FACE
                    rate = terms.spread if is_float else terms.fixed_rate
                    if amortising and n >= 3:
                        rate = .007 if is_float else -.012
                    if is_float:
                        coupon = ql.IborCoupon(pay, nominal, start, end, index.fixingDays(),
                            index, 1., rate, ql.Date(), ql.Date(), accrual_clock, False)
                        ql.setCouponPricer([coupon], ql.BlackIborCouponPricer())
                    else:
                        coupon = ql.FixedRateCoupon(pay, nominal, rate,
                                                   accrual_clock, start, end)
                    total += coupon.amount() * disc.discount(pay)
                for pay, amount in principal:
                    if pay > QDATE(day):
                        total += ql.SimpleCashFlow(amount, pay).amount() * disc.discount(pay)
                if bond.currency == "USD":
                    total *= market.paths.fx_spots["USDGBP"][row, path]
                result[row, path] = bond.holdings * total
    finally:
        index_template.clearFixings()
        if old_fixings:
            index_template.addFixings([day for day, _ in old_fixings], [v for _, v in old_fixings])
        ql_settings.evaluationDate = old_date
        ql_settings.enforcesTodaysHistoricFixings = old_today_policy
        (ql.IborCoupon.createAtParCoupons if old_par else ql.IborCoupon.createIndexedCoupons)()
    return result


def test_bond_paths_match_independent_ql_before_on_after_reset_and_payment():
    bonds = (
        _contract("fixed-long", terms=_terms()),
        _contract("floating", terms=_terms(index=INDEX, spread=.002)),
        _contract("zero-foreign", currency="USD", holdings=-2.3),
        _amortising("stepped-fixed"),
        _amortising("stepped-frn", index=INDEX),
        _contract("today-fixing", terms=_terms(index=INDEX, spread=.001, start=ASOF)),
        _contract("foreign-frn", currency="USD", holdings=-.7,
                  terms=_terms(index=USD_INDEX, spread=.004, currency="USD")),
    )
    plans = tuple(_compile(bond) for bond in bonds)
    dated, market, bindings = _market(plans)
    result = price_lgm_bond_path_marks(plans, market, coupon_bindings=bindings)
    assert result.identity == market.paths.identity
    assert result.model_spec_fingerprint == market.paths.model_spec_fingerprint
    assert result.dates == market.paths.grid.calendar_dates
    assert tuple(result.marks) == tuple(bond.trade_id for bond in bonds)
    for i, (bond, plan) in enumerate(zip(bonds, plans, strict=True)):
        actual = result.marks[bond.trade_id]
        expected = _oracle(bond, dated, market, amortising=i in (3, 4))
        np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-8,
                                   err_msg=bond.trade_id)
        oracle = price_bond(
            bond, dated, projection_curve_ids={k: PROJECTIONS[k] for k in bond.floating_indices},
            today_fixing="projected", use_at_par_coupons_curves=False,
            use_at_par_coupons_trades=False)
        conversion = .79 if bond.currency == "USD" else 1.
        np.testing.assert_allclose(actual[0], oracle.signed_npv*conversion, rtol=0., atol=3e-8)
        assert np.max(np.ptp(actual, axis=1)) > 100.
        assert np.all(actual[result.dates.index(plan.payment_dates[-1]):] == 0.)
        assert not actual.flags.writeable
    assert [row.notional for row in plans[3].cashflows] == [FACE, FACE, 100_000., 100_000., 100_000., 100_000.]
    assert [row.fixed_rate for row in plans[3].cashflows] == [.031, .031, .031, -.012, -.012, -.012]
    assert [row.spread for row in plans[4].cashflows] == [.002, .002, .002, .007, .007, .007]
    assert [row.amount for row in plans[3].principal_payments] == [37_875., 103_000.]


def test_principal_only_long_short_zero_holdings_and_t0_full_value():
    base = _contract("zero", holdings=1.0)
    bonds = (base, replace(base, trade_id="short", holdings=-1.0),
             replace(base, trade_id="none", holdings=0.0))
    plans = tuple(map(_compile, bonds))
    _, market, bindings = _market(plans)
    assert bindings is None
    result = price_lgm_bond_path_marks(plans, market, coupon_bindings=None)
    np.testing.assert_array_equal(result.marks["short"], -result.marks["zero"])
    np.testing.assert_array_equal(result.marks["none"], 0.)
    assert result.marks["zero"][0,0] > FACE*1.025  # negative discount rate, not par quote
    assert result.marks["zero"][-1,0] == 0.


def test_bond_path_scope_and_exact_binding_fail_closed():
    bond = _contract("floating", terms=_terms(index=INDEX))
    plan = _compile(bond)
    for changes, match in (
        ({"security_spread": .001}, "security spread"),
        ({"use_at_par_coupons_trades": True}, "indexed"),
    ):
        with pytest.raises(UnsupportedAnalyticsError, match=match):
            _compile(bond, **changes)
    for invalid, match in (
        (replace(bond, credit_curve_id="issuer-credit"), "issuer hazard"),
        (replace(bond, ex_coupon_terms=BondExCouponTerms("2D", "UK", "MF")), "ex-coupon"),
        (replace(bond, coupon_terms=_terms(index="GBP-SONIA")), "overnight"),
        (replace(_contract("unissued"), issue_date=ASOF+timedelta(days=1)), "issued, live"),
    ):
        with pytest.raises(UnsupportedAnalyticsError, match=match):
            _compile(invalid)
    with pytest.raises(UnsupportedAnalyticsError, match="issued, live"):
        compile_lgm_bond_path_plan(_contract("matured"), asof=HORIZON,
                                  model_discount_curve_id=DISCOUNT, projection_curve_ids={})
    with pytest.raises(UnsupportedAnalyticsError, match="reference curve"):
        compile_lgm_bond_path_plan(bond, asof=ASOF,
            model_discount_curve_id="other", projection_curve_ids={INDEX:PROJECTION})
    with pytest.raises(ValueError, match="every contractual floating index"):
        compile_lgm_bond_path_plan(bond, asof=ASOF,
            model_discount_curve_id=DISCOUNT, projection_curve_ids={})
    _, market, bindings = _market((plan,))
    with pytest.raises(ValueError, match="exact-event"):
        price_lgm_bond_path_marks((plan,), market,
                                  coupon_bindings=replace(bindings, index_backfills={}))
    with pytest.raises(ValueError, match="projection role"):
        price_lgm_bond_path_marks((replace(plan, projection_curve_ids={INDEX:"other"}),),
                                  market, coupon_bindings=bindings)
    with pytest.raises(ValueError, match="unique"):
        price_lgm_bond_path_marks((plan, plan), market, coupon_bindings=bindings)
    with pytest.raises(ValueError, match="exactly"):
        price_lgm_bond_path_marks((plan,), market, coupon_bindings=None)
    with pytest.raises(ValueError, match="missing historical"):
        bind_native_coupon_paths(plan.cashflows, market,
                                 fixing_days_by_leg=plan.fixing_days_by_leg,
                                 fixings={}, today_fixing="projected")
