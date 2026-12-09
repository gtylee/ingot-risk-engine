"""Public dispatch and selected-market receipts for principal, CPI and G2 bonds."""
from dataclasses import replace
from datetime import date
from pathlib import Path
from runpy import run_path

import QuantLib as ql
import pytest

from ingot import (
    AnalyticsRequest, AnalyticsSelection, BondContract, BondCouponLeg, BondExercise,
    BondExCouponTerms, BondRateStep, CallableBondContract, G2CallableModel,
    InflationBondContract, InflationBondPrice, InflationCurve, MarketConfiguration,
    MarketInputs, NativeCallableBondModelSelection, NativeProductMarketInputs,
    Portfolio, PrincipalRepayment, PrincipalSchedule, ScheduleTerms, ValuationContext,
    ValuationSettings, run,
)
from ingot.errors import UnsupportedAnalyticsError, UnsupportedInputError
from ingot.products.bond import price_bond
from ingot.products.callable_bond import price_callable_bond
from ingot.products.inflation_bond import price_inflation_bond
from tests.unit.products.test_bond import flat, ql_date, ql_flat
from tests.unit.products.test_inflation_bond import inflation, market, terms


def test_native_multisegment_amortizing_bond_resolves_every_projection_and_matches_ql():
    asof, issue, transition, maturity = (
        date(2024, 12, 2), date(2025, 1, 2), date(2026, 1, 2), date(2028, 1, 2))
    face, remaining = 1_000_000., 700_000.
    currency, calendar_name = "USD", "US"
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    indices = ("USD-LIBOR-3M", "USD-LIBOR-6M")
    names = ("three-months", "six-months")
    projection_roles = dict(zip(indices, names))

    def schedule(start, end, tenor):
        return ql.Schedule(
            ql.Date.from_date(start), ql.Date.from_date(end), ql.Period(tenor), calendar,
            ql.Following, ql.Following, ql.DateGeneration.Forward, False,
        )

    ql_schedules = (schedule(issue, transition, "3M"), schedule(transition, maturity, "6M"))
    dates = tuple(s[-1].to_date() for s in ql_schedules)
    repayments = PrincipalSchedule(initial_balance=face, repayments=(
        PrincipalRepayment(effective_date=dates[0], payment_date=dates[0], amount=face-remaining),
        PrincipalRepayment(effective_date=dates[1], payment_date=dates[1], amount=remaining),
    ))

    def coupon(start, end, tenor, index, notional, spread):
        return ScheduleTerms(
            start=start, end=end, tenor=tenor, calendar=calendar_name,
            convention="Following", term_convention="Following", rule="Forward",
            end_of_month=False, payment_lag=0, payment_calendar=calendar_name,
            payment_convention="Following", coupon_day_count="ACT/360",
            notional=notional, payer=False, fixed_rate=None, index_name=index, spread=spread,
        )

    legs = (
        BondCouponLeg(terms=coupon(issue, transition, "3M", indices[0], face, .002)),
        BondCouponLeg(terms=coupon(transition, maturity, "6M", indices[1], remaining, .006),
                      rate_steps=(BondRateStep(effective_date=ql_schedules[1][2].to_date(), value=.008),)),
    )
    bond = BondContract(
        trade_id="amortizing", security_id="multi-index", currency=currency,
        issue_date=issue, maturity_date=maturity, settlement_days=2,
        settlement_calendar=calendar_name, face_amount=face, holdings=-1.5,
        reference_curve_id="ref", coupon_legs=legs, principal_schedule=repayments,
    )
    inputs = MarketInputs(asof, (
        flat(asof, "ref", currency, .022),
        flat(asof, names[0], currency, .031),
        flat(asof, names[1], currency, .051),
    ), {}, "constructed distinct reference and projection roles")
    request = AnalyticsRequest(
        context=ValuationContext(asof, currency), portfolio=Portfolio((bond,)), market=inputs,
        market_configuration=MarketConfiguration("selected", {}, projection_roles),
        settings=ValuationSettings(use_at_par_coupons_curves=True, use_at_par_coupons_trades=True),
    )
    result = run(request)
    value = result.pricing.bonds[0]
    assert result.pricing.trades[0].product_type == "Bond"
    assert value == price_bond(bond, inputs, projection_curve_ids=projection_roles)
    assert value.projection_curve_identity is None
    source = dict(result.market.curve_identities)
    assert dict(value.projection_curve_identities) == {i: source[c] for i,c in projection_roles.items()}
    assert value.outstanding_face_at_settlement == face

    # Independent actual QL step-up floating leg and notional reductions.
    with ql_date(asof):
        i3 = ql.USDLibor(ql.Period("3M"), ql_flat(asof,.031))
        i6 = ql.USDLibor(ql.Period("6M"), ql_flat(asof,.051))
        q3 = ql.IborLeg([face], ql_schedules[0], i3, ql.Actual360(), spreads=[.002])
        q6 = ql.IborLeg([remaining], ql_schedules[1], i6, ql.Actual360(), spreads=[.006,.006,.008,.008])
        oracle = ql.Bond(2, calendar, ql.Date.from_date(issue), tuple(q3)+tuple(q6))
        ql.setCouponPricer(oracle.cashflows(), ql.BlackIborCouponPricer())
        oracle.setPricingEngine(ql.DiscountingBondEngine(ql_flat(asof,.022)))
        assert value.signed_npv == pytest.approx(-1.5*oracle.NPV(), abs=1e-7)
        assert value.clean_price_per100 == pytest.approx(oracle.cleanPrice(), abs=1e-10)
        assert [c.signed_amount for c in value.cashflows] == pytest.approx(
            [-1.5*c.amount() for c in oracle.cashflows()], abs=1e-7)

    with pytest.raises(ValueError, match="missing bond projection binding"):
        replace(request, market_configuration=MarketConfiguration("missing", {}, {indices[0]: names[0]}))
    wrong_market = replace(inputs, curves=(
        *inputs.curves, flat(asof,"wrong-currency","GBP",.08)))
    with pytest.raises(ValueError, match="bond projection.*currency"):
        replace(request, market=wrong_market,
                market_configuration=MarketConfiguration("wrong", {}, {
                    indices[0]: names[0], indices[1]: "wrong-currency"}))
    changed = run(replace(request, market_configuration=MarketConfiguration(
        "shared", {}, {indices[0]: names[1], indices[1]: names[1]})))
    assert changed.pricing.npvs[bond.trade_id] != value.signed_npv


def _mixed_cpi_g2_request():
    cpi = terms("UKRPI", "GBP", "UK")
    cpi = replace(cpi, bond=replace(cpi.bond, trade_id="linked", security_id="linked-issue"))
    plain = replace(cpi.bond, trade_id="plain", security_id="plain-issue")
    callable = CallableBondContract(
        bond=replace(plain, trade_id="callable", security_id="callable-issue"),
        exercises=(BondExercise(exercise_date=date(2026,9,18), exercise_type="Call", price_per100=100.),),
    )
    nominal = market("GBP")
    curve = inflation("UKRPI","GBP")
    model = G2CallableModel(mean_reversion_a=.03, volatility_a=.01, mean_reversion_b=.07,
                            volatility_b=.008, correlation=-.35, time_steps=100)
    products = NativeProductMarketInputs(
        inflation_curves=(curve,),
        callable_models=(NativeCallableBondModelSelection(security_id=callable.security_id, model=model),),
    )
    return AnalyticsRequest(context=ValuationContext(nominal.asof,"GBP"),
        portfolio=Portfolio((plain, cpi, callable)), market=nominal,
        market_configuration=MarketConfiguration("product-roles",{},{}), product_market=products)


def test_native_mixed_cpi_and_g2_dispatch_receipts_and_cashflow_switch(monkeypatch):
    import ingot.api as api
    request = _mixed_cpi_g2_request()
    plain, cpi, callable = request.portfolio.trades
    curve = request.product_market.inflation_for(cpi)
    model = request.product_market.callable_model_for(callable)
    assert isinstance(cpi, InflationBondContract) and isinstance(curve, InflationCurve)
    original_build = api.resolve_native_curves
    builds = []
    def build_once(inputs):
        builds.append(inputs)
        return original_build(inputs)
    monkeypatch.setattr(api,"resolve_native_curves",build_once)
    result = run(request)
    assert len(builds) == 1
    assert [r.product_type for r in result.pricing.trades] == ["Bond","InflationBond","CallableBond"]
    assert list(result.pricing.npvs) == [t.trade_id for t in request.portfolio.trades]
    assert result.pricing.bonds == (price_bond(plain, request.market),)
    assert result.pricing.callable_bonds == (price_callable_bond(callable, request.market, model),)
    assert result.pricing.callable_bonds[0].valuation_method == "quantlib_g2_2f_tree"
    cpi_value = result.pricing.inflation_bonds[0]
    assert isinstance(cpi_value, InflationBondPrice)
    assert cpi_value == price_inflation_bond(cpi, request.market, curve)
    assert cpi_value.inflation_curve_identity == curve.source_identity
    assert cpi_value.outstanding_face_at_settlement == cpi.bond.face_amount
    assert not cpi_value.projection_curve_identities
    assert result.pricing.npvs[cpi.trade_id] == cpi_value.signed_npv
    assert dict(result.market.inflation_curve_identities) == {curve.curve_id: curve.source_identity}
    assert cpi_value.reference_curve_identity == dict(result.market.curve_identities)[cpi.bond.reference_curve_id]
    assert cpi_value.contractual_base_cpi != curve.base_cpi
    assert not result.pricing.cashflows  # swap rows are not synthetic CPI payments
    lean = run(replace(request, analytics=AnalyticsSelection(cashflows=False)))
    assert lean.pricing.npvs == result.pricing.npvs
    assert not lean.pricing.inflation_bonds[0].cashflows
    assert not lean.pricing.bonds[0].cashflows
    assert lean.pricing.inflation_bonds[0].inflation_curve_identity == curve.source_identity


def test_cpi_source_kind_index_currency_date_and_role_fail_closed():
    request = _mixed_cpi_g2_request()
    cpi = request.portfolio.trades[1]
    products = request.product_market
    selected = products.inflation_curves[0]

    with pytest.raises(ValueError,match="missing CPI bond inflation curve"):
        replace(request, product_market=replace(products,inflation_curves=()))
    with pytest.raises(ValueError,match="unique typed market"):
        replace(products,inflation_curves=(selected,selected))
    for other in (replace(selected,kind="YY"),inflation("EUHICPXT","EUR")):
        with pytest.raises(ValueError,match="selected ZC inflation curve"):
            replace(request,product_market=replace(products,inflation_curves=(other,)))
    wrong_date = inflation("UKRPI","GBP",asof=date(2025,6,11))
    with pytest.raises(ValueError,match="inflation curve asof"):
        replace(request,product_market=replace(products,inflation_curves=(wrong_date,)))
    with pytest.raises(ValueError,match="missing CPI bond inflation curve"):
        replace(request,portfolio=Portfolio((replace(cpi,inflation_curve_id="unselected"),)))
    with pytest.raises(TypeError,match="G2CallableModel"):
        NativeCallableBondModelSelection("bad", object())


@pytest.mark.parametrize("analytics",[AnalyticsSelection(simulation=True),
    AnalyticsSelection(exposure=True),AnalyticsSelection(xva=True),AnalyticsSelection(sensitivity=True)])
def test_cpi_nonpricing_analytics_fail_before_market_build(analytics,monkeypatch):
    import ingot.api as api
    request = _mixed_cpi_g2_request()
    cpi_only = replace(request,portfolio=Portfolio((request.portfolio.trades[1],)),analytics=analytics)
    monkeypatch.setattr(api,"resolve_native_curves",lambda _: pytest.fail("unsupported analytics built market"))
    with pytest.raises(UnsupportedAnalyticsError,match="deterministic pricing only"):
        run(cpi_only)


def _extended_terms(bond, mode):
    if mode == "principal":
        return replace(bond,principal_schedule=PrincipalSchedule(bond.face_amount,(
            PrincipalRepayment(bond.maturity_date,bond.maturity_date,bond.face_amount),)))
    if mode == "segments":
        return replace(bond,coupon_terms=None,coupon_legs=(BondCouponLeg(bond.coupon_terms),))
    return replace(bond,ex_coupon_terms=BondExCouponTerms("2D",bond.settlement_calendar,"Following"))


@pytest.mark.parametrize("mode",["principal","segments","ex-coupon"])
def test_constant_face_optional_wrappers_refuse_extended_cashflow_terms(mode):
    request = _mixed_cpi_g2_request()
    cpi, callable = request.portfolio.trades[1:]
    convertible = run_path(str(Path(__file__).resolve().parents[3] /
        "examples/native_optional_bonds.py"))["build_request"]().portfolio.trades[3]
    for wrapper in (cpi, callable, convertible):
        changed = _extended_terms(wrapper.bond,mode)
        with pytest.raises((ValueError,UnsupportedInputError),match="constant-face, single-leg, non-ex-coupon"):
            replace(wrapper,bond=changed)


@pytest.mark.parametrize("rule_name",["CPR","PSA","Refinancing"])
def test_native_mbs_explicit_prepayment_and_discount_role(rule_name):
    from ingot import (MbsPoolContract, MbsPrice, MbsConstantCPR, MbsPSA,
                       MbsRefinancingCPR, NativeMbsSecuritySettings)
    from ingot.products.mbs import price_mbs
    from tests.unit.products.test_mbs import pool, market as mbs_market

    rules = {
        "CPR": MbsConstantCPR(annual_cpr=.12),
        "PSA": MbsPSA(multiplier=1.5),
        "Refinancing": MbsRefinancingCPR(mortgage_rate=.03,base_cpr=.04,
            incentive_sensitivity=2.,min_cpr=.01,max_cpr=.15),
    }
    contract = pool(prepayment=rules[rule_name],holdings=-2.)
    assert isinstance(contract,MbsPoolContract)
    nominal = mbs_market()
    plain = BondContract(
        trade_id="zero-bond",security_id="zero-security",currency=contract.currency,
        issue_date=nominal.asof,maturity_date=date(2027,1,29),settlement_days=0,
        settlement_calendar="UK",face_amount=100000.,holdings=1.,
        reference_curve_id=contract.discount_curve_id)
    products = NativeProductMarketInputs(mbs_security=(
        NativeMbsSecuritySettings(security_id=contract.security_id,discount_spread=.002),))
    request = AnalyticsRequest(
        context=ValuationContext(nominal.asof,contract.currency),
        portfolio=Portfolio((plain,contract)),market=nominal,
        market_configuration=MarketConfiguration("explicit",{},{}),product_market=products)
    result = run(request)
    assert [trade.product_type for trade in result.pricing.trades] == ["Bond","MBS"]
    assert len(result.pricing.mbs_pools)==1 and isinstance(result.pricing.mbs_pools[0],MbsPrice)
    value = result.pricing.mbs_pools[0]
    assert value == price_mbs(contract,nominal,discount_spread=.002)
    assert value.discount_curve_identity == dict(result.market.curve_identities)[contract.discount_curve_id]
    assert value.discount_curve_identity == result.pricing.bonds[0].reference_curve_identity
    assert value.signed_principal == contract.holdings*contract.outstanding_face
    assert value.discount_spread == .002
    with pytest.raises(ValueError,match="cash bonds do not use MBS"):
        replace(request,product_market=NativeProductMarketInputs(mbs_security=(
            NativeMbsSecuritySettings(plain.security_id,.002),)))
    assert value.prepayment == rules[rule_name]
    assert value.cashflows[-1].closing_face == 0.
    assert result.pricing.npvs[contract.trade_id] == value.signed_npv
    lean = run(replace(request,analytics=AnalyticsSelection(cashflows=False)))
    assert lean.pricing.npvs == result.pricing.npvs
    assert not lean.pricing.mbs_pools[0].cashflows
    assert lean.pricing.mbs_pools[0].principal_schedule == value.principal_schedule
    # Repricing a discount curve is separate from refinancing assumptions.
    shifted = run(replace(request,market=mbs_market(rate=.055))).pricing.mbs_pools[0]
    assert shifted.signed_npv != value.signed_npv
    assert shifted.principal_schedule == value.principal_schedule
    if rule_name == "Refinancing":
        high_rate = replace(contract,prepayment=replace(contract.prepayment,mortgage_rate=.07))
        changed = run(replace(request,portfolio=Portfolio((plain,high_rate)))).pricing.mbs_pools[0]
        assert changed.weighted_average_life_years > value.weighted_average_life_years
        assert changed.principal_schedule != value.principal_schedule


def test_mbs_explicit_source_and_advanced_analytics_rejection(monkeypatch):
    import ingot.api as api
    from ingot import NativeBondSecuritySettings, NativeMbsSecuritySettings
    from tests.unit.products.test_mbs import pool, market as mbs_market

    contract = pool()
    nominal = mbs_market()
    request = AnalyticsRequest(
        context=ValuationContext(nominal.asof,contract.currency),
        portfolio=Portfolio((contract,)),market=nominal,
        market_configuration=MarketConfiguration("explicit",{},{}))
    with pytest.raises(ValueError,match="MBS discount.*currency"):
        replace(request,portfolio=Portfolio((replace(contract,discount_curve_id="missing"),)))
    with pytest.raises(ValueError,match="MBS discount.*currency"):
        replace(request,market=mbs_market(currency="USD"))
    with pytest.raises(ValueError,match="balance date"):
        replace(request,portfolio=Portfolio((replace(contract,balance_date=date(2025,1,30)),)))
    with pytest.raises(TypeError,match="explicit supported prepayment"):
        replace(contract,prepayment=None)
    with pytest.raises(ValueError,match="ordinary bond security"):
        replace(request,product_market=NativeProductMarketInputs(
            bond_security=(NativeBondSecuritySettings(contract.security_id,.01),)))
    mbs_settings = NativeMbsSecuritySettings(contract.security_id,.002)
    with pytest.raises(ValueError,match="unique typed market"):
        NativeProductMarketInputs(mbs_security=(mbs_settings,mbs_settings))
    monkeypatch.setattr(api,"resolve_native_curves",lambda _: pytest.fail("unsupported MBS built market"))
    with pytest.raises(UnsupportedAnalyticsError,match="deterministic pricing only"):
        run(replace(request,analytics=AnalyticsSelection(xva=True)))
