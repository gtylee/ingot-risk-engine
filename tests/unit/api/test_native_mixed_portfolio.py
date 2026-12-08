"""Native mixed portfolio dispatch retains typed market and product results."""
from dataclasses import replace
from datetime import date
from pathlib import Path
from runpy import run_path
import QuantLib as ql
import pytest

from ingot import (
    AnalyticsSelection, BondCreditTerms, MarketConfiguration,
    NativeBondSecuritySettings, NativeProductMarketInputs, Portfolio, run,
)
from ingot.credit import HazardRateNodes
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.bond import price_bond
from ingot.products.equity_option import price_equity_option

# Exercise the maintained runnable example's exact public construction path,
# without adding the repository root to the Python import environment.
build_request = run_path(str(Path(__file__).resolve().parents[3]
                             / "examples/native_mixed_portfolio.py"))["build_request"]


def _curve(curve):
    dates, values = zip(*curve.knots)
    dc = ql.Actual360() if curve.day_count == "A360" else ql.Actual365Fixed()
    return ql.YieldTermStructureHandle(
        ql.DiscountCurve([ql.Date.from_date(day) for day in dates], list(values), dc))


def _independent_ql_values(req, common):
    """Check the new product prices against independent QL instrument engines."""
    bond, option = req.portfolio.trades[1:3]
    selected = req.product_market.equities[0]
    old = ql.Settings.instance().evaluationDate
    old_include = ql.Settings.instance().includeReferenceDateEvents
    qd = ql.Date.from_date
    try:
        ql.Settings.instance().evaluationDate = qd(req.context.asof)
        ql.Settings.instance().includeReferenceDateEvents = False
        schedule = ql.Schedule(qd(bond.issue_date), qd(bond.maturity_date), ql.Period("6M"),
            ql.UnitedKingdom(), ql.ModifiedFollowing, ql.ModifiedFollowing,
            ql.DateGeneration.Forward, False)
        instrument = ql.FixedRateBond(bond.settlement_days, bond.face_amount, schedule,
            [bond.coupon_terms.fixed_rate], ql.Actual365Fixed(), ql.ModifiedFollowing,
            bond.redemption_per100, qd(bond.issue_date), ql.UnitedKingdom())
        instrument.setPricingEngine(ql.DiscountingBondEngine(_curve(common[bond.reference_curve_id])))
        bond_npv, clean, dirty = (bond.holdings * instrument.NPV(),
                                  instrument.cleanPrice(), instrument.dirtyPrice())
        black_vol = ql.BlackConstantVol(qd(req.context.asof), ql.NullCalendar(),
            selected.volatility_points[0].volatility, ql.ActualActual(ql.ActualActual.ISDA))
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(selected.spot.value)),
            _curve(common[selected.dividend_curve_id]), _curve(common[selected.discount_curve_id]),
            ql.BlackVolTermStructureHandle(black_vol))
        exercise = ql.EuropeanExercise(qd(option.expiry))
        instrument = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, option.strike), exercise)
        instrument.setPricingEngine(ql.AnalyticEuropeanEngine(process))
        return bond_npv, clean, dirty, option.quantity * option.position * instrument.NPV()
    finally:
        ql.Settings.instance().evaluationDate = old
        ql.Settings.instance().includeReferenceDateEvents = old_include


def test_mixed_portfolio_uses_one_market_build_and_existing_kernels(monkeypatch):
    import ingot.api as api
    request = build_request()
    price_bond_calls, price_option_calls, build_calls = [], [], []
    original_bond, original_equity, original_build = (
        api.price_native_bond, api.price_native_equity, api.resolve_native_curves)

    def bond_count(request, contract, market):
        price_bond_calls.append(contract.trade_id)
        return original_bond(request, contract, market)

    def equity_count(request, contract, curves):
        price_option_calls.append(contract.trade_id)
        return original_equity(request, contract, curves)

    def build_count(market):
        build_calls.append(market)
        return original_build(market)

    monkeypatch.setattr(api, "price_native_bond", bond_count)
    monkeypatch.setattr(api, "price_native_equity", equity_count)
    monkeypatch.setattr(api, "resolve_native_curves", build_count)
    result = run(request)
    assert len(build_calls) == 1
    assert price_bond_calls == ["bond"] and price_option_calls == ["call"]
    assert [row.trade_id for row in result.pricing.trades] == ["swap", "bond", "call"]
    assert [row.product_type for row in result.pricing.trades] == ["Swap", "Bond", "EquityOption"]
    assert {row.trade_id for row in result.pricing.cashflows} == {"swap"}
    common = {curve.curve_id: curve for curve in result.market.built_curves}
    bond, option = result.pricing.bonds[0], result.pricing.equity_options[0]
    built = replace(request.market, curves=tuple(common.values()))
    direct_bond = price_bond(request.portfolio.trades[1], built,
        use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades)
    direct_equity = price_equity_option(request.portfolio.trades[2],
        request.product_market.equities[0].resolve(request.portfolio.trades[2], common))
    assert bond == direct_bond and option == direct_equity
    assert bond.cashflows[-1].flow_type == "Redemption"
    assert tuple(row.curve_id for row in result.market.curve_calibrations) == ("discount",)
    assert bond.reference_curve_identity == option.market.discount_source_identity == dict(
        result.market.curve_identities)["discount"]
    ql_bond_npv, clean, dirty, ql_option = _independent_ql_values(request, common)
    assert bond.signed_npv == pytest.approx(ql_bond_npv, abs=1e-8)
    assert bond.clean_price_per100 == pytest.approx(clean, abs=1e-10)
    assert bond.dirty_price_per100 == pytest.approx(dirty, abs=1e-10)
    assert option.npv == pytest.approx(ql_option, abs=1e-9)
    assert result.pricing.npvs["call"] == option.npv
    assert result.pricing.npvs["bond"] == bond.signed_npv


def test_native_floating_credit_bond_and_multiple_equity_volatility_points():
    request = build_request()
    asof = request.context.asof
    swap, fixed, call = request.portfolio.trades
    floating = replace(fixed,
        trade_id="frn", security_id="spread-bond", holdings=-2.,
        credit_curve_id="credit-obligor", income_curve_id="projection",
        coupon_terms=replace(fixed.coupon_terms, tenor="3M", fixed_rate=None,
                             index_name="GBP-LIBOR-3M", spread=.002, fixing_days=0))
    put = replace(call, trade_id="put", option_type="Put", strike=110., position=-1)
    equity = request.product_market.equities[0]
    vol2 = replace(equity.volatility_points[0], quote_id="other-strike", strike=110., volatility=.32)
    equity = replace(equity, volatility_points=(*equity.volatility_points, vol2))
    hazard = HazardRateNodes("credit-obligor", asof, "ACT/365F",
        (asof, date(2028, 6, 1)), (.04, .04), "error", "constructed credit")
    credit = BondCreditTerms("credit-obligor", hazard, .4)
    security = NativeBondSecuritySettings("spread-bond", .003, False, "1M")
    market = NativeProductMarketInputs((credit,), (security,), (equity,))
    request = replace(request, portfolio=Portfolio((put, floating, swap, call)),
                      product_market=market)
    result = run(request)
    common = {curve.curve_id: curve for curve in result.market.built_curves}
    resolved = replace(request.market, curves=tuple(common.values()))
    bond = result.pricing.bonds[0]
    direct = price_bond(floating, resolved, projection_curve_id="projection",
        credit=credit, security_spread=.003, spread_on_income_curve=False,
        recovery_timestep="1M", use_at_par_coupons_curves=False, use_at_par_coupons_trades=False)
    assert bond == direct
    assert bond.signed_recovery_npv < 0 and bond.credit_curve_id == credit.credit_curve_id
    assert bond.projection_curve_identity == dict(result.market.curve_identities)["projection"]
    assert {row.trade_id: row.market.volatility.quote_id for row in result.pricing.equity_options} == {
        "put": "other-strike", "call": "vol"}
    assert [row.trade_id for row in result.pricing.trades] == ["put", "frn", "swap", "call"]
    npv_only = run(replace(request, analytics=AnalyticsSelection(cashflows=False)))
    assert npv_only.pricing.npvs == result.pricing.npvs
    assert not npv_only.pricing.cashflows and not npv_only.pricing.bonds[0].cashflows
    assert npv_only.pricing.equity_options == result.pricing.equity_options


@pytest.mark.parametrize("selection", [
    AnalyticsSelection(simulation=True),
    AnalyticsSelection(exposure=True),
    AnalyticsSelection(xva=True),
    AnalyticsSelection(sensitivity=True),
])
def test_non_swap_advanced_analytics_reject_before_market_build(selection, monkeypatch):
    import ingot.api as api
    monkeypatch.setattr(api, "resolve_native_curves",
                         lambda _: pytest.fail("unsupported analytics cannot build a market"))
    with pytest.raises(UnsupportedAnalyticsError, match="deterministic pricing only"):
        run(replace(build_request(), analytics=selection))


def test_product_specific_missing_role_and_mismatched_currency_fail_closed():
    request = build_request()
    swap, bond, option = request.portfolio.trades
    with pytest.raises(ValueError, match="missing equity market"):
        replace(request, product_market=NativeProductMarketInputs())
    with pytest.raises(ValueError, match="exact expiry/strike"):
        replace(request, portfolio=Portfolio((replace(option, strike=101.),)))
    with pytest.raises(ValueError, match="reference"):
        replace(request, portfolio=Portfolio((replace(bond, reference_curve_id="missing"),)))
    with pytest.raises(ValueError, match="credit curve"):
        replace(request, portfolio=Portfolio((replace(bond, credit_curve_id="missing"),)))
    with pytest.raises(ValueError, match="reporting currency"):
        replace(request, portfolio=Portfolio((replace(option, currency="USD"),)))
    with pytest.raises(ValueError, match="equity dividend"):
        original = request.product_market.equities[0]
        replace(request, product_market=NativeProductMarketInputs(
            equities=(replace(original, dividend_curve_id="missing"),)))
    product_only = replace(request, portfolio=Portfolio((option,bond)),
                           market_configuration=MarketConfiguration("products-only", {}, {}))
    assert set(run(product_only).pricing.npvs) == {"call", "bond"}


def test_native_equity_forecast_binding_is_explicit_and_separate():
    request = build_request()
    selected = replace(request.product_market.equities[0], forecast_curve_id="projection")
    request = replace(request, product_market=replace(request.product_market, equities=(selected,)))
    result = run(request)
    option = result.pricing.equity_options[0]
    common = {curve.curve_id: curve for curve in result.market.built_curves}
    assert option.market.forecast_curve_id == "projection"
    assert option.market.forecast_source_identity == common["projection"].resolve(request.context.asof).source_identity
    assert option.market.forecast_curve_id != option.market.discount_curve_id
    assert option.market.forward == pytest.approx(option.market.spot.value *
        option.market.dividend_discount_factor / option.market.forecast_discount_factor)
    assert option == price_equity_option(request.portfolio.trades[2],
                                         selected.resolve(request.portfolio.trades[2], common))
    missing = replace(selected, forecast_curve_id="unknown")
    with pytest.raises(ValueError, match="equity forecast"):
        run(replace(request, product_market=replace(request.product_market, equities=(missing,))))
