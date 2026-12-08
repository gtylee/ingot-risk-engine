"""Public native optional-bond dispatch and source/model binding regressions."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from ingot import (
    AnalyticsSelection, MarketConfiguration, NativeBondSecuritySettings,
    Portfolio, ValuationSettings, run,
)
from ingot.errors import UnsupportedAnalyticsError, UnsupportedInputError
from ingot.products.callable_bond import price_callable_bond
from ingot.products.convertible_bond import price_convertible_bond

build_request = run_path(str(Path(__file__).resolve().parents[3]
                             / "examples/native_optional_bonds.py"))["build_request"]


def test_mixed_optional_bond_native_portfolio_reuses_market_and_product_kernels(monkeypatch):
    import ingot.api as api
    request = build_request()
    original_callable, original_cb, original_build = (
        api.price_native_callable, api.price_native_convertible, api.resolve_native_curves)
    calls, builds = [], []

    def cb_count(request, contract, curves):
        calls.append(contract.trade_id)
        return original_cb(request, contract, curves)

    def callable_count(request, contract, market):
        calls.append(contract.trade_id)
        return original_callable(request, contract, market)

    def build_count(market):
        builds.append(market)
        return original_build(market)

    monkeypatch.setattr(api, "price_native_callable", callable_count)
    monkeypatch.setattr(api, "price_native_convertible", cb_count)
    monkeypatch.setattr(api, "resolve_native_curves", build_count)
    result = run(request)
    assert calls == ["callable", "convertible"] and len(builds) == 1
    assert [row.trade_id for row in result.pricing.trades] == [
        "swap", "bond", "callable", "convertible", "option"]
    assert [row.product_type for row in result.pricing.trades] == [
        "Swap", "Bond", "CallableBond", "ConvertibleBond", "EquityOption"]
    assert {row.trade_id for row in result.pricing.cashflows} == {"swap"}

    callable, convertible = request.portfolio.trades[2:4]
    curves = {curve.curve_id: curve for curve in result.market.built_curves}
    common = replace(request.market, curves=tuple(curves.values()))
    security = request.product_market.security_for(callable.bond)
    direct_callable = price_callable_bond(
        callable, common, request.product_market.callable_model_for(callable),
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve)
    cb_settings = request.product_market.convertible_for(convertible)
    direct_convertible = price_convertible_bond(
        convertible, cb_settings.resolve(convertible, request.product_market.equity_for(convertible),
                                         curves), time_steps=cb_settings.time_steps)
    assert result.pricing.callable_bonds == (direct_callable,)
    assert result.pricing.convertible_bonds == (direct_convertible,)
    assert result.pricing.npvs["callable"] == direct_callable.signed_npv
    assert result.pricing.npvs["convertible"] == direct_convertible.signed_npv
    assert direct_callable.signed_embedded_option_npv < 0
    assert direct_callable.security_spread == .002
    assert direct_convertible.market.volatility.quote_id == "conversion-vol"
    assert direct_convertible.market.issuer_spread.quote_id == "issuer-spread"
    equity_option = result.pricing.equity_options[0]
    assert equity_option.market.spot == direct_convertible.market.spot
    assert equity_option.market.volatility.quote_id == "option-vol"
    assert (equity_option.market.discount_source_identity
            == direct_convertible.market.discount_source_identity
            == direct_callable.reference_curve_identity
            == dict(result.market.curve_identities)["discount"])
    assert direct_convertible.market.equity_risk_free_source_identity == direct_callable.reference_curve_identity

    npv_only = run(replace(request, analytics=AnalyticsSelection(cashflows=False)))
    assert npv_only.pricing.npvs == result.pricing.npvs
    assert not npv_only.pricing.cashflows and not npv_only.pricing.bonds[0].cashflows
    assert npv_only.pricing.callable_bonds == result.pricing.callable_bonds
    assert npv_only.pricing.convertible_bonds == result.pricing.convertible_bonds


@pytest.mark.parametrize("selection", [
    AnalyticsSelection(simulation=True),
    AnalyticsSelection(exposure=True),
    AnalyticsSelection(xva=True),
    AnalyticsSelection(sensitivity=True),
])
def test_optional_bond_advanced_requests_fail_before_market_build(selection, monkeypatch):
    import ingot.api as api
    request = build_request()
    request = replace(request, portfolio=Portfolio(request.portfolio.trades[2:4]))
    monkeypatch.setattr(api, "resolve_native_curves",
                         lambda _: pytest.fail("unsupported analytics cannot build markets"))
    with pytest.raises(UnsupportedAnalyticsError, match="deterministic pricing only"):
        run(replace(request, analytics=selection))


def test_optional_bond_models_and_selected_quote_identity_fail_closed():
    request = build_request()
    selected = request.product_market
    callable, convertible = request.portfolio.trades[2:4]
    with pytest.raises(ValueError, match="missing callable model"):
        replace(request, product_market=replace(selected, callable_models=()))
    with pytest.raises(ValueError, match="missing convertible model"):
        replace(request, product_market=replace(selected, convertibles=()))
    with pytest.raises(ValueError, match="explicitly selected volatility quote"):
        replace(request, product_market=replace(selected, convertibles=(
            replace(selected.convertibles[0], volatility_quote_id="missing"),)))
    with pytest.raises(ValueError, match="exercise maturity"):
        replace(request, product_market=replace(selected, convertibles=(
            replace(selected.convertibles[0], volatility_quote_id="option-vol"),)))
    with pytest.raises(ValueError, match="ordinary security spread"):
        replace(request, product_market=replace(selected, bond_security=(
            *selected.bond_security, NativeBondSecuritySettings(convertible.security_id, .01))))
    with pytest.raises(ValueError, match="reference"):
        replace(request, portfolio=Portfolio((replace(convertible,
            bond=replace(convertible.bond, reference_curve_id="missing")),)))
    with pytest.raises(UnsupportedAnalyticsError, match="ex-payment"):
        run(replace(request, settings=ValuationSettings(include_settlement_date_flows=True)))

    # The exact same flat curve is shared by the bond and equity risk-free
    # roles, and the kernel rejects unsupported term structures instead of
    # flattening them to one rate for the optional product.
    product_only = replace(request, portfolio=Portfolio((callable, convertible)),
                           market_configuration=MarketConfiguration("products", {}, {}))
    assert set(run(product_only).pricing.npvs) == {"callable", "convertible"}
    common = product_only.market.curves
    nonflat = replace(common[0], knots=(*common[0].knots[:-1],
        (common[0].knots[-1][0], .7)))
    with pytest.raises(UnsupportedInputError, match="explicitly flat curve"):
        run(replace(product_only, market=replace(product_only.market,
                                                curves=(nonflat,*common[1:]))))
