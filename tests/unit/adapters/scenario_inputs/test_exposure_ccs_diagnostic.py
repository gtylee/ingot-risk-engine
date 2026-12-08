"""Raw source CCS valuation diagnostics without native output replay."""
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs


ENTRY = Path("/private/tmp/pythonore-native-coverage-20261204-final/exposure_capfloor_xva/native/Examples/Exposure/Input/ore_ccs.xml")


@pytest.fixture(scope="module")
def diagnostic():
    if not ENTRY.is_file():
        pytest.skip("pinned raw Exposure entrypoint unavailable")
    return price_original_exposure_ccs(ENTRY)


def test_raw_selected_market_and_dated_flow_reconciliation(diagnostic):
    assert len(diagnostic.flows) == 226
    assert set(diagnostic.npv_base) == {
        "CCSwap", "XCCY_Swap_EUR_USD", "XCCY_Swap_EUR_USD_RESET"}
    assert all(flow.payment_date > date(2016, 2, 5) for flow in diagnostic.flows)
    assert all(flow.present_value_base == pytest.approx(
        flow.signed_amount_local * flow.discount_factor * flow.fx_local_to_base)
        for flow in diagnostic.flows)
    for trade, total in diagnostic.npv_base.items():
        assert total == pytest.approx(sum(flow.present_value_base for flow in diagnostic.flows
                                          if flow.trade_id == trade), abs=1e-8)
    assert diagnostic.max_forward_rate_residual < 1e-12
    assert "curve_quote_keys:Yield/USD/USD6M" in diagnostic.source_sha256
    assert "xva" in diagnostic.unfulfilled_analytics
    assert "diagnostic" in diagnostic.scope


def test_independent_first_coupon_and_fx_reset_orientation(diagnostic):
    by_id = {flow.flow_id: flow for flow in diagnostic.flows}
    fixed = by_id["CCSwap:1:1:coupon"]
    assert fixed.payment_date == date(2016, 3, 1)
    assert fixed.currency == "USD"
    assert fixed.signed_amount_local == pytest.approx(
        11_000_000 * 0.02 * (305 / 365 + 60 / 366), abs=1e-8)
    # The 2016-02-03 source USD6M fixing, 100m notional and ACT/360
    # 2016-02-05 to 2016-08-05 coupon give 100m * .0086265 * 182/360.
    usd = by_id["XCCY_Swap_EUR_USD:0:1:coupon"]
    assert usd.fixing_date == date(2016, 2, 3)
    assert usd.rate == pytest.approx(0.0086265, abs=0)
    assert usd.signed_amount_local == pytest.approx(436_117.5, abs=1e-9)
    # The reset starts from the stated EUR notional; the next coupon and
    # principal use the inverse of the projected USD-per-EUR source quote.
    first = by_id["XCCY_Swap_EUR_USD_RESET:1:1:coupon"]
    second = by_id["XCCY_Swap_EUR_USD_RESET:1:2:coupon"]
    reset_principal = by_id["XCCY_Swap_EUR_USD_RESET:1:2:start"]
    assert first.source_fx_quote is None
    assert second.source_fx_quote is not None
    assert second.source_fx_quote > 0
    assert reset_principal.signed_amount_local == pytest.approx(
        100_000_000 / second.source_fx_quote, abs=1e-7)
    assert second.rate is not None
    assert second.signed_amount_local == pytest.approx(
        -(100_000_000 / second.source_fx_quote) * second.rate * (185 / 360),
        rel=1e-12)


def test_no_full_analytic_acceptance(diagnostic):
    assert diagnostic.unfulfilled_analytics == (
        "curves", "simulation", "xva", "reset FX/rate covariance and stochastic convexity")


def test_at_par_coupon_and_corrected_source_valuations(diagnostic):
    by_id = {flow.flow_id: flow for flow in diagnostic.flows}
    assert by_id["CCSwap:0:16:coupon"].rate == pytest.approx(
        -0.000367969293829, abs=1e-15)
    assert diagnostic.npv_base == pytest.approx({
        "CCSwap": -1_066_940.1359572657,
        "XCCY_Swap_EUR_USD": -20_880_020.288262807,
        "XCCY_Swap_EUR_USD_RESET": -19_582_998.606429365,
    }, abs=1e-6)


def test_diagnostic_reuses_selected_usd6m_object_and_rejects_alternate_role(monkeypatch):
    if not ENTRY.is_file():
        pytest.skip("pinned raw Exposure entrypoint unavailable")
    market = assemble_exposure_market(ENTRY)
    import ingot.adapters.scenario_inputs.exposure_ccs_diagnostic as diagnostic_module

    def unexpected_rebuild(*_args, **_kwargs):
        raise AssertionError("CCS pricing rebuilt a supplied source market")

    monkeypatch.setattr(diagnostic_module, "assemble_exposure_market", unexpected_rebuild)
    result = price_original_exposure_ccs(ENTRY, market=market)
    assert result.source_sha256["curve_quote_keys:Yield/USD/USD6M"] == market.curve_quote_key_sha256["USD6M"]
    assert market.roles["pricing"].index_curves["USD-LIBOR-6M"] is (
        market.usd6m_projection_closure.usd6m)

    pricing = market.roles["pricing"]
    selector = pricing.selector
    objects = dict(selector.objects)
    index_mapping = objects["IndexForwardingCurves"]
    selected = dict(index_mapping.values)
    selected["USD-LIBOR-6M"] = "Yield/USD/USD3M"
    objects["IndexForwardingCurves"] = replace(index_mapping, values=selected)
    alternate_selector = replace(selector, objects=objects)
    alternate_indexes = dict(pricing.index_curves)
    alternate_indexes["USD-LIBOR-6M"] = market.available_curves["Yield/USD/USD3M"]
    alternate_pricing = replace(pricing, selector=alternate_selector,
                                index_curves=alternate_indexes)
    alternate_roles = dict(market.roles)
    alternate_roles["pricing"] = alternate_pricing
    alternate_market = replace(market, roles=alternate_roles)
    with pytest.raises(ValueError, match="CCS selected pricing role differs from configured raw source"):
        price_original_exposure_ccs(ENTRY, market=alternate_market)


def test_global_coupon_mode_restored():
    if not ENTRY.is_file():
        pytest.skip("pinned raw Exposure entrypoint unavailable")
    old = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.IborCoupon.createIndexedCoupons()
        result = price_original_exposure_ccs(ENTRY)
        assert not ql.IborCoupon.usingAtParCoupons()
        assert next(flow for flow in result.flows
                    if flow.flow_id == "CCSwap:0:16:coupon").rate == pytest.approx(
                        -0.000367969293829, abs=1e-15)
    finally:
        if old:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_non_reporting_fx_reset_uses_source_oriented_pair_and_settlement_curves():
    from types import SimpleNamespace
    from ingot.adapters.ore_exposure_market_types import ExposureRoleMarket
    from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import _reset_source_fx
    from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import LgmFXFixingConvention
    from ingot.products.ccs import ResetNotional

    asof = date(2026,3,2)
    fixing = date(2026,6,2)
    base, quote = "GBP","JPY"
    convention=LgmFXFixingConvention("GBP/JPY",base,quote,ql.WeekendsOnly(),2)
    curves={base: ql.FlatForward(ql.Date.from_date(asof),.03,ql.Actual365Fixed()),
            quote: ql.FlatForward(ql.Date.from_date(asof),.01,ql.Actual365Fixed())}
    # Include unrelated report-currency spots: they must not replace the
    # configured directly observed fixing quote.
    pricing=ExposureRoleMarket(SimpleNamespace(),curves,{},
        {"GBPJPY":195.2,"EURGBP":.9,"EURJPY":175.}, {},())
    reset=ResetNotional(base,1_000_000,"GBP/JPY","GBP/JPY",fixing,quote,base,quote)
    # ResetNotional order is contract-specific; the forecast uses the
    # oriented quote identity and both selected discount curves.
    spot=ql.Date.from_date(convention.spot_value_date(asof))
    value=ql.Date.from_date(convention.value_date(fixing))
    expected=195.2*(curves[base].discount(value)/curves[base].discount(spot))/(curves[quote].discount(value)/curves[quote].discount(spot))
    assert _reset_source_fx(reset,convention,asof,pricing,{})==pytest.approx(expected,abs=1e-12)
