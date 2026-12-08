"""Source-bound rates-only market-risk repricing from original ORE XML."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from pathlib import Path

import pytest

from ingot.adapters.risk_inputs.market_risk_scope import (
    build_market_risk_rates_scope, reprice_market_risk_rates_scope,
)
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.pricing import price
from ingot.sensitivity.coupon_mode import coupon_mode


PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
NATIVE_SENSITIVITY = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE MarketRisk input unavailable")
def test_rates_scope_selects_source_configured_discount_and_projection_nodes():
    scope = build_market_risk_rates_scope(
        PINNED, trade_ids=("SWAP_EUR", "SWAP_EUR_12Y"))

    assert scope.selected_trade_ids == ("SWAP_EUR", "SWAP_EUR_12Y")
    assert scope.selected_currencies == ("EUR",)
    assert scope.selected_indices == ("EUR-EURIBOR-6M",)
    assert "FxSpots/ccypair=USDEUR" in scope.excluded_risk_factors
    assert "IndexCurves/index=EUR-EURIBOR-3M" in scope.excluded_risk_factors
    assert scope.par_sensitivity and scope.align_pillars
    assert "DiscountCurves/ccy=EUR/control=ParConversion" not in scope.excluded_risk_factors
    assert len(scope.sensitivity.shifts) == 32
    assert {shift.key.kind for shift in scope.sensitivity.shifts} == {
        "DISCOUNT_CURVE", "INDEX_CURVE",
    }
    assert {shift.key.coordinate_value("pillar") for shift in scope.sensitivity.shifts
            if shift.key.kind == "DISCOUNT_CURVE"} == {
                "2W", "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y",
                "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "25Y", "30Y",
            }
    assert {shift.key.coordinate_value("tenor") for shift in scope.sensitivity.shifts
            if shift.key.kind == "INDEX_CURVE"} == {
                "2W", "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y",
                "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "25Y", "30Y",
            }


@pytest.mark.skipif(not PINNED.exists() or not NATIVE_SENSITIVITY.exists(),
                    reason="pinned MarketRisk source or native sensitivity evidence unavailable")
def test_aligned_rates_sensitivity_matches_historical_native_report():
    valuation = reprice_market_risk_rates_scope(
        PINNED, trade_ids=("SWAP_EUR", "SWAP_EUR_12Y"))
    scope = valuation.scope
    request = scope.request
    market = valuation.sensitivity_market.market
    flows = evaluate_cashflows(
        request, compile_cashflow_specs(request, index_overrides=market.index_overrides), market)
    with coupon_mode(_coupon_policy(scope.entrypoint, "useAtParCouponsTrades")):
        npvs = price(request.context, request.portfolio, flows, market).npvs

    with NATIVE_SENSITIVITY.open(newline="", encoding="utf-8-sig") as stream:
        native_rows = [row for row in csv.DictReader(stream)
                       if row["#TradeId"] in scope.selected_trade_ids]
    native_base = {}
    native_delta = {}
    for row in native_rows:
        trade_id = row["#TradeId"]
        native_base.setdefault(trade_id, float(row["Base NPV"]))
        if not row["Factor_2"]:
            native_delta[row["#TradeId"], row["Factor_1"]] = float(row["Delta"])

    # This saved reference uses the original parSensitivity=Y, which
    # defaults alignPillars to true. The fresh opt-in test verifies both modes.
    assert npvs["SWAP_EUR"] == pytest.approx(-331.48554911249, abs=1e-6)
    assert npvs["SWAP_EUR_12Y"] == pytest.approx(164721.45859439578, abs=1e-6)
    for trade, npv in npvs.items():
        assert npv == pytest.approx(native_base[trade], abs=.005001, rel=0)

    assert valuation.par is not None
    assert len(valuation.par.base_rates) == len(valuation.par.jacobian.raw_keys) == 32
    assert len(valuation.par.delta_pnl) == 32
    assert valuation.sensitivity_market.curve_grids["EUR"].dates[0].ISO() == "2016-02-23"
    assert valuation.sensitivity_market.index_curve_grids["EUR-EURIBOR-6M"].dates[0].ISO() == "2016-02-23"

    factors = {item.shift.key: item for item in valuation.pricing.result.factors}
    discount = next(item for key, item in factors.items()
                    if key.kind == "DISCOUNT_CURVE" and key.coordinate_value("pillar") == "10Y")
    projection = next(item for key, item in factors.items()
                      if key.kind == "INDEX_CURVE" and key.coordinate_value("tenor") == "10Y")
    discount_label = f"{discount.shift.label.ore_type}/{discount.shift.label.name}/{discount.shift.label.index}/10Y"
    projection_label = (f"{projection.shift.label.ore_type}/{projection.shift.label.name}/"
                        f"{projection.shift.label.index}/10Y")
    saved_discount = sum(native_delta[trade, discount_label] for trade in scope.selected_trade_ids)
    saved_projection = sum(native_delta[trade, projection_label] for trade in scope.selected_trade_ids)
    assert saved_discount == pytest.approx(332.02, abs=0.01)
    assert discount.delta_pnl == pytest.approx(saved_discount, abs=0.01, rel=0)
    assert saved_projection == pytest.approx(-6573.63, abs=0.01)
    assert projection.delta_pnl == pytest.approx(saved_projection, abs=0.01, rel=0)
