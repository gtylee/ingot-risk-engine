"""Source-bound rates-only market-risk repricing from original ORE XML."""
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


PINNED = Path("/private/tmp/pythonore-fixing-base-20261205/Examples/MarketRisk/Input/ore_sensi.xml")
NATIVE_SENSITIVITY = PINNED.parent.parent / "ExpectedOutput/Sensi/sensitivity.csv"


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE MarketRisk input unavailable")
def test_rates_scope_selects_source_configured_discount_and_projection_nodes():
    scope = build_market_risk_rates_scope(
        PINNED, trade_ids=("SWAP_EUR", "SWAP_EUR_12Y"))

    assert scope.selected_trade_ids == ("SWAP_EUR", "SWAP_EUR_12Y")
    assert scope.selected_currencies == ("EUR",)
    assert scope.selected_indices == ("EUR-EURIBOR-6M",)
    assert "FxSpots/ccypair=USDEUR" in scope.excluded_risk_factors
    assert "IndexCurves/index=EUR-EURIBOR-3M" in scope.excluded_risk_factors
    assert "DiscountCurves/ccy=EUR/control=ParConversion" in scope.excluded_risk_factors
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
def test_rates_sensitivity_retains_comparison_with_stale_saved_native_report():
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

    # The saved producer is stale: fresh pinned native ORE verifies the selected
    # swap risk slice (see the opt-in integration test). Preserve this older
    # comparison as diagnostic history, never as an acceptance reference.
    assert npvs["SWAP_EUR"] == pytest.approx(-37.0526241248, abs=1e-6)
    assert npvs["SWAP_EUR_12Y"] == pytest.approx(164622.8308586638, abs=1e-6)
    assert npvs["SWAP_EUR"] - native_base["SWAP_EUR"] == pytest.approx(294.4373758752, abs=0.01)
    assert npvs["SWAP_EUR_12Y"] - native_base["SWAP_EUR_12Y"] == pytest.approx(-98.6291413362, abs=0.01)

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
    assert discount.delta_pnl == pytest.approx(331.0139114301, abs=0.01)
    assert saved_discount == pytest.approx(332.02, abs=0.01)
    assert discount.delta_pnl - saved_discount == pytest.approx(-1.0060885699, abs=0.02)
    assert projection.delta_pnl == pytest.approx(-6543.5345459806, abs=0.01)
    assert saved_projection == pytest.approx(-6573.63, abs=0.01)
    assert projection.delta_pnl - saved_projection == pytest.approx(30.0954540194, abs=0.02)
