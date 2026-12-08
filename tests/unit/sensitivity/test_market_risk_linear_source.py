"""Raw-input assembly checks for the bounded MarketRisk linear-product audit."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from math import isfinite
from pathlib import Path

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_market_risk_pricing import _selected_projection_dependencies
from ingot.adapters.risk_inputs.ore_sensitivity_market import build_ore_sensitivity_market
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.pricing import price
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.coupon_mode import coupon_mode


PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
NATIVE_SMRC = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/SMRC/smrcdetail.csv"
NATIVE_SENSITIVITY = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"


@pytest.mark.skipif(not PINNED.exists() or not NATIVE_SMRC.exists()
                    or not NATIVE_SENSITIVITY.exists(),
                    reason="pinned PythonORE MarketRisk source or saved evidence unavailable")
def test_original_market_risk_swaps_reconcile_to_smrc_on_configured_curve_roles():
    """Source-market pricing matches SMRC; sensitivity bases are a separate gate."""
    request = read_request(PINNED, analytic_scope=frozenset({"npv"}),
                           trade_ids=("SWAP_EUR", "SWAP_EUR_12Y"))
    trade = request.portfolio[0]
    fixed = next(leg for leg in trade.legs if leg.leg_type == "fixed")
    floating = next(leg for leg in trade.legs if leg.leg_type == "float")
    assert (fixed.convention, fixed.payment_convention) == ("MF", "F")

    keys = tuple(sorted({
        RiskFactorKey("DISCOUNT_CURVE", leg.currency, {"pillar": "10Y"})
        for item in request.portfolio for leg in item.legs if leg.leg_type == "fixed"
    } | {
        RiskFactorKey("INDEX_CURVE", leg.index, {"tenor": "10Y"})
        for item in request.portfolio for leg in item.legs
        if leg.leg_type == "float" and leg.index
    }, key=lambda key: key.sort_key))
    snapshot = load_market_snapshot(request, risk_factor_keys=keys)
    assert snapshot.currency_discount_curves == {"EUR": "EUR1D"}
    assert snapshot.index_forward_curves == {"EUR-EURIBOR-6M": "EUR6M"}
    assert snapshot.currency_discount_curves["EUR"] != snapshot.index_forward_curves[floating.index]
    assert _coupon_policy(PINNED, "useAtParCouponsCurves") is True
    assert _coupon_policy(PINNED, "useAtParCouponsTrades") is True

    with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsCurves")):
        market = build_market_from_snapshot(request, snapshot)
    cashflow_specs = compile_cashflow_specs(request, index_overrides=market.index_overrides)
    with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsTrades")):
        cashflows = evaluate_cashflows(request, cashflow_specs, market)
    result = price(request.context, request.portfolio, cashflows, market)

    assert {trade_id: sum(flow.trade_id == trade_id for flow in cashflows)
            for trade_id in ("SWAP_EUR", "SWAP_EUR_12Y")} == {
                "SWAP_EUR": 60, "SWAP_EUR_12Y": 36,
            }
    assert sum(flow.fixing_value is not None for flow in cashflows) == 64
    assert all(isfinite(result.npvs[trade_id])
               for trade_id in ("SWAP_EUR", "SWAP_EUR_12Y"))
    with NATIVE_SMRC.open(newline="", encoding="utf-8") as stream:
        native = {row["#TradeId"]: row for row in csv.DictReader(stream)
                  if row["#TradeId"] in {"SWAP_EUR", "SWAP_EUR_12Y"}}
    assert set(native) == {"SWAP_EUR", "SWAP_EUR_12Y"}
    for trade_id in native:
        assert result.npvs[trade_id] == pytest.approx(float(native[trade_id]["NPV"]), abs=0.01)
    with NATIVE_SENSITIVITY.open(newline="", encoding="utf-8-sig") as stream:
        sensitivity_bases = {}
        for row in csv.DictReader(stream):
            trade_id = row["#TradeId"]
            if trade_id in native and trade_id not in sensitivity_bases:
                sensitivity_bases[trade_id] = float(row["Base NPV"])
    assert sensitivity_bases == {"SWAP_EUR": -331.49, "SWAP_EUR_12Y": 164721.46}
    assert result.npvs["SWAP_EUR"] - sensitivity_bases["SWAP_EUR"] == pytest.approx(331.49, abs=0.01)
    assert result.npvs["SWAP_EUR_12Y"] - sensitivity_bases["SWAP_EUR_12Y"] == pytest.approx(
        16100.67901675772, abs=0.01)

    required_indices = _selected_projection_dependencies(
        request, ("SWAP_EUR", "SWAP_EUR_12Y"))
    assert required_indices == ("EUR-EURIBOR-6M",)
    sensitivity_market = build_ore_sensitivity_market(
        PINNED.parent / "simulation.xml", market,
        curve_coupon_mode=_coupon_policy(PINNED, "useAtParCouponsCurves"),
        required_index_names=required_indices)
    assert tuple(sensitivity_market.index_curve_grids) == ("EUR-EURIBOR-6M",)
    assert sensitivity_market.index_curve_grids["EUR-EURIBOR-6M"].tenors[-1] == "30Y"
    with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsTrades")):
        sensitivity_flows = evaluate_cashflows(
            request, cashflow_specs, sensitivity_market.market)
    sensitivity_result = price(request.context, request.portfolio,
                               sensitivity_flows, sensitivity_market.market)
    assert sensitivity_result.npvs["SWAP_EUR"] == pytest.approx(-37.052624124837166, abs=1e-6)
    assert sensitivity_result.npvs["SWAP_EUR_12Y"] == pytest.approx(
        164622.83085866383, abs=1e-6)
    assert sensitivity_result.npvs["SWAP_EUR"] != pytest.approx(
        sensitivity_bases["SWAP_EUR"], abs=0.01)
    assert sensitivity_result.npvs["SWAP_EUR_12Y"] != pytest.approx(
        sensitivity_bases["SWAP_EUR_12Y"], abs=0.01)
