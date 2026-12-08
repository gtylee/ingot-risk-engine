"""Raw-input assembly checks for the bounded MarketRisk linear-product audit."""
from math import isfinite
from pathlib import Path

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market.build import build_market_from_snapshot
from ingot.pricing import price
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.coupon_mode import coupon_mode


PINNED = Path("/private/tmp/pythonore-fixing-base-20261205/Examples/MarketRisk/Input/ore_sensi.xml")


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE MarketRisk source checkout unavailable")
def test_original_market_risk_swap_uses_configured_discount_and_index_curves():
    """Check source assembly only; saved ORE NPV parity remains an open gate."""
    request = read_request(PINNED, analytic_scope=frozenset({"npv"}),
                           trade_ids=("SWAP_EUR",))
    trade = request.portfolio[0]
    fixed = next(leg for leg in trade.legs if leg.leg_type == "fixed")
    floating = next(leg for leg in trade.legs if leg.leg_type == "float")
    assert (fixed.convention, fixed.payment_convention) == ("MF", "F")

    keys = (
        RiskFactorKey("DISCOUNT_CURVE", fixed.currency, {"pillar": "10Y"}),
        RiskFactorKey("INDEX_CURVE", floating.index, {"tenor": "10Y"}),
    )
    snapshot = load_market_snapshot(request, risk_factor_keys=keys)
    assert snapshot.currency_discount_curves == {"EUR": "EUR1D"}
    assert snapshot.index_forward_curves == {"EUR-EURIBOR-6M": "EUR6M"}
    assert snapshot.currency_discount_curves["EUR"] != snapshot.index_forward_curves[floating.index]

    with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsCurves")):
        market = build_market_from_snapshot(request, snapshot)
    cashflow_specs = compile_cashflow_specs(request, index_overrides=market.index_overrides)
    with coupon_mode(_coupon_policy(PINNED, "useAtParCouponsTrades")):
        cashflows = evaluate_cashflows(request, cashflow_specs, market)
    result = price(request.context, request.portfolio, cashflows, market)

    assert len(cashflows) == 60
    assert isfinite(result.npvs[trade.trade_id])
