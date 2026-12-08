"""Native product dispatch onto the independently validated product kernels."""
from __future__ import annotations

from ingot.domain.analytics import AnalyticsRequest
from ingot.domain.equity_option import EquityOptionContract
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import price_bond
from ingot.products.bond_terms import BondContract, BondPrice
from ingot.products.equity_option import EquityOptionPrice, price_equity_option


def price_native_bond(
    request: AnalyticsRequest, contract: BondContract, resolved_market: MarketInputs,
) -> BondPrice:
    """Use the selected common market curves and the bond's typed security data."""
    terms = contract.coupon_terms
    projection_id = (request.market_configuration.projection_curves[terms.index_name]
                     if terms is not None and terms.index_name is not None else None)
    selected = request.product_market
    security = selected.security_for(contract)
    return price_bond(
        contract, resolved_market,
        projection_curve_id=projection_id, credit=selected.credit_for(contract),
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve,
        recovery_timestep=security.recovery_timestep,
        today_fixing=request.settings.today_fixing,
        include_reference_date_flows=request.settings.include_settlement_date_flows,
        use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades)


def price_native_equity(
    request: AnalyticsRequest, contract: EquityOptionContract, built_curves,
) -> EquityOptionPrice:
    """Bind the exact volatility point; reuse the existing equity Black kernel."""
    selection = request.product_market.equity_for(contract)
    return price_equity_option(contract, selection.resolve(contract, built_curves))
