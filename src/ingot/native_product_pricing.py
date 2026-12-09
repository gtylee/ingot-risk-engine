"""Native product dispatch onto the independently validated product kernels."""
from __future__ import annotations

from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.equity_option import EquityOptionContract
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import price_bond
from ingot.products.bond_terms import BondContract, BondPrice
from ingot.products.inflation_bond import price_inflation_bond
from ingot.products.inflation_bond_terms import InflationBondContract, InflationBondPrice
from ingot.products.bond_forward import price_bond_forward
from ingot.products.bond_forward_terms import BondForwardContract, BondForwardPrice
from ingot.products.bond_repo import price_bond_repo
from ingot.products.bond_repo_terms import BondRepoContract, BondRepoPrice
from ingot.products.mbs import price_mbs
from ingot.products.mbs_terms import MbsPoolContract, MbsPrice
from ingot.products.equity_option import EquityOptionPrice, price_equity_option
from ingot.products.callable_bond import price_callable_bond
from ingot.products.callable_bond_terms import CallableBondContract, CallableBondPrice
from ingot.products.convertible_bond import ConvertibleBondPrice, price_convertible_bond
from ingot.products.convertible_terms import ConvertibleBondContract


def price_native_bond(
    request: AnalyticsRequest, contract: BondContract, resolved_market: MarketInputs,
) -> BondPrice:
    """Use the selected common market curves and the bond's typed security data."""
    projections = {index: request.market_configuration.projection_curves[index]
                   for index in contract.floating_indices}
    selected = request.product_market
    security = selected.security_for(contract)
    return price_bond(
        contract, resolved_market,
        projection_curve_ids=projections, credit=selected.credit_for(contract),
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve,
        recovery_timestep=security.recovery_timestep,
        today_fixing=request.settings.today_fixing,
        include_reference_date_flows=request.settings.include_settlement_date_flows,
        use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades)


def price_native_inflation_bond(
    request: AnalyticsRequest, contract: InflationBondContract, resolved_market: MarketInputs,
) -> InflationBondPrice:
    """Bind the selected CPI levels/curve and existing nominal bond roles."""
    selected = request.product_market
    security = selected.security_for(contract.bond)
    return price_inflation_bond(
        contract, resolved_market, selected.inflation_for(contract),
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve,
        include_reference_date_flows=request.settings.include_settlement_date_flows,
    )


def price_native_bond_forward(
    request: AnalyticsRequest, contract: BondForwardContract, resolved_market: MarketInputs,
) -> BondForwardPrice:
    """Bind real underlying projection curves and a separate payoff discount."""
    security = request.product_market.security_for(
        contract.bond, default_spread_on_income_curve=False)
    projections = {index: request.market_configuration.projection_curves[index]
                   for index in contract.bond.floating_indices}
    return price_bond_forward(
        contract=contract, market=resolved_market, projection_curve_ids=projections,
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve,
        today_fixing=request.settings.today_fixing,
        use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades,
    )


def price_native_bond_repo(
    request: AnalyticsRequest, contract: BondRepoContract, resolved_market: MarketInputs,
) -> BondRepoPrice:
    """Bind underlying and financing index projections from common configuration."""
    security = request.product_market.security_for(contract.bond)
    selected = request.market_configuration.projection_curves
    projections = {index: selected[index] for index in contract.bond.floating_indices}
    cash_index = contract.cash_leg.index_name
    return price_bond_repo(
        contract=contract, market=resolved_market, bond_projection_curve_ids=projections,
        cash_projection_curve_id=selected[cash_index] if cash_index is not None else None,
        security_spread=security.security_spread,
        spread_on_income_curve=security.spread_on_income_curve,
        today_fixing=request.settings.today_fixing,
        use_at_par_coupons_curves=request.settings.use_at_par_coupons_curves,
        use_at_par_coupons_trades=request.settings.use_at_par_coupons_trades,
    )


def price_native_mbs(
    request: AnalyticsRequest, contract: MbsPoolContract, resolved_market: MarketInputs,
) -> MbsPrice:
    """Reprice deterministic pool cashflows with its explicit prepayment rule."""
    security = request.product_market.mbs_security_for(contract)
    return price_mbs(contract, resolved_market, discount_spread=security.discount_spread)


def price_native_equity(
    request: AnalyticsRequest, contract: EquityOptionContract, built_curves,
) -> EquityOptionPrice:
    """Bind the exact volatility point; reuse the existing equity Black kernel."""
    selection = request.product_market.equity_for(contract)
    return price_equity_option(contract, selection.resolve(contract, built_curves))

def price_native_callable(
    request: AnalyticsRequest, contract: CallableBondContract, resolved_market: MarketInputs,
) -> CallableBondPrice:
    """Bind the explicit Hull-White or G2 tree and the common security/curve market."""
    settings = request.product_market.security_for(contract.bond)
    return price_callable_bond(
        contract, resolved_market, request.product_market.callable_model_for(contract),
        security_spread=settings.security_spread,
        spread_on_income_curve=settings.spread_on_income_curve)


def price_native_convertible(
    request: AnalyticsRequest, contract: ConvertibleBondContract, built_curves,
) -> ConvertibleBondPrice:
    """Use the existing QL TF-CRR engine on its selected constant coefficients."""
    selected = request.product_market
    config = selected.convertible_for(contract)
    market = config.resolve(contract, selected.equity_for(contract), built_curves)
    return price_convertible_bond(contract, market, time_steps=config.time_steps)
