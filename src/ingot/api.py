"""Native Python entrypoint for typed, in-memory portfolio analytics."""
from __future__ import annotations

from dataclasses import replace
from typing import overload

from ingot.cashflows.native_swap_pricing import price_native_swap
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.exposure_request import ExposureRequest
from ingot.exposure.sampling_results import ExposureResult
from ingot.native_exposure_sampling import run_exposure
from ingot.domain.analytics_results import (
    AnalyticsResult, MarketResult, NativeCashflowValuation,
    NativePricingResult, NativeTradeValuation,
)
from ingot.domain.trades import Swap
from ingot.domain.equity_option import EquityOptionContract
from ingot.products.bond_terms import BondContract
from ingot.products.inflation_bond_terms import InflationBondContract
from ingot.products.mbs_terms import MbsPoolContract
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.products.callable_bond_terms import CallableBondContract
from ingot.products.convertible_terms import ConvertibleBondContract
from ingot.native_product_pricing import (
    price_native_bond, price_native_equity, price_native_callable, price_native_convertible,
    price_native_inflation_bond, price_native_mbs,
    price_native_bond_forward, price_native_bond_repo,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_recipes import resolve_native_curves
from ingot.native_scenarios import run_native_scenario
from ingot.native_risk import run_native_sensitivity, selected_swap_curve_ids
from ingot.portfolio_compression import (
    CompressedAnalyticsRequest, CompressedAnalyticsResult, execute_compressed,
)
from ingot.staged_api import (
    PreparedPlan, EquityOptionPlan, StagedScenarios, SwapValuations,
    EquityLogSpotStates, EquityOptionValuations, PairedCollateralRequest, StagedExposureResult,
    prepare, simulate, value, exposure, state_coordinate_delta, paid_cashflow_ledger,
)



def _market_result(request: AnalyticsRequest, curves, built, calibrations) -> MarketResult:
    identities = tuple(sorted(
        (curve_id, curve.source_identity) for curve_id, curve in curves.items()
    ))
    return MarketResult(request.market_configuration.configuration_id,
                        identities,
                        tuple(sorted((role, key) for role, key in
                                     request.market_configuration.discount_curves.items() if key in built)),
                        tuple(sorted((role, key) for role, key in
                                     request.market_configuration.projection_curves.items() if key in built)),
                        request.market.provenance, tuple(built.values()), calibrations,
                        request.product_market, request.market.index_conventions)


def _price(request: AnalyticsRequest, curves, built, *, cashflows_requested: bool) -> NativePricingResult:
    fixing_history = {
        key: value for key, value in request.market.fixings.items()
        if request.settings.today_fixing == "historical" or key[1] < request.context.asof
    }
    cashflows: list[NativeCashflowValuation] = []
    trade_results: list[NativeTradeValuation] = []
    bond_values, equity_values, callable_values, convertible_values = [], [], [], []
    inflation_values, mbs_values = [], []
    bond_forward_values, repo_values = [], []
    resolved_market = replace(request.market, curves=tuple(built.values()), fixings=fixing_history)
    for trade in request.portfolio.trades:
        if isinstance(trade, CallableBondContract):
            value = price_native_callable(request, trade, resolved_market)
            callable_values.append(value)
            trade_results.append(NativeTradeValuation(
                trade.trade_id, trade.currency, value.signed_npv, "CallableBond"))
            continue
        if isinstance(trade, ConvertibleBondContract):
            value = price_native_convertible(request, trade, built)
            convertible_values.append(value)
            trade_results.append(NativeTradeValuation(
                trade.trade_id, trade.currency, value.signed_npv, "ConvertibleBond"))
            continue
        if isinstance(trade, BondForwardContract):
            value = price_native_bond_forward(request, trade, resolved_market)
            bond_forward_values.append(value if cashflows_requested else replace(
                value, carry_cashflows=(), entitled_cashflows=(), cashflows=()))
            trade_results.append(NativeTradeValuation(
                trade_id=trade.trade_id, currency=trade.currency,
                npv=value.signed_npv, product_type="BondForward"))
            continue
        if isinstance(trade, BondRepoContract):
            value = price_native_bond_repo(request, trade, resolved_market)
            repo_values.append(value if cashflows_requested else replace(
                value, financing_cashflows=(), underlying_price=replace(
                    value.underlying_price, cashflows=())))
            trade_results.append(NativeTradeValuation(
                trade_id=trade.trade_id, currency=trade.currency,
                npv=value.signed_npv, product_type="BondRepo"))
            continue
        if isinstance(trade, MbsPoolContract):
            value = price_native_mbs(request, trade, resolved_market)
            mbs_values.append(value if cashflows_requested else replace(value, cashflows=()))
            trade_results.append(NativeTradeValuation(trade.trade_id, trade.currency, value.signed_npv, "MBS"))
            continue
        if isinstance(trade, InflationBondContract):
            value = price_native_inflation_bond(request, trade, resolved_market)
            inflation_values.append(value if cashflows_requested else replace(value, cashflows=()))
            trade_results.append(NativeTradeValuation(
                trade.trade_id, trade.currency, value.signed_npv, "InflationBond"))
            continue
        if isinstance(trade, BondContract):
            value = price_native_bond(request, trade, resolved_market)
            bond_values.append(value if cashflows_requested else replace(value, cashflows=()))
            trade_results.append(NativeTradeValuation(
                trade.trade_id, trade.currency, value.signed_npv, "Bond"))
            continue
        if isinstance(trade, EquityOptionContract):
            value = price_native_equity(request, trade, built)
            equity_values.append(value)
            trade_results.append(NativeTradeValuation(
                trade.trade_id, trade.currency, value.npv, "EquityOption"))
            continue
        valuation, trade_rows = price_native_swap(
            trade, context=request.context, settings=request.settings,
            configuration=request.market_configuration, curves=curves,
            index_conventions=request.market.index_conventions, fixing_history=fixing_history)
        trade_results.append(valuation)
        if cashflows_requested:
            cashflows.extend(trade_rows)
    return NativePricingResult(
        context=request.context, trades=tuple(trade_results), cashflows=tuple(cashflows),
        bonds=tuple(bond_values), equity_options=tuple(equity_values),
        callable_bonds=tuple(callable_values), convertible_bonds=tuple(convertible_values),
        inflation_bonds=tuple(inflation_values), mbs_pools=tuple(mbs_values),
        bond_forwards=tuple(bond_forward_values), bond_repos=tuple(repo_values))


@overload
def run(request: AnalyticsRequest, *, demand_scoped_market: bool = False) -> AnalyticsResult: ...


@overload
def run(request: CompressedAnalyticsRequest) -> CompressedAnalyticsResult: ...


@overload
def run(request: ExposureRequest) -> ExposureResult: ...


def run(
    request: AnalyticsRequest | CompressedAnalyticsRequest | ExposureRequest,
    *, demand_scoped_market: bool = False,
) -> AnalyticsResult | CompressedAnalyticsResult | ExposureResult:
    """Run requested typed pricing, exact-event LGM exposure/XVA and NPV risk.

    Curve quote recipes bootstrap once in the base market. Risk reprices
    against each independently rebuilt shifted market. Scenario dependencies
    (paths and, for XVA, exposure) are returned with their explicit identity.
    With demand_scoped_market, deterministic swap runs build and return only
    the portfolio's required curves and their bootstrap dependencies.
    """
    if type(demand_scoped_market) is not bool:
        raise TypeError("demand_scoped_market must be bool")
    if demand_scoped_market and not isinstance(request, AnalyticsRequest):
        raise UnsupportedAnalyticsError("demand-scoped markets require a native AnalyticsRequest")
    if isinstance(request, ExposureRequest):
        return run_exposure(request)
    if isinstance(request, CompressedAnalyticsRequest):
        return execute_compressed(request)
    if not isinstance(request, AnalyticsRequest):
        raise TypeError("run requires an AnalyticsRequest, CompressedAnalyticsRequest or ExposureRequest")
    analytics = request.analytics
    if analytics.calibration:
        raise UnsupportedAnalyticsError("native LGM calibration requests are not yet available")
    scenario_requested = analytics.simulation or analytics.exposure or analytics.xva
    unsupported = tuple(trade.trade_id for trade in request.portfolio.trades
                        if not isinstance(trade, (Swap, BondContract, EquityOptionContract,
                                                  CallableBondContract, ConvertibleBondContract, InflationBondContract, MbsPoolContract,
                                                  BondForwardContract, BondRepoContract)))
    if unsupported:
        raise UnsupportedAnalyticsError(
            "native deterministic pricing does not support these trades: " + ", ".join(unsupported))
    non_swaps = tuple(trade.trade_id for trade in request.portfolio.trades if not isinstance(trade, Swap))
    if non_swaps and request.market.index_conventions:
        raise UnsupportedAnalyticsError("configured index registry is currently supported for native swap pricing only")
    if non_swaps and (scenario_requested or analytics.sensitivity):
        raise UnsupportedAnalyticsError(
            "native non-swap products support deterministic pricing only, not selected "
            "simulation, exposure, XVA or sensitivity analytics: " + ", ".join(non_swaps))
    if request.settings.include_settlement_date_flows and any(
            isinstance(trade, (CallableBondContract, ConvertibleBondContract))
            for trade in request.portfolio.trades):
        raise UnsupportedAnalyticsError("callable/convertible bond pricing requires ex-payment marks")
    if request.settings.include_settlement_date_flows and any(
            isinstance(trade, (BondForwardContract, BondRepoContract))
            for trade in request.portfolio.trades):
        raise UnsupportedAnalyticsError("bond forward/repo pricing requires ex-payment marks")
    if scenario_requested and (request.model is None or request.scenario is None):
        raise UnsupportedAnalyticsError("simulation requires explicit native model and scenario configuration")
    if analytics.xva and request.credit is None:
        raise UnsupportedAnalyticsError("XVA requires explicit static netting-set credit configuration")
    if analytics.sensitivity and request.risk is None:
        raise UnsupportedAnalyticsError("sensitivity requires explicit native factor shifts")
    selected_curve_ids = None
    if demand_scoped_market:
        if (non_swaps or not request.portfolio.trades or scenario_requested
                or not (analytics.pricing or analytics.sensitivity)):
            raise UnsupportedAnalyticsError(
                "demand-scoped markets require deterministic swap pricing or sensitivity")
        selected_curve_ids = selected_swap_curve_ids(request)

    def resolve(market):
        if selected_curve_ids is not None:
            market = replace(market, curves=tuple(
                spec for spec in market.curves if spec.curve_id in selected_curve_ids))
        return resolve_native_curves(market)

    built, calibrations = resolve(request.market)
    curves = {curve_id: curve.resolve(request.context.asof) for curve_id, curve in built.items()}
    market_result = _market_result(request, curves, built, calibrations)
    pricing = (_price(request, curves, built, cashflows_requested=analytics.cashflows)
               if analytics.pricing or analytics.sensitivity else None)
    paths, exposure, xva = (run_native_scenario(request, curves)
                             if scenario_requested else (None, None, None))
    sensitivity = None
    if analytics.sensitivity:
        def price_market(market):
            shifted = replace(request, market=market)
            resolved, _ = resolve(market)
            inputs = {key: curve.resolve(request.context.asof) for key, curve in resolved.items()}
            return sum(_price(shifted, inputs, resolved, cashflows_requested=False).npvs.values())

        sensitivity = run_native_sensitivity(
            request, base_npv=sum(pricing.npvs.values()), price_market=price_market,
            selected_curve_ids=selected_curve_ids)
    return AnalyticsResult(pricing if analytics.pricing else None, market_result,
                           paths, exposure, xva, sensitivity)


__all__ = ["run", "PreparedPlan", "EquityOptionPlan", "StagedScenarios", "SwapValuations",
           "EquityLogSpotStates", "EquityOptionValuations",
           "PairedCollateralRequest", "prepare", "simulate", "value", "exposure",
           "StagedExposureResult", "state_coordinate_delta", "paid_cashflow_ledger"]
