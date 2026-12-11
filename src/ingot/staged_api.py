"""Staged native LGM swap and European equity option valuation API.

The first vertical slice deliberately supports the existing exact, single
currency term-swap route only.  Preparation resolves the immutable cashflow
book and native market plan; simulation is the only stage that draws paths;
valuation accepts a supplied conditional market and never starts a generator.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.cashflows.native_path_book import compile_native_swap_path_book
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.equity_option import EquityOptionContract
from ingot.domain.native_analytics import NativeScenarioConfiguration
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_recipes import resolve_native_curves
from ingot.native_scenarios import prepare_native_lgm_market, _netting
from ingot.products.european_option_capability import (
    DatedEquityBlackOption, EQUITY_EUROPEAN_OPTION,
)
from ingot.products.swap_capability import SWAP
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.staged_swap_valuation import value_staged_swap
from ingot.staged_api_types import (
    PreparedPlan, EquityOptionPlan, StagedScenarios, SwapValuations,
    EquityLogSpotStates, EquityOptionValuations, PairedCollateralRequest, StagedExposureResult,
)


def prepare(*, request: AnalyticsRequest) -> PreparedPlan | EquityOptionPlan:
    """Resolve a supported native product plan without drawing random numbers."""
    if not isinstance(request, AnalyticsRequest):
        raise TypeError("prepare requires request=AnalyticsRequest")
    trades = request.portfolio.trades
    if len(trades) == 1 and isinstance(trades[0], EquityOptionContract):
        contract = trades[0]
        selection = request.product_market.equity_for(contract)
        if (contract.currency != request.context.base_currency
                or selection.spot.asof != request.context.asof):
            raise UnsupportedAnalyticsError(
                "staged equity options require the selected as-of date and reporting currency")
        built, _ = resolve_native_curves(request.market)
        market = selection.resolve(contract, built)
        DatedEquityBlackOption(contract, market)  # enforce lifecycle support during preparation
        return EquityOptionPlan(request, contract, market)
    if (request.scenario is None or request.model is None
            or request.model.currencies != (request.context.base_currency,)
            or request.model.fx_factors
            or any(not isinstance(trade, Swap) for trade in trades)):
        raise UnsupportedAnalyticsError(
            "staged API supports single-currency native LGM term swaps "
            "(including supported overnight coupons) or one European equity option")
    book = compile_native_swap_path_book(request.portfolio.trades, request.settings,
        request.market.index_conventions, allow_overnight=True)
    flows = book.term_cashflows
    built, _ = resolve_native_curves(request.market)
    curves = {key: curve.resolve(request.context.asof) for key, curve in built.items()}
    market_plan = prepare_native_lgm_market(request, flows, curves, initial_fx_spots={},
                                            overnight_coupons=book.overnight_coupons)
    assignments = _netting(request)
    return PreparedPlan(request, flows, book.overnight_coupons, market_plan, assignments)


def simulate(*, plan: PreparedPlan, observation_dates: tuple[date, ...] | None = None) -> StagedScenarios:
    """Generate paths once for a prepared plan, optionally on a re-prepared date grid."""
    if not isinstance(plan, PreparedPlan):
        if isinstance(plan, EquityOptionPlan):
            raise UnsupportedAnalyticsError(
                "equity log-spot states are caller supplied; use value with EquityLogSpotStates")
        raise TypeError("simulate requires a native LGM PreparedPlan")
    active = plan
    dates = (tuple(observation_dates) if observation_dates is not None
             else plan.request.scenario.observation_dates)
    if dates != plan.request.scenario.observation_dates:
        scenario = NativeScenarioConfiguration(dates, plan.request.scenario.path_count,
                                               plan.request.scenario.seed)
        active = prepare(request=replace(plan.request, scenario=scenario))
    market, _ = active.market_plan.generate()
    return StagedScenarios(market, dates, active)


def _dated_equity_option(plan: EquityOptionPlan) -> DatedEquityBlackOption:
    return DatedEquityBlackOption(plan.contract, plan.market)


def value(*, plan: PreparedPlan | EquityOptionPlan,
          scenarios: StagedScenarios | LgmScenarioMarket | EquityLogSpotStates
          ) -> SwapValuations | EquityOptionValuations:
    """Price explicit scenario states. This function does not generate paths."""
    if isinstance(plan, EquityOptionPlan):
        if not isinstance(scenarios, EquityLogSpotStates):
            raise TypeError("equity option value requires supplied EquityLogSpotStates")
        option = _dated_equity_option(plan)
        if (scenarios.date != option.market.asof
                or scenarios.identity.base_currency != plan.contract.currency):
            raise ValueError("equity states must match the selected option valuation date and currency")
        marks = EQUITY_EUROPEAN_OPTION.invoke(
            "value_on_states", option, scenarios.log_spots)
        base_npv = EQUITY_EUROPEAN_OPTION.invoke("price", option).npv
        return EquityOptionValuations(plan.contract.trade_id, plan.contract.netting_set,
            plan.contract.currency, scenarios.date, scenarios.identity, scenarios.log_spots,
            marks, base_npv)
    return value_staged_swap(
        plan=plan, scenarios=scenarios,
        price=lambda bindings: SWAP.invoke("value_on_states", bindings),
    )

def state_coordinate_delta(*, plan: PreparedPlan | EquityOptionPlan,
                           scenarios: StagedScenarios | LgmScenarioMarket | EquityLogSpotStates,
                           date: date, path_id: int, bump: float = 1e-5) -> Mapping[str, float]:
    """Return the product's explicit state-coordinate delta.

    Swaps use central FD ``dPV/dx_t`` on one LGM path state, not quote AAD.
    Equity options route to the declared analytic ``dPV/d(log spot)`` handler.
    Neither path draws random numbers or changes the supplied state arrays.
    """
    if isinstance(plan, EquityOptionPlan):
        if not isinstance(scenarios, EquityLogSpotStates):
            raise TypeError("equity state delta requires supplied EquityLogSpotStates")
        if (scenarios.date != plan.market.asof
                or scenarios.identity.base_currency != plan.contract.currency
                or scenarios.identity.measure_currency != plan.contract.currency):
            raise ValueError("equity states must match the selected option valuation date and currency")
        if date != scenarios.date or path_id not in scenarios.identity.path_ids:
            raise ValueError("equity state coordinate date and path ID must match supplied axes")
        if isinstance(bump, bool) or not np.isfinite(bump) or bump <= 0:
            raise ValueError("finite-difference state bump must be positive and finite")
        # The European option capability returns its analytic dPV/d(log spot).
        # ``bump`` is deliberately irrelevant on this analytic operation.
        col = scenarios.identity.path_ids.index(path_id)
        with np.errstate(over="ignore", invalid="ignore"):
            spot = float(np.exp(scenarios.log_spots[col]))
        if not np.isfinite(spot) or spot <= 0:
            raise ValueError("equity log-spot coordinate must map to a positive finite spot")
        market = replace(plan.market, spot=replace(plan.market.spot, value=spot))
        option = DatedEquityBlackOption(plan.contract, market)
        delta = EQUITY_EUROPEAN_OPTION.invoke("state_delta", option)
        return MappingProxyType({plan.contract.trade_id: float(delta)})
    return SWAP.invoke("state_delta", plan=plan, scenarios=scenarios, date=date,
                       path_id=path_id, bump=bump)

def paid_cashflow_ledger(*, valuations: SwapValuations, netting_set: str):
    from ingot.staged_api_exposure import paid_cashflow_ledger as implementation
    return implementation(valuations=valuations, netting_set=netting_set)


def exposure(*, valuations: SwapValuations | EquityOptionValuations,
             collateral=None, measures=()) -> StagedExposureResult:
    from ingot.staged_api_exposure import exposure as implementation
    return implementation(valuations=valuations, collateral=collateral, measures=measures)


__all__ = ["PreparedPlan", "EquityOptionPlan", "StagedScenarios", "SwapValuations",
           "EquityLogSpotStates", "EquityOptionValuations", "PairedCollateralRequest", "StagedExposureResult",
           "prepare", "simulate", "value", "exposure", "state_coordinate_delta",
           "paid_cashflow_ledger"]
