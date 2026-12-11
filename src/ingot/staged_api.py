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
from ingot.exposure.native import raw_mark_cube
from ingot.market.native_recipes import resolve_native_curves
from ingot.native_scenarios import prepare_native_lgm_market, _bindings, _netting
from ingot.products.european_option_capability import (
    DatedEquityBlackOption, EQUITY_EUROPEAN_OPTION,
)
from ingot.products.swap_capability import SWAP
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    ResolvedForwardSource, iter_resolved_swap_terms,
)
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
            "staged API supports single-currency native LGM term swaps or one European equity option")
    book = compile_native_swap_path_book(request.portfolio.trades, request.settings,
        request.market.index_conventions, allow_overnight=False)
    flows = book.term_cashflows
    built, _ = resolve_native_curves(request.market)
    curves = {key: curve.resolve(request.context.asof) for key, curve in built.items()}
    market_plan = prepare_native_lgm_market(request, flows, curves, initial_fx_spots={})
    assignments = _netting(request)
    return PreparedPlan(request, flows, market_plan, assignments)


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


def _paid_paths(plan: PreparedPlan, market: LgmScenarioMarket, bindings) -> dict[str, np.ndarray]:
    dates, paths = market.paths.grid.calendar_dates, market.paths
    result = {trade.trade_id: np.zeros((len(dates), len(paths.path_ids)), dtype=float)
              for trade in plan.request.portfolio.trades}
    rates = {(term.flow.trade_id, term.flow.leg_no, term.flow.cashflow_no, term.row): term.rate
             for term in iter_resolved_swap_terms(bindings.cashflows, dates,
                 bindings.observed_fixings, bindings.index_periods, bindings.index_backfills,
                 bindings.asof_fixing_treatment)}
    for flow in bindings.cashflows:
        if flow.pay_date <= dates[0]:
            continue
        fixing = flow.fixing_date
        # The pathwise paid amount uses the exact contractual reset date. It
        # must not take a later scenario row at (or after) coupon payment.
        row = 0 if fixing is None or fixing <= dates[0] else dates.index(fixing)
        rate = rates.get((flow.trade_id, flow.leg_no, flow.cashflow_no, row))
        if rate is None:
            raise ValueError(f"swap payment has no resolved paid coupon rate: "
                             f"{flow.trade_id}/{flow.leg_no}/{flow.cashflow_no} at grid row {row}")
        if isinstance(rate, ResolvedForwardSource):
            rate = market.forward_rate(rate.index, rate.valuation_date, rate.period.value_date,
                                       rate.period.maturity_date, rate.period.accrual)
        amount = flow.notional * flow.accrual * (flow.gearing * np.asarray(rate) + flow.spread)
        if flow.payer:
            amount = -amount
        result[flow.trade_id][dates.index(flow.pay_date)] += amount
    return result


def _price_bound_swap_marks(bindings):
    return SWAP.invoke("value_on_states", bindings).marks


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
    if not isinstance(plan, PreparedPlan):
        raise TypeError("value requires plan=PreparedPlan")
    active_plan = plan
    market = scenarios.market if isinstance(scenarios, StagedScenarios) else scenarios
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("value requires supplied LgmScenarioMarket scenario states")
    if isinstance(scenarios, StagedScenarios):
        active_plan = scenarios.plan
        if replace(active_plan.request, scenario=plan.request.scenario) != plan.request:
            raise ValueError("scenario set was prepared for different request economics")
    expected = active_plan.market_plan
    paths = market.paths
    if (market.spec != expected.spec or paths.grid != expected.grid
            or paths.model_spec_fingerprint != expected.model_spec_fingerprint
            or paths.curve_fingerprints != expected.curve_fingerprints
            or paths.index_convention_identity != expected.index_convention_identity
            or paths.identity.clock_reference_date != plan.request.context.asof
            or len(set(paths.path_ids)) != len(paths.path_ids)):
        raise ValueError("supplied scenario states differ from prepared model, curves, grid or identity")
    bindings = _bindings(active_plan.request, active_plan.cashflows, market)
    marks_by_trade = _price_bound_swap_marks(bindings)
    # Paid-flow resolution shares these exact immutable bindings and market.
    trade_ids = tuple(trade.trade_id for trade in active_plan.request.portfolio.trades)
    marks = {key: marks_by_trade[key] for key in trade_ids}
    cube = raw_mark_cube(paths=paths, marks=marks, trade_ids=trade_ids)
    return SwapValuations(paths.grid.calendar_dates, paths.identity, trade_ids, marks,
                          _paid_paths(active_plan, market, bindings), cube, active_plan.assignments)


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
    if not isinstance(plan, PreparedPlan):
        raise TypeError("state_coordinate_delta requires a staged swap or equity option plan")
    active_plan = plan
    if isinstance(scenarios, StagedScenarios):
        active_plan = scenarios.plan
        if replace(active_plan.request, scenario=plan.request.scenario) != plan.request:
            raise ValueError("scenario set was prepared for different request economics")
    market = scenarios.market if isinstance(scenarios, StagedScenarios) else scenarios
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("state_coordinate_delta requires supplied LgmScenarioMarket states")
    if isinstance(bump, bool) or not np.isfinite(bump) or bump <= 0:
        raise ValueError("finite-difference state bump must be positive and finite")
    paths = market.paths
    if date not in paths.grid.calendar_dates or path_id not in paths.path_ids:
        raise ValueError("state coordinate date and path ID must exist on supplied axes")
    row, col = paths.grid.calendar_dates.index(date), paths.path_ids.index(path_id)
    if row == 0:
        raise ValueError("the as-of LGM state is fixed at zero and has no free state coordinate")
    currency = paths.measure_currency
    params = dict(market.spec.rate_params)[currency]
    from ingot.simulation.lgm import LGM1F
    model = LGM1F(params)
    idx = paths.grid.model_times[row]
    curve = dict(market.spec.rate_curves)[currency]

    def repriced(sign):
        states = {key: np.array(paths.rate_states[key], copy=True) for key in paths.rate_states}
        states[currency][row, col] += sign * bump
        numeraires = {key: np.array(paths.numeraires[key], copy=True) for key in paths.numeraires}
        numeraires[currency][row, col] = model.numeraire(idx, states[currency][row, col], curve)
        shifted_paths = replace(paths, rate_states=states, numeraires=numeraires)
        shifted_market = LgmScenarioMarket(shifted_paths, market.spec, market.discount_curves,
            market.projection_curves, additional_yield_curves=market.additional_yield_curves,
            fixing_update_dates=market.fixing_update_dates)
        valuations = value(plan=active_plan, scenarios=shifted_market)
        return {key: float(array[row, col]) for key, array in valuations.marks.items()}

    plus, minus = repriced(1.), repriced(-1.)
    return MappingProxyType({key: (plus[key] - minus[key]) / (2. * bump) for key in plus})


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
