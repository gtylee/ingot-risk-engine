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
from ingot.domain.cashflows import CashflowSpec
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


def _price_swap_marks(request: AnalyticsRequest, cashflows: tuple[CashflowSpec, ...],
                      market: LgmScenarioMarket):
    """Shared staged valuation kernel used by the compatibility run route."""
    return _price_bound_swap_marks(_bindings(request, cashflows, market))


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
        valuations = value(plan=plan, scenarios=shifted_market)
        return {key: float(array[row, col]) for key, array in valuations.marks.items()}

    plus, minus = repriced(1.), repriced(-1.)
    return MappingProxyType({key: (plus[key] - minus[key]) / (2. * bump) for key in plus})


def paid_cashflow_ledger(*, valuations: SwapValuations, netting_set: str):
    """Create a same-identity signed payment ledger from the valued coupons."""
    from ingot.collateral.types import PaidCashflowLedger
    if not isinstance(valuations, SwapValuations):
        raise TypeError("paid_cashflow_ledger requires valuations=SwapValuations")
    if (not isinstance(netting_set, str) or not netting_set.strip()
            or netting_set not in valuations.assignments.netting_sets):
        raise ValueError("paid cashflow ledger requires an assigned netting set")
    rows = []
    for trade_id, assigned in zip(valuations.trade_ids, valuations.assignments.netting_sets):
        if assigned != netting_set:
            continue
        for index, day in enumerate(valuations.dates):
            amount = valuations.paid_flows[trade_id][index]
            if np.any(amount):
                rows.append((day, f"{trade_id}:{day.isoformat()}", amount))
    rows.sort(key=lambda row: (row[0], row[1]))
    return PaidCashflowLedger(
        ledger_id=f"staged-paid:{valuations.identity.run_id}:{netting_set}",
        netting_set=netting_set, payment_ids=tuple(row[1] for row in rows),
        payment_dates=tuple(row[0] for row in rows),
        amounts=tuple(tuple(float(x) for x in row[2]) for row in rows),
        currency=valuations.identity.measure_currency, path_ids=valuations.identity.path_ids,
        identity=valuations.identity)


def _equity_option_exposure(valuations: EquityOptionValuations, measures):
    from ingot.domain.exposure_request import EPE, ENE, PFE, DigitalCV
    from ingot.native_exposure_sampling import ExposureMeasureResult, PFEResult
    from ingot.exposure.weighted_estimation import estimate_pfe
    selected = tuple(measures) or (EPE(), ENE(), PFE())
    if any(not isinstance(item, (EPE, ENE, PFE)) for item in selected):
        raise UnsupportedAnalyticsError("equity staged exposure supports EPE, ENE and empirical PFE")
    if any(isinstance(item, PFE) and isinstance(item.method, DigitalCV) for item in selected):
        raise UnsupportedAnalyticsError("DigitalCV requires retained Gaussian innovations")
    marks = valuations.marks
    weights = np.ones(len(marks))
    epe = (float(np.maximum(marks, 0.).mean())
           if any(isinstance(item, EPE) for item in selected) else None)
    ene = (float(np.maximum(-marks, 0.).mean())
           if any(isinstance(item, ENE) for item in selected) else None)
    pfe = []
    for measure in (item for item in selected if isinstance(item, PFE)):
        estimate = estimate_pfe(marks, np.zeros((len(marks), 0)), weights,
                                 measure.quantile, measure.method)
        pfe.append(PFEResult(measure, (estimate[0],), (estimate[1],)))
    result = ExposureMeasureResult(
        (epe,) if epe is not None else None,
        (ene,) if ene is not None else None, tuple(pfe), None, None)
    return StagedExposureResult({valuations.netting_set: result})


def exposure(*, valuations: SwapValuations | EquityOptionValuations,
             collateral=None, measures=()) -> StagedExposureResult:
    """Aggregate exact signed swap marks for typed exposure measures.

    Optional collateral carries explicit margin and closeout schedules plus
    already accumulated, signed gap cashflows. Both ledgers consume these same
    exact marks and identities.
    """
    if isinstance(valuations, EquityOptionValuations):
        if collateral is not None:
            raise UnsupportedAnalyticsError("equity option states do not supply a swap collateral ledger")
        return _equity_option_exposure(valuations, measures)
    if not isinstance(valuations, SwapValuations):
        raise TypeError("exposure requires staged swap or equity option valuations")
    if collateral is not None and not isinstance(collateral, PairedCollateralRequest):
        raise TypeError("collateral must be PairedCollateralRequest")
    from ingot.domain.exposure_request import EPE, ENE, PFE, DigitalCV
    selected = tuple(measures)
    if not selected:
        selected = (EPE(), ENE(), PFE())
    known = (EPE, ENE, PFE)
    if any(not isinstance(item, known) for item in selected):
        raise UnsupportedAnalyticsError("staged exposure currently supports EPE, ENE and PFE")
    from ingot.native_exposure_sampling import ExposureMeasureResult, PFEResult
    from ingot.exposure.weighted_estimation import estimate_pfe
    output = {}
    npath = len(valuations.identity.path_ids)
    weights = np.ones(npath)
    for netting_set in dict.fromkeys(valuations.assignments.netting_sets):
        trade_keys = tuple(key for key, net in zip(valuations.trade_ids,
                                                   valuations.assignments.netting_sets)
                           if net == netting_set)
        netted = np.add.reduce([valuations.marks[key] for key in trade_keys])
        epe = (tuple(float(np.maximum(netted[i], 0.).mean()) for i in range(len(valuations.dates)))
               if any(isinstance(item, EPE) for item in selected) else None)
        ene = (tuple(float(np.maximum(-netted[i], 0.).mean()) for i in range(len(valuations.dates)))
               if any(isinstance(item, ENE) for item in selected) else None)
        pfes = []
        for item in (measure for measure in selected if isinstance(measure, PFE)):
            if isinstance(item.method, DigitalCV):
                raise UnsupportedAnalyticsError(
                    "DigitalCV requires retained Gaussian innovations; use empirical PFE in this staged slice")
            estimates = tuple(estimate_pfe(netted[i], np.zeros((npath, i)), weights,
                                           item.quantile, item.method)
                              for i in range(len(valuations.dates)))
            pfes.append(PFEResult(item, tuple(row[0] for row in estimates),
                                  tuple(row[1] for row in estimates)))
        output[netting_set] = ExposureMeasureResult(epe, ene, tuple(pfes), None, None)
    if collateral is None:
        return StagedExposureResult(output)
    if collateral.netting_set not in output:
        raise ValueError("paired collateral netting set is absent from valuation assignments")
    if (collateral.gap_cashflows.identity != valuations.identity
            or collateral.gap_cashflows.path_ids != valuations.identity.path_ids
            or collateral.gap_cashflows.netting_set != collateral.netting_set):
        raise ValueError("gap cashflows must use the exact valuation scenario and netting set")
    if (collateral.margin_schedule.dates != valuations.dates
            or not set(collateral.closeout_schedule.default_dates) <= set(valuations.dates)
            or not set(collateral.closeout_schedule.closeout_dates) <= set(valuations.dates)):
        raise ValueError("collateral and closeout events must lie on the exact valued date grid")
    from ingot.collateral.adapter import (
        collateral_paths_from_raw_marks, collateralized_closeout_from_raw_marks,
    )
    vm = collateral_paths_from_raw_marks(valuations.raw_cube, valuations.assignments,
        collateral.netting_set, collateral.margin_schedule, collateral.terms,
        expected_identity=valuations.identity, initial_vm=collateral.initial_vm)
    closeout = collateralized_closeout_from_raw_marks(valuations.raw_cube,
        valuations.assignments, collateral.netting_set, collateral.margin_schedule,
        collateral.closeout_schedule, collateral.gap_cashflows, collateral.terms,
        expected_identity=valuations.identity, initial_vm=collateral.initial_vm)
    return StagedExposureResult(output, vm, closeout)


__all__ = ["PreparedPlan", "EquityOptionPlan", "StagedScenarios", "SwapValuations",
           "EquityLogSpotStates", "EquityOptionValuations", "PairedCollateralRequest", "StagedExposureResult",
           "prepare", "simulate", "value", "exposure", "state_coordinate_delta",
           "paid_cashflow_ledger"]
