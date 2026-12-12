"""Shared valuation and state delta for resolved staged native swap plans."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.exposure.native import raw_mark_cube
from ingot.native_scenarios import _bindings
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings
from ingot.simulation.lgm import LGM1F
from ingot.staged_api_types import PreparedPlan, StagedScenarios, SwapValuations


class _SwapPaymentCapture:
    """Record the same signed amount used in a coupon's final fixing mark.

    Only requested by staged single-currency valuation. Ordinary marks need
    neither a payment cube nor a second pass over coupon fixings.
    """

    def __init__(self, bindings: LgmSwapPathBindings, trade_ids: tuple[str, ...]):
        paths = bindings.market.paths
        dates = paths.grid.calendar_dates
        self._shape = (len(dates), len(paths.path_ids))
        self._trade_ids = trade_ids
        self._date_rows = {day: row for row, day in enumerate(dates)}
        self._live = tuple(flow for flow in (*bindings.cashflows, *bindings.overnight_coupons)
                           if flow.pay_date > dates[0])
        self._amounts = {}

    @staticmethod
    def _key(flow):
        return flow.trade_id, flow.leg_no, flow.cashflow_no

    def record(self, flow, amount):
        key = self._key(flow)
        if key in self._amounts:
            raise ValueError(f"duplicate swap payment capture: {key}")
        self._amounts[key] = amount

    def finish(self) -> dict[str, np.ndarray]:
        result = {trade: np.zeros(self._shape, dtype=float) for trade in self._trade_ids}
        # Keep contractual allocation order, independent of the fixing order in
        # which the mark traversal discovered the individual paid amounts.
        for flow in self._live:
            key = self._key(flow)
            if key not in self._amounts:
                raise ValueError(f"swap payment has no resolved paid coupon rate: {key}")
            result[flow.trade_id][self._date_rows[flow.pay_date]] += self._amounts[key]
        return result


def value_staged_swap(*, plan: PreparedPlan, scenarios: StagedScenarios | LgmScenarioMarket,
                      price) -> SwapValuations:
    """Value at the supplied states with the selected swap pricing operation."""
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
    bindings = _bindings(active_plan.request, active_plan.cashflows, market,
                          overnight_coupons=active_plan.overnight_coupons)
    trade_ids = tuple(trade.trade_id for trade in active_plan.request.portfolio.trades)
    paid = _SwapPaymentCapture(bindings, trade_ids)
    marks_by_trade = price(bindings, capture_payment=paid.record).marks
    marks = {key: marks_by_trade[key] for key in trade_ids}
    cube = raw_mark_cube(paths=paths, marks=marks, trade_ids=trade_ids)
    return SwapValuations(paths.grid.calendar_dates, paths.identity, trade_ids, marks,
                          paid.finish(), cube, active_plan.assignments)


def swap_state_coordinate_delta(*, plan: PreparedPlan,
                                scenarios: StagedScenarios | LgmScenarioMarket,
                                date: date, path_id: int, bump: float, price) -> Mapping[str, float]:
    """Central finite difference on one supplied LGM coordinate."""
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
        valuations = value_staged_swap(plan=active_plan, scenarios=shifted_market, price=price)
        return {key: float(array[row, col]) for key, array in valuations.marks.items()}

    plus, minus = repriced(1.), repriced(-1.)
    return MappingProxyType({key: (plus[key] - minus[key]) / (2. * bump) for key in plus})

