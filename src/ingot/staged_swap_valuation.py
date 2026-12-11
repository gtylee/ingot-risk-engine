"""Shared valuation and state delta for resolved staged native swap plans."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.exposure.native import raw_mark_cube
from ingot.native_scenarios import _bindings
from ingot.scenario_pricing.lgm_overnight_path_marks import iter_overnight_rate_path_states
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings
from ingot.conventions.indices import make_index
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import ResolvedForwardSource, iter_resolved_swap_terms
from ingot.simulation.lgm import LGM1F
from ingot.staged_api_types import PreparedPlan, StagedScenarios, SwapValuations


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
    if bindings.overnight_coupons:
        indices = {}
        for coupon in bindings.overnight_coupons:
            if coupon.index not in indices:
                history = {day: value for (name, day), value
                           in bindings.overnight_observed_fixings.items() if name == coupon.index}
                indices[coupon.index] = LgmIndexFixings(
                    market, coupon.index,
                    make_index(coupon.index, override=plan.request.market.index_conventions.override(coupon.index)),
                    history)
        final_rates = {}
        observed = bindings.overnight_observed_fixings
        for coupon, row, _prefix, _remaining, rate in iter_overnight_rate_path_states(
                bindings.overnight_coupons, dates, market, indices):
            last_fixing = coupon.fixing_dates[-1]
            if dates[row] == last_fixing:
                final_rates[(coupon.trade_id, coupon.leg_no, coupon.cashflow_no)] = rate
        for coupon in bindings.overnight_coupons:
            if coupon.pay_date <= dates[0]:
                continue
            key = (coupon.trade_id, coupon.leg_no, coupon.cashflow_no)
            rate = final_rates.get(key)
            # A fully fixed but unpaid coupon has no scenario event row at its
            # final fixing. Reconstruct its contractual compounded rate from
            # the same daily observations used by the ordinary pricing path.
            if rate is None and coupon.fixing_dates[-1] <= dates[0]:
                product = 1.0
                for fixing, weight in zip(coupon.fixing_dates, coupon.weights, strict=True):
                    product *= 1.0 + observed[coupon.index, fixing] * weight
                rate = (product - 1.0) / coupon.rate_accrual
            if rate is None:
                raise ValueError(f"overnight payment has no resolved paid coupon rate: {key}")
            amount = coupon.notional * coupon.accrual * (coupon.gearing * rate + coupon.spread)
            if coupon.payer:
                amount = -amount
            result[coupon.trade_id][dates.index(coupon.pay_date)] += amount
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
    marks_by_trade = price(bindings).marks
    # Paid-flow resolution shares these exact immutable bindings and market.
    trade_ids = tuple(trade.trade_id for trade in active_plan.request.portfolio.trades)
    marks = {key: marks_by_trade[key] for key in trade_ids}
    cube = raw_mark_cube(paths=paths, marks=marks, trade_ids=trade_ids)
    return SwapValuations(paths.grid.calendar_dates, paths.identity, trade_ids, marks,
                          _paid_paths(active_plan, market, bindings), cube, active_plan.assignments)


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

