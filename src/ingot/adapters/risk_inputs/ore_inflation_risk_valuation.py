"""Prepared CPI/YY cashflow valuation on source risk scenarios.

Plain coupon amounts depend only on their selected CPI/YoY or IBOR curve and
fixings; discounting and FX are applied by the shared prepared risk kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.ore_inflation_market import SourceInflationSwap
from ingot.adapters.risk_inputs.ore_inflation_risk_axes import InflationRiskAxes, InflationRiskStates
from ingot.adapters.risk_inputs.ore_inflation_risk_types import SourceInflationRiskMarket
from ingot.adapters.risk_inputs.rates_fx_trade_valuation import (
    PreparedRiskCoupon, PreparedRiskTrade, value_prepared_risk_trade,
)
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.market_graph.cache import stable_digest
from ingot.products.inflation_swap import _inflation_cashflows
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation, RepricingResult, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift


def _prepared_nominal(trade: SourceInflationSwap) -> tuple[PreparedRiskCoupon, ...]:
    """Prepare IBOR fixing dates and effective at-par forward accrual once."""
    leg = trade.contract.floating_leg
    terms = leg.terms
    index = make_index(terms.index_name)
    days = index.fixingDays() if terms.fixing_days is None else terms.fixing_days
    rows = []
    for coupon in compile_schedule(terms):
        fixing = index.fixingCalendar().advance(
            ql.Date.from_date(coupon.accrual_start), -days, ql.Days)
        start, end, accrual = ql_ibor_coupon_projection_period(
            index, fixing, ql.Date.from_date(coupon.accrual_end), fixing_days=days,
            at_par=trade.market.use_at_par_coupons_trades)
        rows.append(PreparedRiskCoupon(
            trade.contract.currency, ql.Date.from_date(coupon.payment_date),
            coupon.notional * coupon.coupon_accrual * (-1 if coupon.payer else 1),
            coupon.spread, terms.index_name, fixing.to_date(), start, end, accrual,
        ))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class InflationRawTradeRisk:
    trade: SourceInflationSwap
    repricing: RepricingResult
    shifts: tuple[ResolvedShift, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    computed_raw_keys: tuple[RiskFactorKey, ...]
    source_invariant_keys: tuple[RiskFactorKey, ...]


def reprice_inflation_raw_trade(
    trade: SourceInflationSwap, source: SourceInflationRiskMarket, axes: InflationRiskAxes,
) -> InflationRawTradeRisk:
    """Use only actual payoff dependencies; retain native invariant cross scenarios."""
    curve = trade.market.inflation_curve
    active = set()
    for shift in axes.shifts:
        key = shift.key
        if (key.kind == "DISCOUNT_CURVE" and key.qualifier == trade.contract.currency
                or key.kind == "INDEX_CURVE" and key.qualifier == trade.market.projection_index
                or axes.inflation_references.get(key) == curve.curve_id
                or key.kind == "FX_SPOT" and key.qualifier ==
                f"{trade.contract.currency}/{trade.base_currency}"):
            active.add(key)
    pairs = tuple(pair for pair in axes.cross_pairs if active.intersection(pair))
    invariant = {key for pair in pairs for key in pair if key not in active}
    selected = tuple(s for s in axes.shifts if s.key in active | invariant)
    base_nodes = {s.key: axes.base_nodes[s.key] for s in selected}
    # Invariance is a product-property proof: this coupon-only same-currency
    # swap has exactly one discount, one IBOR and one inflation curve. The
    # foreign conversion factor is its only additional market dependency.
    nominal_rows = _prepared_nominal(trade)
    states = InflationRiskStates(source, axes)
    active_order = tuple(s.key for s in selected if s.key in active)
    inflation_order = tuple(k for k in active_order if k in axes.inflation_references)
    inflation_cache = {}
    valuation_cache = {}

    def evaluate(nodes):
        coord = tuple(nodes[k] for k in active_order)
        if coord in valuation_cache:
            npv, fingerprint = valuation_cache[coord]
            return ScenarioValuation(npv, fingerprint, reused=1)
        scenario = states.state({k: nodes[k] for k in active_order})
        inflation_coord = tuple(nodes[k] for k in inflation_order)
        cashflows = inflation_cache.get(inflation_coord)
        if cashflows is None:
            candidate = source.scenario_trade(
                trade, nominal=scenario.nominal, inflation_curve=scenario.inflation_curves[curve.curve_id])
            # QL determines each inflation coupon amount. Bare deterministic
            # coupon amounts can then be discounted by the same shared risk
            # kernel as nominal coupons. Neither curve nor rate is guessed.
            cashflows = tuple(PreparedRiskCoupon(
                trade.contract.currency, ql.Date.from_date(row.payment_date),
                row.signed_amount, 1.0) for row in _inflation_cashflows(candidate.contract, candidate.market))
            inflation_cache[inflation_coord] = cashflows
        prepared = PreparedRiskTrade(trade.contract.trade_id, trade.contract.currency,
                                     (*nominal_rows, *cashflows))
        npv = value_prepared_risk_trade(prepared, scenario.nominal.market)
        fingerprint = stable_digest((scenario.fingerprint, trade.contract.trade_id))
        valuation_cache[coord] = npv, fingerprint
        return ScenarioValuation(npv, fingerprint, rebuilt=1)

    # Independent complete cashflow evaluator remains the numerical gate for
    # the prepared state; do not accelerate a different product convention.
    full = source.scenario_trade(trade).price().npv * trade.local_to_base_fx
    fast = evaluate(base_nodes).npv
    if abs(full-fast) > max(1e-7, abs(full)*1e-12):
        raise UnsupportedInputError("prepared inflation scenario differs from full QL cashflow valuation")
    result = reprice_factor_sensitivities(shifts=selected, base_values=base_nodes,
                                         compute_gamma=source.compute_gamma,
                                         evaluate=evaluate, cross_pairs=pairs)
    return InflationRawTradeRisk(trade, result, selected, base_nodes,
                                 tuple(s.key for s in selected if s.key in active),
                                 tuple(s.key for s in selected if s.key in invariant))
