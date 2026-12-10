"""Sparse row/ordinal CPU tensor execution for exact ORE source swap bindings.

Source fixing/reset decisions are reused from the ordinary local and CCS
schedulers.  Only one date row's unique bond/forward tensors are retained;
within each coupon ordinal every target is unique, so the exact per-trade
addition order is preserved without a dense trade-by-coupon incidence cube.
"""
from __future__ import annotations

from itertools import groupby
from math import copysign, isfinite
from typing import NamedTuple

from ingot.scenario_pricing.ccs_lgm import _flows
from ingot.scenario_pricing.ccs_lgm_cashflows import (
    CcsPathCashflows, CcsIndexQuery, CcsFxQuery, ccs_coupon_amount,
)
from ingot.scenario_pricing.lgm_swap_paths import (
    ResolvedForwardSource, iter_resolved_swap_terms, _backfill_sources,
    _evaluate_forward, local_swap_coupon_amount,
)
from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket


class _PrincipalTerm(NamedTuple):
    target: int
    flow: object


class _CcsCouponTerm(NamedTuple):
    target: int
    flow: object


class _LocalTerm(NamedTuple):
    target: int
    term: object


class _RowCashflows(CcsPathCashflows):
    """Same source economics; cache scalar expands and exact reset vectors."""

    def __init__(self, bindings, market):
        super().__init__(bindings, market)
        self.torch = market.torch
        self.constants = {}
        self.reset_values = {}

    def full(self, value):
        value = float(value)
        if not isfinite(value):
            raise ValueError("source cashflow constant must be finite")
        key = value if value else ("zero", copysign(1.0, value))
        if key not in self.constants:
            self.constants[key] = self.torch.tensor(value, dtype=self.torch.float64).expand(self.path_count)
        return self.constants[key]

    def reset_notional(self, reset, currency, value_date, fixed_notional, pseudo_fx):
        key = (reset, currency, fixed_notional)
        if key not in self.reset_values:
            self.reset_values[key] = super().reset_notional(reset, currency, value_date, fixed_notional, pseudo_fx)
        return self.reset_values[key]


def _local_rows(bindings, dates):
    if bindings is None:
        return iter(())
    terms = iter_resolved_swap_terms(bindings.cashflows, dates, bindings.observed_fixings,
        bindings.index_periods, bindings.index_backfills, bindings.asof_fixing_treatment)
    return groupby(terms, key=lambda term: term.row)


def _add_payment(bonds, currency, pay_date):
    bonds.append((currency, pay_date, None))


def _add_reset_queries(evaluator, flow, day, bonds):
    reset = flow.reset_notional
    if reset is None or flow.currency != reset.domestic_currency:
        return
    quote = evaluator.reset_quote_source(reset, day)
    if isinstance(quote, CcsFxQuery):
        for currency in (quote.base_currency, quote.quote_currency):
            bonds.append((currency, quote.maturity_date, None))
            if quote.spot_value_date is not None:
                bonds.append((currency, quote.spot_value_date, None))


def _build_row(day, ccs_flows, local_terms, targets, evaluator):
    """Compile one exact row's sparse target-to-market-coordinate incidence."""
    ordinals, bonds, forwards = {}, [], []
    for trade, flows in ccs_flows:
        ordinal = 0
        for payment, kind, flow in flows:
            if payment <= day:
                continue
            group = ordinals.setdefault(ordinal, ([], [], []))
            if kind == "coupon":
                rate = evaluator.coupon_rate_source(flow, day)
                if isinstance(rate, CcsIndexQuery):
                    forwards.append(rate)
                group[0].append(_CcsCouponTerm(targets[trade], flow))
            else:
                group[1].append(_PrincipalTerm(targets[trade], flow))
            _add_payment(bonds, flow.currency, payment)
            _add_reset_queries(evaluator, flow, day, bonds)
            ordinal += 1
    for term in local_terms:
        flow = term.flow
        group = ordinals.setdefault(term.ordinal, ([], [], []))
        group[2].append(_LocalTerm(targets[flow.trade_id], term))
        _add_payment(bonds, flow.currency, flow.pay_date)
        if isinstance(term.rate, ResolvedForwardSource) and term.backfill_key is None:
            index, valuation, period = term.rate
            if valuation != day:
                raise ValueError("local future term differs from its source valuation row")
            forwards.append((index, period.value_date, period.maturity_date, period.accrual))
    return tuple(groups for _, groups in sorted(ordinals.items())), bonds, forwards


def _stack_scalars(torch, values):
    return torch.tensor(values, dtype=torch.float64)[:, None]


def _ccs_coupon_values(evaluator, rows, day, pseudo_rates, pseudo_fx):
    torch = evaluator.torch
    flows = [row.flow for row in rows]
    notionals = torch.stack([evaluator.reset_notional(flow.reset_notional, flow.currency, day,
                         flow.fixed_notional, pseudo_fx) for flow in flows])
    rates = torch.stack([evaluator.coupon_rate(flow, day, pseudo_rates) for flow in flows])
    sign = _stack_scalars(torch, [-1.0 if flow.payer else 1.0 for flow in flows])
    accrual = _stack_scalars(torch, [flow.accrual for flow in flows])
    spread = _stack_scalars(torch, [flow.spread for flow in flows])
    return ccs_coupon_amount(notionals, rates, sign, accrual, spread)


def _local_values(evaluator, market, rows, local_pseudo):
    torch = evaluator.torch
    rates, scales, spreads, gearings = [], [], [], []
    for row in rows:
        term, flow = row.term, row.term.flow
        if term.backfill_key is not None:
            rate = local_pseudo[term.backfill_key]
        elif isinstance(term.rate, ResolvedForwardSource):
            rate = _evaluate_forward(market, term.rate)
        else:
            rate = evaluator.full(term.rate)
        rates.append(rate)
        scale = flow.notional * flow.accrual
        scales.append(-scale if flow.payer else scale)
        spreads.append(flow.spread)
        gearings.append(flow.gearing)
    return local_swap_coupon_amount(_stack_scalars(torch, scales), torch.stack(rates),
                                     _stack_scalars(torch, spreads),
                                     _stack_scalars(torch, gearings))


def _accumulate(market, result, day, target_ids, flows, amounts, evaluator):
    """Sparse ordered addition for disjoint targets, as in the AAD sparse plan."""
    torch = market.torch
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("a source coupon ordinal cannot contain repeated targets")
    currencies = tuple(currency for currency, _ in flows)
    discounts = torch.stack([market.conditional_bond(currency, day, payment)
                             for currency, payment in flows])
    values = amounts * discounts
    if any(currency != market.measure_currency for currency in currencies):
        conversion = torch.stack([evaluator.full(1.0) if currency == market.measure_currency else
                         market.fx_spot(currency, market.measure_currency, day) for currency in currencies])
        values = values * conversion
    if not bool(values.isfinite().all()):
        raise ValueError("source batched cashflow marks must be finite")
    indices = torch.tensor(target_ids, dtype=torch.long)
    result.index_copy_(0, indices, result.index_select(0, indices) + values)


def price_ore_torch_swap_batches(ccs, ordinary, trade_ids, market: OreTorchScenarioMarket):
    """Actual CPU float64 row-batched source swap marks; no graph or fallback."""
    if (not isinstance(market, OreTorchScenarioMarket) or market.source_market is not ccs.market
            or (ordinary is not None and market.source_market is not ordinary.market)):
        raise ValueError("source swap batch requires exact source market bindings")
    torch = market.torch
    dates = ccs.market.paths.grid.calendar_dates
    targets = {trade: i for i, trade in enumerate(trade_ids)}
    if len(targets) != len(trade_ids):
        raise ValueError("source swap batch trade IDs must be unique")
    ccs_flows = tuple((contract.trade_id, _flows(contract)) for contract in ccs.book.contracts)
    evaluator = _RowCashflows(ccs, market)
    raw = torch.zeros((len(dates), len(trade_ids), market.path_count), dtype=torch.float64)
    with torch.no_grad(), market.reuse_bonds_by_row():
        # Keep the exact existing eager source pseudo-fixing choices. Forward
        # values remain attached to their actual fixing-update row, not the
        # row on which a prior fixing is consumed.
        pseudo_rates = evaluator.backfilled_rates()
        pseudo_fx = evaluator.backfilled_fx()
        local_pseudo = ({key: _evaluate_forward(market, source)
                         for key, source in _backfill_sources(ordinary.cashflows, ordinary.index_backfills).items()}
                        if ordinary is not None else {})
        local_rows = _local_rows(ordinary, dates)
        upcoming = next(local_rows, None)
        # The final published cube is bounded by the outer source path slab;
        # each ordinal additionally caps temporary tensor matrices by paths.
        width = max(1, (16 * 1024**2) // (market.path_count * 8 * 8))
        for row, day in enumerate(dates):
            local_terms = tuple(upcoming[1]) if upcoming is not None and upcoming[0] == row else ()
            if local_terms:
                upcoming = next(local_rows, None)
            evaluator.reset_values.clear()
            ordinals, bonds, forwards = _build_row(day, ccs_flows, local_terms, targets, evaluator)
            market.prefetch_bonds(day, bonds)
            market.prefetch_forwards(day, forwards)
            result = raw[row]
            for coupons, principals, locals_ in ordinals:
                for first in range(0, len(coupons), width):
                    rows = coupons[first:first+width]
                    _accumulate(market, result, day, [term.target for term in rows],
                        [(term.flow.currency, term.flow.payment_date) for term in rows],
                        _ccs_coupon_values(evaluator, rows, day, pseudo_rates, pseudo_fx), evaluator)
                for first in range(0, len(principals), width):
                    rows = principals[first:first+width]
                    _accumulate(market, result, day, [term.target for term in rows],
                        [(term.flow.currency, term.flow.payment_date) for term in rows],
                        torch.stack([evaluator.signed_principal_amount(term.flow, day, pseudo_fx) for term in rows]), evaluator)
                for first in range(0, len(locals_), width):
                    rows = locals_[first:first+width]
                    _accumulate(market, result, day, [term.target for term in rows],
                        [(term.term.flow.currency, term.term.flow.pay_date) for term in rows],
                        _local_values(evaluator, market, rows, local_pseudo), evaluator)
    if upcoming is not None:
        raise ValueError("local source terms exceed the exact scenario date axis")
    return {trade: raw[:, i].numpy() for i, trade in enumerate(trade_ids)}
