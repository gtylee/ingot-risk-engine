"""Optional graph-preserving CCS path marks on the exact bound numerical market."""
from __future__ import annotations

from ingot.scenario_pricing.ccs_lgm import _flows, _source_hashes
from ingot.scenario_pricing.ccs_lgm_cashflows import CcsPathCashflows
from ingot.scenario_pricing.ccs_lgm_types import LgmCCSPathBindings, LgmCCSPathMarks


def _needed_backfills(bindings, dates):
    """Only retain graph dependencies of live payments in this date slab."""
    first, last = dates[0], dates[-1]
    rates, fx = set(), set()
    for contract in bindings.book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date > first and coupon.fixing_date is not None
                    and coupon.fixing_date < last):
                rates.add((coupon.trade_id, coupon.leg_no, coupon.number))
        for payment_date, _, flow in _flows(contract):
            reset = flow.reset_notional
            if reset is not None and payment_date > first and reset.fixing_date < last:
                fx.add((reset.source_fx_index, reset.fixing_date))
    return rates, fx


def evaluate_torch_ccs_lgm_marks(bindings: LgmCCSPathBindings, market, *,
                                 date_start: int = 0, date_stop: int | None = None):
    """Graph-bearing [date,path] marks on one contiguous, source-bound slab.

    'market' supplies Torch float64 conditional curves and oriented FX vectors
    on the exact existing source path grid. Observed history is fixed;
    forecast and ORE pseudo-fixed rates/FX remain graph dependencies of their
    actual evaluation dates. No path resimulation, cube rounding or detach.
    The caller owns the market's graph workspace and contiguous path slice.
    """
    evaluator = CcsPathCashflows(bindings, market)
    backend = evaluator.backend
    if backend.identity.name != "torch" or backend.identity.device != "cpu":
        raise ValueError("CCS graph valuation requires CPU Torch float64")
    all_dates = bindings.market.paths.grid.calendar_dates
    stop = len(all_dates) if date_stop is None else date_stop
    if (type(date_start) is not int or type(stop) is not int
            or not 0 <= date_start < stop <= len(all_dates)):
        raise ValueError("CCS graph valuation requires an exact contiguous source date slab")
    dates = all_dates[date_start:stop]
    trade_ids = tuple(contract.trade_id for contract in bindings.book.contracts)
    rows = {trade: [] for trade in trade_ids}
    flows = tuple((contract.trade_id, payment_date, kind, flow)
                  for contract in bindings.book.contracts
                  for payment_date, kind, flow in _flows(contract))
    rate_keys, fx_keys = _needed_backfills(bindings, dates)
    with market.reuse_bonds_by_row():
        pseudo_rates = evaluator.backfilled_rates(rate_keys)
        pseudo_fx = evaluator.backfilled_fx(fx_keys)
        # Functional ordered addition retains exactly the original per-trade
        # coupon/principal order, and avoids repeated-index/in-place graph writes.
        for day in dates:
            row = {trade: evaluator.full(0.) for trade in trade_ids}
            for trade, payment, kind, flow in flows:
                if payment <= day:
                    continue
                amount = evaluator.flow_amount(flow, kind, day, pseudo_rates, pseudo_fx)
                value = market.cashflow_mark(flow.currency, amount, day, payment)
                if value.shape != (evaluator.path_count,):
                    raise ValueError("CCS graph market returned the wrong ordered path slice")
                row[trade] = row[trade] + value
            for trade in trade_ids:
                rows[trade].append(row[trade])
    return {trade: backend.stack(values) for trade, values in rows.items()}


def price_torch_ccs_lgm_marks(bindings: LgmCCSPathBindings, market) -> LgmCCSPathMarks:
    """Full CPU Torch primal, materialized once at the native report boundary."""
    import torch

    if market.path_count != len(bindings.market.paths.path_ids):
        raise ValueError("CCS primal report requires the complete bound path axes")
    with torch.no_grad():
        values = evaluate_torch_ccs_lgm_marks(bindings, market)
    paths = bindings.market.paths
    return LgmCCSPathMarks(paths.grid.calendar_dates, paths.identity,
        bindings.market.measure_currency,
        {trade: value.cpu().numpy() for trade, value in values.items()},
        paths.model_spec_fingerprint, _source_hashes(bindings))
