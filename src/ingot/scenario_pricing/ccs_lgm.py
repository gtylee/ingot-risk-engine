"""CCS conditional marks using ORE's LGM market and fixing schedule."""
from __future__ import annotations

import numpy as np

from ingot.products.ccs import CCSContract
from .ccs_lgm_cashflows import CcsPathCashflows
from .fixing_treatment import AsOfFixingTreatment
from .ccs_lgm_types import (
    CouponKey, FixingKey, LgmCCSCashflowPathLedger, LgmCCSPathBindings,
    LgmCCSPathMarks, LgmCCSPathValues,
)
from .lgm_sticky_swap_paths import LgmStickyDateScenarioView


def _flows(contract: CCSContract):
    return tuple((coupon.payment_date, "coupon", coupon) for coupon in contract.coupons) + tuple(
        (event.payment_date, "principal", event) for event in contract.principal_events)


def _price_marks(bindings: LgmCCSPathBindings, *, include_payment_date: bool = False) -> tuple[dict[str, np.ndarray],
        dict[CouponKey, np.ndarray], dict[FixingKey, np.ndarray]]:
    with bindings.market.reuse_bonds_by_row():
        return _price_marks_by_row(bindings, include_payment_date=include_payment_date)


def _price_marks_by_row(bindings: LgmCCSPathBindings, *, include_payment_date: bool = False) -> tuple[dict[str, np.ndarray],
        dict[CouponKey, np.ndarray], dict[FixingKey, np.ndarray]]:
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    count = len(market.paths.path_ids)
    marks = {contract.trade_id: np.zeros((len(dates), count), dtype=float)
             for contract in bindings.book.contracts}
    evaluator = CcsPathCashflows(bindings)
    pseudo_rates = evaluator.backfilled_rates()
    pseudo_fx = evaluator.backfilled_fx()
    # Keep coupon/principal order within each trade, but price the whole
    # portfolio's live flows on one scenario date before moving the market.
    flows = tuple((contract.trade_id, payment_date, kind, flow)
                  for contract in bindings.book.contracts
                  for payment_date, kind, flow in _flows(contract))
    for row, valuation_date in enumerate(dates):
        for trade_id, payment_date, kind, flow in flows:
            if payment_date < valuation_date or (payment_date == valuation_date and not include_payment_date):
                continue
            amount = evaluator.flow_amount(flow, kind, valuation_date, pseudo_rates, pseudo_fx)
            mark = (market.local_to_reporting(flow.currency, amount, valuation_date)
                    if payment_date == valuation_date else market.cashflow_mark(
                        flow.currency, amount, valuation_date, payment_date))
            marks[trade_id][row] += mark
    return marks, pseudo_rates, pseudo_fx


def _source_hashes(bindings: LgmCCSPathBindings) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((
        ("contract_book", bindings.book.source_sha256),
        ("fx_conventions", bindings.book.fx_convention_sha256),
        *((f"source:{name}", digest) for name, digest in bindings.source_sha256),
    )))


def price_ccs_lgm_marks(bindings: LgmCCSPathBindings, *, include_payment_date: bool = False) -> LgmCCSPathMarks:
    """Revalue all live CCS flows on the configured LGM observation dates.

    Coupon fixings in a grid interval use ORE FixingManager's current-date
    backfill. Payment dates and contractual fixing dates do not add Sobol
    dimensions; the exact source term structures price off-grid cashflow dates.
    The result intentionally contains no payment ledger or XVA claim.
    """
    marks, _pseudo_rates, _pseudo_fx = _price_marks(bindings, include_payment_date=include_payment_date)
    return LgmCCSPathMarks(
        bindings.market.paths.grid.calendar_dates, bindings.market.paths.identity,
        bindings.market.measure_currency, marks,
        bindings.market.paths.model_spec_fingerprint, _source_hashes(bindings),
        scope=("native_ccs_exact_event_marks" if bindings.asof_fixing_treatment is AsOfFixingTreatment.NATIVE_EXACT_EVENT
               else "source_ccs_lgm_monthly_marks_no_settlement_ledger_no_xva"))


def price_ccs_lgm_paths(bindings: LgmCCSPathBindings) -> LgmCCSPathValues:
    """Revalue marks and a paid ledger when every payment date has a path row."""
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    date_index = {day: row for row, day in enumerate(dates)}
    marks, pseudo_rates, pseudo_fx = _price_marks(bindings)
    count = len(market.paths.path_ids)
    paid = {trade: np.zeros((len(dates), count), dtype=float) for trade in marks}
    ledger = []
    evaluator = CcsPathCashflows(bindings)
    for contract in bindings.book.contracts:
        for payment_date, kind, flow in _flows(contract):
            if payment_date <= dates[0]:
                continue
            if payment_date not in date_index:
                raise ValueError("paid CCS ledger requires an exact scenario payment date")
            local_amount = evaluator.flow_amount(flow, kind, payment_date, pseudo_rates, pseudo_fx)
            if flow.currency == market.measure_currency:
                measure_amount = local_amount
            else:
                measure_amount = local_amount * market.fx_spot(
                    flow.currency, market.measure_currency, payment_date)
            paid[contract.trade_id][date_index[payment_date]] += measure_amount
            flow_id = (f"{flow.trade_id}:{flow.leg_no}:{flow.number}:coupon"
                       if kind == "coupon" else flow.event_id)
            ledger.append(LgmCCSCashflowPathLedger(
                flow.trade_id, flow_id, kind, payment_date, flow.currency,
                local_amount, measure_amount))
    return LgmCCSPathValues(
        tuple(dates), market.paths.identity, market.measure_currency,
        marks, paid, tuple(ledger), market.paths.model_spec_fingerprint,
        _source_hashes(bindings),
        scope=("native_ccs_exact_event_marks_and_paid_flows" if bindings.asof_fixing_treatment is AsOfFixingTreatment.NATIVE_EXACT_EVENT
               else "source_ccs_lgm_raw_revaluation_not_domestic_bank_account_xva"))


def price_ccs_lgm_sticky_date_closeout_marks(bindings: LgmCCSPathBindings,
                                               closeout_grid) -> LgmCCSPathMarks:
    """Price CCS on paired closeout states with default fixings frozen."""
    if (not isinstance(bindings,LgmCCSPathBindings)
            or getattr(closeout_grid,"mode",None)!="StickyDate"):
        raise ValueError("StickyDate closeout marks require source CCS bindings and grid")
    market=bindings.market
    dates=market.paths.grid.calendar_dates
    date_index={day:row for row,day in enumerate(dates)}
    pairs=tuple(getattr(closeout_grid,"valuation_to_close_out",()))
    if not pairs or any(default not in date_index or closeout not in date_index
                        for default,closeout in pairs):
        raise ValueError("CCS closeout pairs must lie on the exact generated scenario grid")
    marks={contract.trade_id:np.zeros((len(dates),len(market.paths.path_ids)),dtype=float)
           for contract in bindings.book.contracts}
    evaluator=CcsPathCashflows(bindings)
    # Pseudo fixings are evaluated on ordered default updates, then reused at
    # every closeout date. Closeout dates never enter the fixing history.
    pseudo_rates=evaluator.backfilled_rates()
    pseudo_fx=evaluator.backfilled_fx()
    flows=tuple((contract.trade_id,payment_date,kind,flow)
        for contract in bindings.book.contracts
        for payment_date,kind,flow in _flows(contract))
    with market.reuse_bonds_by_row():
        for default_date,closeout_date in pairs:
            closeout_row=date_index[closeout_date]
            view=LgmStickyDateScenarioView(market,closeout_date)
            evaluator.market=view
            for trade_id,payment_date,kind,flow in flows:
                if payment_date<=default_date:
                    continue
                amount=evaluator.flow_amount(flow,kind,default_date,pseudo_rates,pseudo_fx)
                marks[trade_id][closeout_row]+=view.cashflow_mark(
                    flow.currency,amount,default_date,payment_date)
            evaluator.market=market
    return LgmCCSPathMarks(dates,market.paths.identity,market.measure_currency,marks,
        market.paths.model_spec_fingerprint,_source_hashes(bindings),
        scope="source_ccs_sticky_date_closeout_marks_frozen_default_fixings")


__all__ = ["price_ccs_lgm_marks", "price_ccs_lgm_paths",
           "price_ccs_lgm_sticky_date_closeout_marks"]
