"""Source term-swap marks and signed paid coupons for CSA closeout."""
from __future__ import annotations

from bisect import bisect_right
import json

import numpy as np

from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    ExposureProductCloseoutInputs, _mark_cube, _path_output_digest, _source_digest,
)
from ingot.collateral import PaidCashflowLedger
from ingot.exposure import NettingAssignments
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, LgmSwapPathMarks, ResolvedForwardSource,
    iter_resolved_swap_terms,
)


def term_swap_paid_cashflow_ledger(
    book: OreTermSwapPortfolio,
    bindings: LgmSwapPathBindings,
    *, netting_set: str,
) -> PaidCashflowLedger:
    """Build source-bound signed coupon paths for one term-swap netting set.

    Fixed coupons and scenario fixings use the same compiled coupon terms and
    fixing/backfill rules as the source swap mark adapter. For foreign-currency
    coupons, conversion uses the last scenario update on or before payment.
    StickyDate callers retain this ledger for provenance; the closeout kernel
    records ``NonePay`` but leaves the already-flow-inclusive mark untouched.
    """
    if not isinstance(book, OreTermSwapPortfolio) or not isinstance(bindings, LgmSwapPathBindings):
        raise TypeError("typed source term-swap book and LGM coupon bindings are required")
    bindings.require_term_only()
    market = bindings.market
    dates, identity = market.paths.grid.calendar_dates, market.paths.identity
    if (tuple(bindings.cashflows) != tuple(book.cashflows)
            or not dates or dates[0] != identity.clock_reference_date):
        raise ValueError("source IRS coupon bindings differ from the selected contract book")
    selected = {trade.trade_id for trade in book.trades if trade.netting_set == netting_set}
    if not selected:
        raise ValueError(f"source IRS book has no trades in netting set {netting_set!r}")
    cashflows = tuple(flow for flow in book.cashflows if flow.trade_id in selected
                      and identity.clock_reference_date < flow.pay_date <= dates[-1])
    by_key = {(flow.trade_id, flow.leg_no, flow.cashflow_no): flow for flow in cashflows}
    if len(by_key) != len(cashflows):
        raise ValueError("source IRS cashflow identities must be unique")
    terms = {
        (term.flow.trade_id, term.flow.leg_no, term.flow.cashflow_no, term.row): term.rate
        for term in iter_resolved_swap_terms(
            bindings.cashflows, dates, bindings.observed_fixings, bindings.index_periods,
            bindings.index_backfills, bindings.asof_fixing_treatment,
        )
    }
    rows, digest_arrays = [], {}
    for key, flow in sorted(by_key.items(), key=lambda item: (item[1].pay_date, item[0])):
        fixing = flow.fixing_date
        row = 0 if fixing is None or fixing <= dates[0] else min(bisect_right(dates, fixing), len(dates) - 1)
        rate = terms.get((*key, row))
        if rate is None:
            raise ValueError(f"source IRS coupon has no resolved paid rate: {key}")
        if isinstance(rate, ResolvedForwardSource):
            rate = market.forward_rate(rate.index, rate.valuation_date,
                                      rate.period.value_date, rate.period.maturity_date,
                                      rate.period.accrual)
        amount = flow.notional * flow.accrual * (np.asarray(rate, dtype=float) + flow.spread)
        if flow.payer:
            amount = -amount
        if amount.ndim == 0:
            amount = np.full(len(identity.path_ids), float(amount))
        fx_row = min(max(bisect_right(dates, flow.pay_date) - 1, 0), len(dates) - 1)
        if flow.currency != identity.measure_currency:
            amount = amount * market.fx_spot(flow.currency, identity.measure_currency, dates[fx_row])
        if amount.shape != (len(identity.path_ids),) or not np.isfinite(amount).all():
            raise ValueError(f"source IRS paid coupon is not a finite path vector: {key}")
        payment_id = json.dumps(key, separators=(",", ":"))
        rows.append((flow.pay_date, payment_id, amount))
        digest_arrays[payment_id] = amount
    digest = _source_digest(
        book.source_sha256, book.conventions_sha256, netting_set,
        market.paths.model_spec_fingerprint, identity,
        _path_output_digest(dates, identity, digest_arrays),
    )
    ordered = tuple(sorted(rows, key=lambda item: (item[0], item[1])))
    return PaidCashflowLedger(
        ledger_id=f"{netting_set}/{digest[:20]}", netting_set=netting_set,
        payment_ids=tuple(item[1] for item in ordered),
        payment_dates=tuple(item[0] for item in ordered),
        amounts=tuple(tuple(float(value) for value in item[2]) for item in ordered),
        currency=identity.measure_currency, path_ids=identity.path_ids, identity=identity,
    )


def term_swap_closeout_inputs(
    book: OreTermSwapPortfolio,
    bindings: LgmSwapPathBindings,
    marks: LgmSwapPathMarks,
    *,
    netting_set: str,
    mark_mpor_mode: str | None = None,
) -> ExposureProductCloseoutInputs:
    """Bind source IRS marks and paid coupons to the generic closeout contract.

    ``marks`` must come from the same ``bindings`` used for the paid ledger. A
    classic StickyDate valuation passes its source StickyDate marks here and
    consumes the resulting inputs with ``NonePay``; the closeout kernel records
    the ledger but does not add it a second time.
    """
    if not isinstance(marks, LgmSwapPathMarks):
        raise TypeError("typed source LGM swap marks are required")
    if marks.identity != bindings.market.paths.identity or marks.dates != bindings.market.paths.grid.calendar_dates:
        raise ValueError("source IRS marks and coupon bindings must share dates and scenario identity")
    if marks.model_spec_fingerprint != bindings.market.paths.model_spec_fingerprint:
        raise ValueError("source IRS marks and coupon bindings must share the model fingerprint")
    resolved_mode = getattr(marks, "mpor_mode", "ActualDate")
    provenance = getattr(marks, "valuation_to_close_out", ())
    if mark_mpor_mode is not None and mark_mpor_mode != resolved_mode:
        raise ValueError("requested closeout mode differs from the source-priced mark provenance")
    trade_ids = tuple(trade.trade_id for trade in book.trades)
    if tuple(marks.marks) != trade_ids:
        raise ValueError("source IRS marks must cover the selected contract book in trade order")
    assignments = NettingAssignments(
        trade_ids, tuple(trade.netting_set for trade in book.trades))
    cube = _mark_cube(trade_ids, marks.dates, marks.marks, marks.identity)
    payments = term_swap_paid_cashflow_ledger(book, bindings, netting_set=netting_set)
    digest = _source_digest(
        book.source_sha256, book.conventions_sha256, marks.model_spec_fingerprint,
        netting_set, resolved_mode, provenance, _path_output_digest(
            marks.dates, marks.identity, marks.marks), payments.ledger_id)
    return ExposureProductCloseoutInputs(
        netting_set, cube, assignments, payments, digest, resolved_mode)


