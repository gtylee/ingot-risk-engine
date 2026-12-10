"""Shared local payment ledger and exact-event indexed coupon amounts.

No FX conversion, deflation, exposure or legal netting is performed here.
The underlying security's fixed payment rows and the financing coupons may
be priced on independently selected yield roles using the one common state.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import NamedTuple, Iterable

import numpy as np

from ingot.domain.cashflows import CashflowSpec
from ingot.domain.validation import _currency, _date, _finite, _text
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmCouponPathBindings, ResolvedForwardSource, iter_resolved_swap_terms,
    local_swap_coupon_amount,
)


@dataclass(frozen=True, slots=True)
class LocalPayment:
    """One already-resolved local monetary payment with explicit curve role."""

    payment_date: date
    currency: str
    signed_amount: float
    curve_id: str
    kind: str

    def __post_init__(self):
        _date(self.payment_date, "local payment date")
        object.__setattr__(self, "currency", _currency(self.currency, "local payment currency"))
        _finite(self.signed_amount, "signed local payment amount")
        object.__setattr__(self, "curve_id", _text(self.curve_id, "local payment curve ID"))
        object.__setattr__(self, "kind", _text(self.kind, "local payment kind"))


def price_local_payment_ledger(payments: Iterable[LocalPayment], market: LgmScenarioMarket, *,
                               currency: str, valuation_date: date) -> np.ndarray:
    """Sum strictly live local discounted payments, including off-grid queries.

    Only the valuation row must exist on the exact path grid. The caller
    decides which contract payments are real events and which underlying
    cashflows are merely queried as part of a contingent security value.
    """
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("typed shared LGM market required")
    code = _currency(currency, "local ledger currency")
    _date(valuation_date, "local ledger valuation date")
    if code not in market.spec.currencies:
        raise ValueError("local ledger currency is not an ordered model factor")
    market.process_time(valuation_date)
    rows = tuple(payments)
    if any(type(row) is not LocalPayment or row.currency != code for row in rows):
        raise ValueError("local ledger requires typed payments in one currency")
    result = np.zeros(len(market.paths.path_ids), dtype=float)
    for row in rows:
        result += market.local_cashflow_mark(
            code, row.signed_amount, valuation_date, row.payment_date, curve_id=row.curve_id)
    if not np.isfinite(result).all():
        raise ValueError("local payment ledger PV must be finite")
    result.setflags(write=False)
    return result


class NativeLocalCouponAmount(NamedTuple):
    flow: CashflowSpec
    row: int
    signed_local_amount: np.ndarray | float


def iter_native_coupon_local_amounts(bindings: LgmCouponPathBindings):
    """Yield local signed coupon amounts from the shared exact fixing ledger.

    Same index/date/period backfill events share one pathwise fixing vector;
    known historical and projected-today values use the pre-bound observation.
    The product decides how each amount is discounted (e.g. repo income
    instead of model discount), and applies its own final payment/principal.
    """
    if not isinstance(bindings, LgmCouponPathBindings):
        raise TypeError("resolved generic LGM coupon bindings required")
    bindings.require_term_only()
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    resolved_fixings = {}
    for term in iter_resolved_swap_terms(
            bindings.cashflows, dates, bindings.observed_fixings,
            bindings.index_periods, bindings.index_backfills, bindings.asof_fixing_treatment):
        flow, rate = term.flow, term.rate
        if isinstance(rate, ResolvedForwardSource):
            source = rate
            if term.backfill_key is not None and source in resolved_fixings:
                rate = resolved_fixings[source]
            else:
                rate = market.forward_rate(
                    source.index, source.valuation_date, source.period.value_date,
                    source.period.maturity_date, source.period.accrual)
                if term.backfill_key is not None:
                    resolved_fixings[source] = rate
        scale = flow.notional * flow.accrual
        amount = local_swap_coupon_amount(-scale if flow.payer else scale, rate, flow.spread,
                                          flow.gearing)
        if isinstance(amount, np.ndarray):
            amount.setflags(write=False)
        yield NativeLocalCouponAmount(flow, term.row, amount)


__all__ = ["LocalPayment", "NativeLocalCouponAmount", "price_local_payment_ledger",
           "iter_native_coupon_local_amounts"]
