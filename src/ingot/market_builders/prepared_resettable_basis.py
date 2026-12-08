"""Solver-local resettable basis inputs with a fixed reference discount role."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import QuantLib as ql

from ingot.market_builders.basis_cashflows import ResettableBasisCoupon, fair_resettable_basis_spread


@dataclass(frozen=True, slots=True)
class _PreparedCoupon:
    reference_amount: float
    reference_payment_discount: float
    reference_accrual: float
    reset_amount: float
    reset_payment: ql.Date
    start: ql.Date
    end: ql.Date
    reference_start_discount: float
    reference_reset_discount: float


@dataclass(frozen=True, slots=True)
class PreparedResettableBasisQuote:
    """Reference-side discounts and both projected coupon amounts are fixed.

    Only the reset-leg discount curve varies during this root solve. Retain
    the exact per-coupon arithmetic of the shared fair-spread kernel.
    """
    asof: ql.Date
    _at_par_coupons: bool
    reset_reference: ql.Date
    reference_start_discount: float
    reference_end_discount: float
    coupons: tuple[_PreparedCoupon, ...]

    def implied_quote(self, trial_discount: ql.YieldTermStructure, spot_conversion: float) -> float:
        if (ql.Settings.instance().evaluationDate != self.asof
                or ql.IborCoupon.usingAtParCoupons() != self._at_par_coupons):
            raise ValueError("prepared resettable-basis QuantLib valuation scope changed")
        if trial_discount.referenceDate() != self.asof:
            raise ValueError("resettable basis trial and prepared reference dates differ")
        D = trial_discount.discount
        reset_df = float(D(self.reset_reference))
        rows = tuple(ResettableBasisCoupon(
            row.reference_amount, row.reference_payment_discount, row.reference_accrual,
            row.reset_amount, float(D(row.reset_payment)), float(D(row.start)), float(D(row.end)),
            row.reference_start_discount, row.reference_reset_discount, reset_df,
        ) for row in self.coupons)
        return fair_resettable_basis_spread(
            spot_conversion, self.reference_start_discount, self.reference_end_discount, rows)


def prepare_resettable_basis_quote(
    reference_discount: ql.YieldTermStructure,
    reference_coupons: Sequence, reset_coupons: Sequence,
    reset_reference: ql.Date, calendar: ql.Calendar, settlement_days: int,
) -> PreparedResettableBasisQuote:
    """Resolve the fixed role, date checks and projected coupon amounts once.

    Call with the source fixing history and QuantLib coupon policy already set.
    The prepared values serve only the current instrument's discount root solve.
    """
    if (len(reference_coupons) != len(reset_coupons) or not reference_coupons
            or settlement_days < 0):
        raise ValueError("resettable basis legs require matching coupons and valid settlement")
    asof = reference_discount.referenceDate()
    if ql.Settings.instance().evaluationDate != asof:
        raise ValueError("prepared resettable-basis QuantLib valuation date differs from as-of")
    at_par = ql.IborCoupon.usingAtParCoupons()
    E = reference_discount.discount
    anchor = float(E(reset_reference))
    rows = []
    for reference, reset in zip(reference_coupons, reset_coupons):
        start, end = reference.accrualStartDate(), reference.accrualEndDate()
        if (start, end) != (reset.accrualStartDate(), reset.accrualEndDate()):
            raise ValueError("resettable basis coupon dates differ")
        fixing = calendar.advance(start, -settlement_days, ql.Days)
        if calendar.advance(fixing, settlement_days, ql.Days) != start:
            raise ValueError("FX reset value date differs from accrual start")
        row = _PreparedCoupon(
            float(reference.amount()), float(E(reference.date())), float(reference.accrualPeriod()),
            float(reset.amount()), reset.date(), start, end, float(E(start)), anchor)
        if not all(isfinite(value) for value in (row.reference_amount, row.reset_amount)):
            raise ValueError("resettable basis projected coupon amounts are invalid")
        rows.append(row)
    return PreparedResettableBasisQuote(asof, at_par, reset_reference,
        float(E(reference_coupons[0].accrualStartDate())),
        float(E(reference_coupons[-1].accrualEndDate())), tuple(rows))
