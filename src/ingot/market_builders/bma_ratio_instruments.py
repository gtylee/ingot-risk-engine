"""Resolve BMA helper legs using existing QuantLib coupon kernels."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period


@dataclass(frozen=True, slots=True)
class BmaLegTerms:
    bma_payment_calendar: ql.Calendar
    bma_payment_convention: int
    bma_payment_lag: int
    index_payment_calendar: ql.Calendar
    index_payment_convention: int
    index_payment_lag: int
    overnight_lockout_days: int = 0

    def __post_init__(self):
        conventions = {ql.Following, ql.ModifiedFollowing, ql.Preceding,
                       ql.ModifiedPreceding, ql.Unadjusted}
        if (not all(type(i) is int and i >= 0 for i in (
                self.bma_payment_lag, self.index_payment_lag, self.overnight_lockout_days))
                or self.bma_payment_convention not in conventions
                or self.index_payment_convention not in conventions
                or any(not isinstance(c, ql.Calendar) or c.empty() for c in (
                    self.bma_payment_calendar, self.index_payment_calendar))):
            raise ValueError("invalid BMA helper payment terms")


@dataclass(slots=True)
class BmaRatioInstrument:
    """Hold native BMA coupon objects with explicitly resolved payment dates.

    QuantLib-Python's BMASwap exposes only its older constructor; its BMA
    leg still owns the exact weekly average coupon kernel. Reuse those
    amounts and native cashflow NPV, with the separate modern term/overnight
    reference leg and native-source payment schedule.
    """

    holder: ql.BMASwap
    bma_payments: tuple[ql.Date, ...]
    index_leg: tuple
    discount_curve: ql.YieldTermStructure
    asof: ql.Date
    index: ql.IborIndex
    bma_index: ql.BMAIndex

    def deepUpdate(self):
        self.holder.deepUpdate()

    def fairLiborFraction(self) -> float:
        bma_leg = [
            ql.SimpleCashFlow(float(coupon.amount()), payment)
            for coupon, payment in zip(self.holder.bmaLeg(), self.bma_payments)
        ]
        numerator = ql.CashFlows.npv(
            bma_leg, self.discount_curve, False, self.asof, self.asof)
        denominator = ql.CashFlows.npv(
            self.index_leg, self.discount_curve, False, self.asof, self.asof)
        if not isfinite(numerator) or not isfinite(denominator) or denominator == 0.:
            raise ValueError("BMA ratio requires finite nonzero reference-leg PV")
        return numerator / denominator


def build_extended_bma_instrument(
    *, asof: ql.Date,
    index_schedule: ql.Schedule, bma_schedule: ql.Schedule,
    index: ql.IborIndex, bma_index: ql.BMAIndex,
    discount_curve: ql.YieldTermStructure, terms: BmaLegTerms,
) -> BmaRatioInstrument:
    overnight = isinstance(index, ql.OvernightIndex)
    if terms.overnight_lockout_days and not overnight:
        raise ValueError("BMA overnight lockout requires an overnight reference index")
    # The existing binding constructs the BMA leg without exposing its
    # AverageBMALeg constructor. Only that leg is retained; the index leg is
    # built below with the actual schedule, payment lag and gearing of one.
    holder = ql.BMASwap(
        ql.Swap.Payer, 1., index_schedule, 1., 0., index, index.dayCounter(),
        bma_schedule, bma_index, bma_index.dayCounter())
    # The pinned extended BMASwapRateHelper constructor accepts BMA payment
    # terms but initializes bmaPaymentConvention_=Following and bmaPaymentLag_=0,
    # irrespective of the arguments. Its AverageBMALeg also advances the
    # schedule calendar, not the alternate payment calendar. Use the legacy
    # BMA coupon payment dates, which match this *helper* contract. This is
    # not a claim that a separate traded BMA swap ignores its payment terms.
    payment_dates = tuple(coupon.date() for coupon in holder.bmaLeg())
    common = dict(
        paymentDayCounter=index.dayCounter(),
        paymentConvention=terms.index_payment_convention,
        paymentCalendar=terms.index_payment_calendar,
        paymentLag=terms.index_payment_lag,
        gearings=[1.], spreads=[0.])
    if overnight:
        leg = ql.OvernightLeg(
            [1.], index_schedule, index,
            lockoutDays=terms.overnight_lockout_days,
            telescopicValueDates=True,
            **common)
    else:
        leg = ql.IborLeg(
            [1.], index_schedule, index,
            fixingDays=[index.fixingDays()],
            **common)
    if any(d <= asof for d in payment_dates) or any(c.date() <= asof for c in leg):
        raise ValueError("BMA helper requires future settlement cashflows")
    return BmaRatioInstrument(holder, payment_dates, tuple(leg), discount_curve,
                              asof, index, bma_index)


def last_relevant_bma_date(
    *, bma_end: ql.Date, bma_index: ql.BMAIndex,
    index_leg: tuple, index: ql.IborIndex,
) -> ql.Date:
    """Pinned helper uses BMA accrual maturity (not the delayed payment)."""
    calendar = bma_index.fixingCalendar()
    d = calendar.adjust(bma_end, ql.Following)
    w = d.weekday()
    wednesday = d + (11 - w if w >= ql.Wednesday else ql.Wednesday - w)
    relevant = bma_index.valueDate(calendar.adjust(wednesday))
    if not isinstance(index, ql.OvernightIndex):
        last = ql.as_floating_rate_coupon(index_leg[-1])
        _, fixing_end, _ = ql_ibor_coupon_projection_period(
            index, last.fixingDate(), last.accrualEndDate(),
            fixing_days=last.fixingDays(), at_par=ql.IborCoupon.usingAtParCoupons())
        relevant = max(relevant, fixing_end)
    return relevant
