"""Report already priced coupon helper legs in source-native order and scale."""
from __future__ import annotations

from datetime import date
from typing import Sequence

import QuantLib as ql

from ingot.market_builders.rate_helper_cashflows import RateHelperCashflow, RateHelperCashflowGroup


def coupon_helper_legs_cashflows(
    curve_id: str, kind: str, quote_key: str, pillar: date, *, asof: ql.Date,
    currency: str, discount: ql.YieldTermStructure,
    signed_legs: Sequence[tuple[float, Sequence[ql.CashFlow]]],
    bma_leg: tuple[int, ql.BMAIndex] | None = None,
    gearing_override: tuple[int, float] | None = None,
) -> RateHelperCashflowGroup:
    """Snapshot actual coupon nominal, rate, fixing and amount, without repricing."""
    rows = []
    for leg_no, (sign, leg) in enumerate(signed_legs):
        if sign not in {-1., 1.}:
            raise ValueError("helper report leg sign must be +/-1")
        for number, flow in enumerate(leg, 1):
            coupon = ql.as_coupon(flow)
            if coupon is None:
                raise ValueError("expected an already priced helper coupon")
            rate = float(coupon.rate())
            fix_date, fix_value = None, None
            floating = ql.as_floating_rate_coupon(flow)
            if floating is not None:
                if bma_leg is not None and leg_no == bma_leg[0]:
                    # QuantExt reports the last used BMA fixing (penultimate
                    # observation schedule date), not the terminal boundary;
                    # installed Python QL has no single-fixing accessor.
                    bma = bma_leg[1]
                    start = coupon.accrualStartDate()
                    fixing = bma.fixingCalendar().advance(
                        start, -bma.fixingDays(), ql.Days, ql.Preceding)
                    while not bma.isValidFixingDate(fixing) or bma.valueDate(fixing) > start:
                        fixing -= 1
                    schedule = tuple(bma.fixingSchedule(fixing, coupon.accrualEndDate()))
                    if len(schedule) < 2:
                        raise ValueError("BMA coupon has no source fixing schedule")
                    fix_date = schedule[-2].to_date()
                    fix_value = (rate - float(floating.spread())) / float(floating.gearing())
                else:
                    fix_date = floating.fixingDate().to_date()
                    fix_value = (rate - float(floating.spread())) / float(floating.gearing())
            amount = float(coupon.amount())
            if gearing_override is not None and leg_no == gearing_override[0]:
                # QL BMASwapRateHelper constructs a dummy LIBOR fraction
                # to derive fairLiborFraction(). ORE reports the actual raw
                # ratio quote instead of that dummy instrument fraction.
                if floating is None or fix_value is None or coupon.accrualStartDate() < asof:
                    raise ValueError("helper gearing override needs an unaccrued floating coupon")
                rate = fix_value * gearing_override[1] + float(floating.spread())
                amount = float(coupon.nominal()) * float(coupon.accrualPeriod()) * rate
            rows.append(RateHelperCashflow(
                leg_no, number, coupon.date().to_date(), currency,
                sign * amount * 1e6,
                float(discount.discount(coupon.date())),
                "InterestProjected" if fix_date is not None and fix_date > asof.to_date() else "Interest",
                rate, float(coupon.accrualPeriod()), coupon.accrualStartDate().to_date(),
                coupon.accrualEndDate().to_date(), sign * float(coupon.accruedAmount(asof)) * 1e6,
                fix_date, fix_value, float(coupon.nominal()) * 1e6,
            ))
    return RateHelperCashflowGroup(curve_id, kind, currency, ((currency, 1.),),
                                   quote_key, pillar, tuple(rows))
