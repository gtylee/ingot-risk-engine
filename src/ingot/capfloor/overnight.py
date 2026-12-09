"""Bounded forward-start compounded overnight optionlet geometry and QL pricer.

ORE's direct optionlet surface uses the first fixing of the last coupon of
MakeOISCapFloor, whose start is advanced by its configured SettlementDays;
ONCapSettlementDays is used in the term-strip helper instead. QuantLib 1.44
exposes a matching BlackCompoundingOvernightIndexedCouponPricer. We do not
approximate started coupons or alternate observation policies.
"""
from __future__ import annotations

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from .conventions import _day_counter, _period, _qldate


def require_overnight_optionlet_bindings():
    required = ("OvernightLeg", "OvernightIndexedCoupon", "CappedFlooredOvernightIndexedCoupon",
                "BlackCompoundingOvernightIndexedCouponPricer", "as_overnight_indexed_coupon")
    if any(not hasattr(ql, name) for name in required):
        raise UnsupportedInputError("overnight cap/floor requires native QuantLib compounded optionlet bindings")


def direct_overnight_fixing_dates(asof, index, expiries, rate_period, settlement_days, *,
                                  require_future: bool = False):
    """Resolve ORE MakeOISCapFloor backward schedule and last coupon's first fixing."""
    require_overnight_optionlet_bindings()
    calendar = index.fixingCalendar()
    start = calendar.advance(calendar.adjust(asof), settlement_days, ql.Days)
    dates = []
    for expiry in expiries:
        end = calendar.adjust(start + _period(expiry), ql.ModifiedFollowing)
        schedule = ql.Schedule(start, end, _period(rate_period), calendar,
            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        leg = ql.OvernightLeg([1.], schedule, index, index.dayCounter(), ql.ModifiedFollowing,
                              telescopicValueDates=True)
        if not leg:
            raise UnsupportedInputError("overnight direct optionlet tenor has no coupon")
        last = ql.as_overnight_indexed_coupon(leg[-1])
        fixing=last.fixingDates()[0]
        if require_future and fixing<=asof:
            raise UnsupportedInputError("native direct overnight optionlet fixing must be wholly future")
        dates.append(max(asof+1,fixing))
    return tuple(dates)


def overnight_coupon(index, start, end, pay, nominal, day_counter):
    """Full fixing dates; no inferred fixing lag, lookback or lockout."""
    require_overnight_optionlet_bindings()
    return ql.OvernightIndexedCoupon(_qldate(pay), nominal, _qldate(start), _qldate(end),
                                    index, 1., 0., dayCounter=day_counter)


def forward_overnight_optionlet(context, contract, row, index, surface):
    """Price the native QL backward-looking option, using the source first-fixing vol.

    A constant one-coupon vol handle retains the smile's interpolated value
    at that first fixing. QuantLib applies the start/end fixing-time damping
    (rather than ordinary term Black/Bachelier time to last fixing) internally.
    """
    if (row.first_fixing_date <= context.asof or row.fixing_value is not None
            or row.gearing != 1. or row.spread != 0.):
        raise UnsupportedInputError("overnight cap/floor requires wholly future unit-geared zero-spread coupons")
    coupon = overnight_coupon(index,row.coupon_start,row.coupon_end,row.pay_date,row.notional,
                             _day_counter(contract.coupon_day_count))
    fixes = coupon.fixingDates()
    if (fixes[0] != _qldate(row.first_fixing_date) or fixes[-1] != _qldate(row.fixing_date)):
        raise ValueError("overnight optionlet fixing geometry differs from resolved coupon")
    vol = surface.volatility(row.first_fixing_date,row.strike)
    volatility_type = ql.Normal if surface.volatility_type == "Normal" else ql.ShiftedLognormal
    handle = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        _qldate(context.asof),index.fixingCalendar(),ql.Following,vol,
        _day_counter(surface.day_counter),volatility_type,surface.displacement))
    call = contract.option_type == "cap"
    capped = ql.CappedFlooredOvernightIndexedCoupon(coupon,row.strike if call else ql.nullDouble(),
                                                    ql.nullDouble() if call else row.strike,True,False)
    pricer = ql.BlackCompoundingOvernightIndexedCouponPricer(handle,False)
    capped.setPricer(pricer)
    option_rate=float(capped.rate())
    effective=float(capped.effectiveCapletVolatility() if call else capped.effectiveFloorletVolatility())
    return float(coupon.rate()), vol, effective, option_rate
