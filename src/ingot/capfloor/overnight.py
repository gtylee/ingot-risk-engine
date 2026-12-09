"""Bounded forward-start compounded overnight optionlet geometry and QL pricer.

ORE's direct optionlet surface uses the first fixing of the last coupon of
MakeOISCapFloor, whose start is advanced by its configured SettlementDays;
ONCapSettlementDays is used in the term-strip helper instead. QuantLib 1.44
exposes a matching BlackCompoundingOvernightIndexedCouponPricer. We do not
approximate alternate observation policies; historical fixings are supplied explicitly.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
from math import isfinite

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


@contextmanager
def overnight_optionlet_history(index, historical_fixings):
    """Replace the selected index's global history for one valuation context."""
    original = index.timeSeries()
    previous = tuple(zip(original.dates(), original.values()))
    if any(not isfinite(float(value)) for value in historical_fixings.values()):
        raise ValueError("overnight optionlet historical fixings must be finite")
    settings = ql.Settings.instance()
    old_today = settings.enforcesTodaysHistoricFixings
    try:
        settings.enforcesTodaysHistoricFixings = False
        index.clearFixings()
        if historical_fixings:
            index.addFixings([_qldate(d) for d in historical_fixings],
                             list(historical_fixings.values()))
        yield
    finally:
        try:
            index.clearFixings()
            if previous:
                index.addFixings([d for d, _ in previous], [v for _, v in previous])
        finally:
            settings.enforcesTodaysHistoricFixings = old_today


def forward_overnight_optionlet(context, contract, row, index, surface):
    """Value an ordinary compounded overnight option with exact known fixings.

    QuantExt's global pricer queries the smile at max(first fixing, asof+1)
    and damps the volatility over the original fixing interval. The same
    QuantLib backward-looking coupon pricer consumes that constant vol on
    the resolved fixing geometry. Fully fixed coupons have no time value.
    """
    if row.fixing_value is not None or row.gearing != 1. or row.spread != 0.:
        raise UnsupportedInputError("overnight cap/floor requires unit-geared zero-spread coupons with daily fixings")
    coupon = overnight_coupon(index,row.coupon_start,row.coupon_end,row.pay_date,row.notional,
                             _day_counter(contract.coupon_day_count))
    fixes = coupon.fixingDates()
    if (fixes[0] != _qldate(row.first_fixing_date) or fixes[-1] != _qldate(row.fixing_date)):
        raise ValueError("overnight optionlet fixing geometry differs from resolved coupon")
    missing = [d for d in fixes if d < _qldate(context.asof) and not index.hasHistoricalFixing(d)]
    if missing:
        raise UnsupportedInputError(f"missing historical fixing for {contract.index} on {missing[0].to_date()}")
    fwd = float(coupon.rate())
    call = contract.option_type == "cap"
    if row.fixing_date <= context.asof:
        intrinsic = fwd - row.strike if call else row.strike - fwd
        return fwd, 0., 0., max(intrinsic, 0.)
    quote_date = max(row.first_fixing_date, context.asof + timedelta(days=1))
    vol = surface.volatility(quote_date,row.strike)
    volatility_type = ql.Normal if surface.volatility_type == "Normal" else ql.ShiftedLognormal
    handle = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        _qldate(context.asof),index.fixingCalendar(),ql.Following,vol,
        _day_counter(surface.day_counter),volatility_type,surface.displacement))
    capped = ql.CappedFlooredOvernightIndexedCoupon(coupon,row.strike if call else ql.nullDouble(),
                                                    ql.nullDouble() if call else row.strike,True,False)
    pricer = ql.BlackCompoundingOvernightIndexedCouponPricer(handle,False)
    capped.setPricer(pricer)
    option_rate=float(capped.rate())
    effective=float(capped.effectiveCapletVolatility() if call else capped.effectiveFloorletVolatility())
    return fwd, vol, effective, option_rate
