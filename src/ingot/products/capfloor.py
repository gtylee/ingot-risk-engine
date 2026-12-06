"""Resolved cap/floor contracts priced with explicit QuantLib market roles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.conventions.indices import IndexOverrideSpec, make_index


@dataclass(frozen=True, slots=True)
class CapFloorContract:
    """Single constant-notional cap, floor or collar with resolved terms."""

    trade_id: str
    option_type: str
    position: int
    start: date
    end: date
    notional: float
    cap_strike: float | None
    floor_strike: float | None
    currency: str
    index_name: str
    tenor: str
    calendar: ql.Calendar
    index_calendar: ql.Calendar
    schedule_convention: int
    term_convention: int
    payment_convention: int
    schedule_rule: int
    end_of_month: bool
    day_count: ql.DayCounter
    fixing_days: int
    gearing: float
    spread: float
    index_override: IndexOverrideSpec | None = None

    def __post_init__(self) -> None:
        if not self.trade_id or self.option_type not in {"cap", "floor", "collar"}:
            raise ValueError("trade ID and cap/floor/collar type are required")
        if isinstance(self.position, bool) or self.position not in {-1, 1}:
            raise ValueError("position must be long or short")
        if (self.option_type == "cap") != (self.cap_strike is not None) and self.option_type != "collar":
            raise ValueError("cap strike does not match option type")
        if (self.option_type == "floor") != (self.floor_strike is not None) and self.option_type != "collar":
            raise ValueError("floor strike does not match option type")
        if self.option_type == "collar" and (self.cap_strike is None or self.floor_strike is None):
            raise ValueError("collar requires cap and floor strikes")
        if (self.end <= self.start or isinstance(self.notional, bool)
                or not isfinite(self.notional) or self.notional <= 0):
            raise ValueError("cap/floor dates and notional are invalid")
        if any(not isfinite(value) for value in (self.cap_strike, self.floor_strike)
               if value is not None):
            raise ValueError("strikes must be finite")
        if not self.currency or not self.index_name or not self.tenor:
            raise ValueError("currency, index and coupon tenor must be explicit")
        if (not isinstance(self.calendar, ql.Calendar)
                or not isinstance(self.index_calendar, ql.Calendar)
                or not isinstance(self.day_count, ql.DayCounter)):
            raise ValueError("resolved schedule/index calendars and day count are required")
        if (not isinstance(self.fixing_days, int) or isinstance(self.fixing_days, bool)
                or self.fixing_days < 0 or not isinstance(self.end_of_month, bool)):
            raise ValueError("fixing lag and end-of-month convention are invalid")
        if (not all(isinstance(value, int) and not isinstance(value, bool) for value in (
                self.schedule_convention, self.term_convention, self.payment_convention,
                self.schedule_rule))
                or self.schedule_rule not in {ql.DateGeneration.Forward, ql.DateGeneration.Backward}):
            raise ValueError("schedule and payment conventions must be resolved QuantLib values")
        try:
            if ql.Period(self.tenor).length() <= 0:
                raise ValueError
        except Exception as exc:
            raise ValueError("coupon tenor must be a positive QuantLib period") from exc
        if not all(isfinite(value) for value in (self.gearing, self.spread)) or self.gearing == 0:
            raise ValueError("gearing must be finite and nonzero; spread must be finite")
        if self.index_override is not None and self.index_override.identifier != self.index_name.upper():
            raise ValueError("cap/floor index override differs from the resolved index name")


@dataclass(frozen=True, slots=True)
class SuppliedCapFloorMarketRoles:
    """Caller labels for actual handles; labels do not assert source calibration."""

    pricing_discount: str
    projection: str
    optionlet_surface: str
    stripping_discount: str
    origin: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
                self.pricing_discount, self.projection, self.optionlet_surface,
                self.stripping_discount, self.origin)):
            raise ValueError("all supplied market provenance roles are required")


@dataclass(frozen=True, slots=True)
class CapFloorPrice:
    trade_id: str
    currency: str
    signed_npv: float
    unsigned_ql_npv: float
    market_roles: SuppliedCapFloorMarketRoles
    source: str = "caller_supplied_ql_market"


def bachelier_optionlet_unit_value(forward, strike: float, stddev: float,
                                   call: bool):
    """Unit Bachelier payoff for scalar or vector forwards, in rate units."""
    import numpy as np

    forward = np.asarray(forward, dtype=float)
    if not isfinite(strike) or not isfinite(stddev) or stddev < 0:
        raise ValueError("strike and nonnegative standard deviation must be finite")
    if stddev == 0:
        return np.maximum(forward - strike, 0.0) if call else np.maximum(strike - forward, 0.0)
    from math import erf, sqrt
    z = (forward - strike) / stddev
    cdf = .5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    density = np.exp(-.5 * z * z) / sqrt(2.0 * 3.141592653589793)
    return ((forward - strike) * cdf + stddev * density if call else
            (strike - forward) * (1.0 - cdf) + stddev * density)


def capfloor_forward_from_bonds(projection_basis: float, value_bond,
                                end_bond, convexity_adjustment,
                                index_accrual: float):
    """Project an Ibor rate from explicit value/end bonds and convexity terms."""
    import numpy as np

    arrays = [np.asarray(value, dtype=float) for value in
              (value_bond, end_bond, convexity_adjustment)]
    if (not isfinite(projection_basis) or projection_basis <= 0
            or not isfinite(index_accrual) or index_accrual <= 0
            or any(not np.isfinite(value).all() for value in arrays)
            or np.any(arrays[1] <= 0)):
        raise ValueError("cap/floor projection inputs must be finite with positive basis and accrual")
    projected = (projection_basis * arrays[0] / arrays[1] * arrays[2] - 1.0) / index_accrual
    if not np.isfinite(projected).all():
        raise ValueError("projected cap/floor rate is nonfinite")
    return projected


def price_capfloor(contract: CapFloorContract, *, asof: date,
                   discount_curve: ql.YieldTermStructureHandle,
                   forwarding_curve: ql.YieldTermStructureHandle,
                   optionlet_volatility: ql.OptionletVolatilityStructureHandle,
                   historical_fixings: dict[date, float],
                   market_roles: SuppliedCapFloorMarketRoles,
                   today_fixing_policy: str = "require") -> CapFloorPrice:
    """Price a resolved cap/floor/collar with separate discount and projection curves."""
    q_asof = ql.Date.from_date(asof)
    if today_fixing_policy != "require":
        raise ValueError("today fixing policy must explicitly require supplied fixings")
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
        optionlet_volatility.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount, forwarding and optionlet-vol handles are required") from exc
    if (discount_curve.referenceDate() != q_asof or forwarding_curve.referenceDate() != q_asof
            or optionlet_volatility.referenceDate() != q_asof):
        raise ValueError("all supplied market references must equal asof")
    if any(day > asof or not isfinite(float(value)) for day, value in historical_fixings.items()):
        raise ValueError("historical_fixings must be finite and no later than asof")
    old = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    old_today = ql.Settings.instance().enforcesTodaysHistoricFixings
    index = None
    added_fixings = False
    try:
        ql.Settings.instance().evaluationDate = q_asof
        ql.Settings.instance().enforcesTodaysHistoricFixings = True
        ql.IborCoupon.createIndexedCoupons()
        index = make_index(contract.index_name, forwarding_curve=forwarding_curve,
                           override=contract.index_override)
        if (index.currency().code().upper() != contract.currency.upper()
                or index.tenor() != ql.Period(contract.tenor)
                or index.fixingCalendar().name() != contract.index_calendar.name()
                or index.fixingDays() != contract.fixing_days):
            raise ValueError("contract currency, index, tenor or fixing convention do not agree")
        start = ql.Date.from_date(contract.start)
        end = ql.Date.from_date(contract.end)
        schedule = ql.Schedule(start, end, ql.Period(contract.tenor), contract.calendar,
            contract.schedule_convention, contract.term_convention,
            contract.schedule_rule, contract.end_of_month)
        required = set()
        for i in range(len(schedule) - 1):
            fixing = index.fixingDate(schedule[i])
            if schedule[i + 1] > q_asof and fixing <= q_asof:
                required.add(date(fixing.year(), fixing.month(), fixing.dayOfMonth()))
        missing = required - set(historical_fixings)
        if missing:
            raise ValueError(f"missing required historical {contract.index_name} fixing(s): "
                             + ", ".join(day.isoformat() for day in sorted(missing)))
        if historical_fixings and index.name() in ql.IndexManager.instance().histories():
            raise ValueError(f"pre-existing {contract.index_name} fixing history prevents isolated caller fixings")
        for day, value in historical_fixings.items():
            index.addFixing(ql.Date.from_date(day), float(value))
            added_fixings = True
        leg = ql.IborLeg([contract.notional], schedule, index, contract.day_count,
            contract.payment_convention, [contract.fixing_days], [contract.gearing],
            [contract.spread], withIndexedCoupons=True)
        if contract.option_type == "cap":
            instrument = ql.Cap(leg, [contract.cap_strike])
        elif contract.option_type == "floor":
            instrument = ql.Floor(leg, [contract.floor_strike])
        else:
            instrument = ql.Collar(leg, [contract.cap_strike], [contract.floor_strike])
        instrument.setPricingEngine(ql.BachelierCapFloorEngine(discount_curve,
                                                               optionlet_volatility))
        unsigned = float(instrument.NPV())
        if not isfinite(unsigned):
            raise ValueError("QuantLib cap/floor NPV is nonfinite")
        return CapFloorPrice(contract.trade_id, contract.currency,
                             contract.position * unsigned, unsigned, market_roles)
    finally:
        if added_fixings and index is not None:
            index.clearFixings()
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old
        ql.Settings.instance().enforcesTodaysHistoricFixings = old_today
