"""Resolve native term and simple compounded overnight coupon path geometry."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isclose, isfinite

import QuantLib as ql

from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.daycounts import day_counter
from ingot.conventions.registry import IndexConventionRegistry
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError


@dataclass(frozen=True, slots=True)
class OvernightPathCoupon:
    """One compounded QL coupon with an immutable, full daily observation grid.

    No telescopic schedule compression, lookback, lockout or daily spread.
    Each observation weight belongs to its index period, not the coupon
    payment clock. The installed QL pricer determines the compounded rate
    normalization; the simple additive spread uses the coupon payment clock.
    """

    trade_id: str
    leg_no: int
    cashflow_no: int
    pay_date: date
    accrual_start: date
    accrual_end: date
    accrual: float
    rate_accrual: float
    rate_basis: str
    notional: float
    payer: bool
    currency: str
    index: str
    spread: float
    fixing_dates: tuple[date, ...]
    value_dates: tuple[date, ...]
    weights: tuple[float, ...]
    gearing: float = 1.0

    def __post_init__(self):
        fixings, values, weights = map(tuple, (self.fixing_dates, self.value_dates, self.weights))
        if (not fixings or len(fixings) != len(weights) or len(values) != len(weights) + 1
                or any(type(d) is not date for d in (*fixings, *values, self.pay_date,
                                                     self.accrual_start, self.accrual_end))
                or self.accrual_start != values[0] or self.accrual_end != values[-1]
                or self.pay_date < self.accrual_end
                or any(a >= b for a, b in zip(values, values[1:]))
                or any(a >= b for a, b in zip(fixings, fixings[1:]))
                or any(f > v for f,v in zip(fixings,values))
                or any(not isfinite(w) or w <= 0 for w in weights)
                or not isfinite(self.accrual) or self.accrual <= 0
                or not isfinite(self.rate_accrual) or self.rate_accrual <= 0
                or self.rate_basis not in {"index", "coupon"}
                or not isclose(self.rate_accrual, fsum(weights) if self.rate_basis == "index"
                               else self.accrual, abs_tol=1e-13, rel_tol=1e-12)
                or not isfinite(self.notional) or self.notional <= 0
                or not isfinite(self.spread) or not isfinite(self.gearing) or type(self.payer) is not bool
                or not self.trade_id or not self.index or not self.currency
                or type(self.leg_no) is not int or self.leg_no <= 0
                or type(self.cashflow_no) is not int or self.cashflow_no < 0):
            raise ValueError("invalid native compounded overnight path geometry")
        for name, value in (("fixing_dates", fixings), ("value_dates", values), ("weights", weights)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class OvernightOptionletPathCoupon:
    """A compounded coupon geometry with one cap/floor option on its rate."""

    coupon: OvernightPathCoupon
    option_type: str
    position: float
    strike: float

    def __post_init__(self):
        if (not isinstance(self.coupon, OvernightPathCoupon)
                or self.option_type not in {"cap", "floor"}
                or not isfinite(self.position) or self.position not in {-1., 1.}
                or not isfinite(self.strike)):
            raise ValueError("invalid compounded overnight optionlet path contract")


@dataclass(frozen=True, slots=True)
class NativeSwapPathBook:
    term_cashflows: tuple[CashflowSpec, ...]
    overnight_coupons: tuple[OvernightPathCoupon, ...]

    def __post_init__(self):
        terms, overnight = tuple(self.term_cashflows), tuple(self.overnight_coupons)
        if (any(not isinstance(c, CashflowSpec) for c in terms)
                or any(not isinstance(c, OvernightPathCoupon) for c in overnight)):
            raise TypeError("typed native term and overnight path geometry required")
        keys = [(c.trade_id,c.leg_no,c.cashflow_no) for c in (*terms,*overnight)]
        if len(set(keys)) != len(keys):
            raise ValueError("native path book coupon identities must be unique")
        if len({c.rate_basis for c in overnight}) > 1:
            raise ValueError("native path book must share the resolved QL rate basis")
        object.__setattr__(self,"term_cashflows",terms)
        object.__setattr__(self,"overnight_coupons",overnight)


def _ql_compounded_rate_basis(index) -> str:
    """Resolve the installed QL pricer's normalization without mutating state.

    Public QL 1.44 and some native forks differ in the denominator of the
    compounded *rate* when the coupon and index clocks differ. Probe the actual
    library on strictly future dates, independent of financial inputs. Only
    the two explicitly derived alternatives are accepted. This is a capability
    check, not a fitted price correction.
    """
    calendar = index.fixingCalendar()
    asof = ql.Settings.instance().evaluationDate  # read only; no fixings loaded
    start = calendar.advance(asof, 10 + index.fixingDays(), ql.Days)
    end = calendar.advance(start, 20, ql.Days)
    curve = ql.FlatForward(asof, .05, ql.Actual365Fixed())
    probe_index = ql.OvernightIndex(
        f"{index.familyName()}/compounding-basis-probe", index.fixingDays(),
        index.currency(), calendar, ql.Actual360(), ql.YieldTermStructureHandle(curve))
    probe = ql.OvernightIndexedCoupon(end,1.,start,end,probe_index,1.,0.,
                                     dayCounter=ql.Actual365Fixed())
    compound = curve.discount(start)/curve.discount(end)-1.
    actual = probe.rate()
    index_rate = compound/probe_index.dayCounter().yearFraction(start,end)
    coupon_rate = compound/probe.accrualPeriod()
    matches = [basis for basis,rate in (("index",index_rate),("coupon",coupon_rate))
               if isclose(actual,rate,rel_tol=1e-12,abs_tol=1e-12)]
    if len(matches) != 1:
        raise UnsupportedAnalyticsError("unrecognized QuantLib overnight compounded rate basis")
    return matches[0]


def _overnight_coupon(trade, number, leg, terms, schedule, index, rate_basis):
    # Use the same full QuantLib coupon as the isolated deterministic worker.
    # Exclude effective lag overrides until the corresponding observation
    # history/identity and coupon conventions have been separately proven.
    if terms.fixing_days is not None and terms.fixing_days != index.fixingDays():
        raise UnsupportedAnalyticsError("native overnight path requires the declared index fixing lag")
    dc = day_counter(terms.coupon_day_count)
    if dc.name() not in {"Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"}:
        raise UnsupportedAnalyticsError("native overnight path requires a supported coupon accrual clock")
    start, end, payment = map(ql.Date.from_date, (schedule.accrual_start,
                                                 schedule.accrual_end, schedule.payment_date))
    if (not index.fixingCalendar().isBusinessDay(start)
            or not index.fixingCalendar().isBusinessDay(end) or payment < end):
        raise UnsupportedAnalyticsError("native overnight path requires adjusted endpoints and payment at or after accrual end")
    coupon = ql.OvernightIndexedCoupon(payment, schedule.notional, start, end,
                                       index, 1.0, schedule.spread, dayCounter=dc)
    fixings, values, weights = tuple(coupon.fixingDates()), tuple(coupon.valueDates()), tuple(coupon.dt())
    if (len(fixings) != len(weights) or len(values) != len(weights)+1
            or values[0] != start or values[-1] != end
            or any(not index.isValidFixingDate(fixing)
                   or index.valueDate(fixing) != a or index.maturityDate(a) != b
                   or index.dayCounter().yearFraction(a,b) != weight
                   for fixing,a,b,weight in zip(fixings,values[:-1],values[1:],weights,strict=True))):
        raise UnsupportedAnalyticsError("native overnight path requires contiguous exact index observation periods")
    rate_accrual = (index.dayCounter().yearFraction(values[0],values[-1])
                   if rate_basis == "index" else coupon.accrualPeriod())
    return OvernightPathCoupon(
        trade.trade_id, number, schedule.number, schedule.payment_date,
        schedule.accrual_start, schedule.accrual_end, float(coupon.accrualPeriod()),
        float(rate_accrual), rate_basis, schedule.notional, schedule.payer, leg.currency, leg.index, schedule.spread,
        tuple(d.to_date() for d in fixings), tuple(d.to_date() for d in values),
        tuple(float(w) for w in weights),
    )


def compile_native_swap_path_book(trades, settings, conventions: IndexConventionRegistry,
                                  *, allow_overnight: bool = False) -> NativeSwapPathBook:
    """Compile once; unsupported graph callers retain their term-only guard."""
    if settings.include_settlement_date_flows:
        raise UnsupportedAnalyticsError("native XVA uses ex-payment marks, excluding today's settlements")
    if settings.use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("native LGM currently supports indexed term coupons, not at-par coupons")
    flows, overnight, rate_basis = [], [], None
    for trade in trades:
        if not isinstance(trade, Swap) or len(trade.legs) < 2:
            raise UnsupportedAnalyticsError("native LGM requires swaps with at least two legs")
        for number, leg in enumerate(trade.legs, 1):
            terms = native_swap_schedule(leg, conventions)
            if leg.leg_type == "fixed" and leg.spread != 0:
                raise UnsupportedAnalyticsError("native LGM does not support a fixed leg spread")
            is_on = False
            if leg.leg_type == "float":
                convention = conventions.resolve(leg.index)
                if convention.currency != leg.currency:
                    raise ValueError("native LGM floating index currency differs from leg")
                is_on = convention.overnight
                if is_on and not allow_overnight:
                    raise UnsupportedAnalyticsError("native LGM overnight path coupons are not yet supported by this graph")
            q_index = conventions.make(leg.index) if is_on else None
            if is_on and rate_basis is None:
                rate_basis = _ql_compounded_rate_basis(q_index)
            for coupon in compile_schedule(terms):
                if is_on:
                    overnight.append(_overnight_coupon(trade, number, leg, terms, coupon, q_index, rate_basis))
                    continue
                index = coupon.index_dates
                flows.append(CashflowSpec(
                    trade.trade_id, number, coupon.number, coupon.payment_date,
                    coupon.accrual_start, coupon.accrual_end, coupon.coupon_accrual,
                    coupon.notional, coupon.payer, leg.currency,
                    fixed_rate=coupon.fixed_rate, index=leg.index if index else None,
                    spread=coupon.spread, fixing_date=index.fixing_date if index else None,
                    index_maturity_date=index.maturity_date if index else None,
                    index_value_date=index.value_date if index else None,
                    index_accrual=index.index_accrual if index else None,
                    index_day_count=index.convention.day_count if index else None,
                    coupon_day_count=terms.coupon_day_count,
                ))
    return NativeSwapPathBook(tuple(flows), tuple(overnight))
