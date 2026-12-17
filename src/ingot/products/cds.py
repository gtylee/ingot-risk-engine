"""Deterministic running/upfront CDS and underlying-basket midpoint valuation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class CdsTerms:
    """Source contract; constituent notionals form explicit protection amounts."""
    trade_id: str
    currency: str
    start: date
    end: date
    coupon_tenor: str
    calendar: str
    convention: str
    termination_convention: str
    payment_convention: str
    coupon_day_count: str
    buyer: bool
    running_rate: float
    upfront_rate: float | None
    protection_start: date
    upfront_date: date | None
    trade_date: date | None
    rebates_accrual: bool
    settles_accrual: bool
    pays_at_default_time: bool
    cash_settlement_days: int
    components: tuple[tuple[str, float], ...]

    def __post_init__(self):
        if (not self.trade_id or not self.currency or self.start >= self.end
                or not self.components or len({key for key, _ in self.components}) != len(self.components)
                or any(not key or not isfinite(value) or value <= 0 for key,value in self.components)
                or not isfinite(self.running_rate) or self.running_rate < 0
                or (self.upfront_rate is not None and not isfinite(self.upfront_rate))
                or self.cash_settlement_days < 0):
            raise ValueError("invalid source CDS terms")


def price_midpoint_cds(terms: CdsTerms, *, asof: date, discount: ql.YieldTermStructure,
                       credit: Mapping[str, tuple[ql.DefaultProbabilityTermStructure,float]]) -> float:
    return _evaluate_midpoint_cds(terms, asof=asof, discount=discount, credit=credit).npv


@dataclass(frozen=True, slots=True)
class CdsPremium:
    payment_date: date
    accrual_start: date
    accrual_end: date
    accrual: float
    amount: float
    accrued: float


def price_midpoint_cds_with_premiums(
    terms: CdsTerms, *, asof: date, discount: ql.YieldTermStructure,
    credit: Mapping[str, tuple[ql.DefaultProbabilityTermStructure, float]],
) -> tuple[float, tuple[CdsPremium, ...]]:
    """Price and report scheduled premium-only future cashflows on actual CDS coupons."""
    if terms.upfront_rate not in (None, 0.0):
        raise UnsupportedInputError("ordinary CDS premium report does not support a nonzero upfront flow")
    result = midpoint_cds_components(terms, asof=asof, discount=discount, credit=credit)
    return result.npv, result.premiums


@dataclass(frozen=True, slots=True)
class MidpointCdsComponents:
    npv: float
    clean_coupon_leg: float
    protection_leg: float
    premiums: tuple[CdsPremium, ...]


def midpoint_cds_components(
    terms: CdsTerms, *, asof: date, discount: ql.YieldTermStructure,
    credit: Mapping[str, tuple[ql.DefaultProbabilityTermStructure, float]],
) -> MidpointCdsComponents:
    return _evaluate_midpoint_cds(terms, asof=asof, discount=discount, credit=credit, include_premiums=True)


def _evaluate_midpoint_cds(
    terms: CdsTerms, *, asof: date, discount: ql.YieldTermStructure,
    credit: Mapping[str, tuple[ql.DefaultProbabilityTermStructure, float]],
    include_premiums: bool = False,
) -> MidpointCdsComponents:
    """Price the configured fixed coupon protection by its constituent curves.

    ORE's CDS2015 schedule uses a null trade date if absent from XML. Passing
    the inferred protection-start-minus-one explicitly to QuantLib would
    alter the accrual rebate by a full coupon day. Final ACT/360 includes
    the last day, as source CDS does. Basket valuation is linear in its
    explicit constituent notionals under Underlying/MidPointIndexCdsEngine.
    """
    if set(credit) != {key for key,_ in terms.components}:
        raise ValueError("CDS credit bindings differ from constituent names")
    asof_q = ql.Date.from_date(asof)
    if discount.referenceDate() != asof_q:
        raise ValueError("CDS discount reference date differs")
    settings=ql.Settings.instance()
    prior=settings.evaluationDate
    try:
        settings.evaluationDate=asof_q
        schedule=ql.Schedule(ql.Date.from_date(terms.start), ql.Date.from_date(terms.end),
            ql.Period(terms.coupon_tenor), _calendar(terms.calendar),
            _convention(terms.convention), _convention(terms.termination_convention),
            ql.DateGeneration.CDS2015, False)
        protect=ql.Date.from_date(terms.protection_start)
        trade=ql.Date.from_date(terms.trade_date) if terms.trade_date else ql.Date()
        # Native removes periods before the protection start. This bounded
        # source contract supports the regular, first live coupon period.
        effective = trade + 1 if terms.trade_date else protect
        if len(schedule) < 2 or not schedule[0] <= effective < schedule[1]:
            raise UnsupportedInputError("CDS protection starts outside the first source coupon period")
        dc=day_counter(terms.coupon_day_count)
        last=ql.Actual360(True) if dc == ql.Actual360() else dc
        pay=_convention(terms.payment_convention)
        side=ql.Protection.Buyer if terms.buyer else ql.Protection.Seller
        values=[]
        clean, protection = [], []
        premiums = ()
        for name, notional in terms.components:
            curve,recovery=credit[name]
            if curve.referenceDate()!=asof_q or not 0<=recovery<1:
                raise ValueError("invalid selected CDS credit curve/recovery")
            if terms.upfront_rate is None:
                cds=ql.CreditDefaultSwap(side, notional, terms.running_rate, schedule,
                    pay, dc, terms.settles_accrual, terms.pays_at_default_time, protect,
                    None, last, terms.rebates_accrual, trade, terms.cash_settlement_days)
            else:
                upfront=ql.Date.from_date(terms.upfront_date) if terms.upfront_date else ql.Date()
                cds=ql.CreditDefaultSwap(side, notional, terms.upfront_rate, terms.running_rate,
                    schedule, pay, dc, terms.settles_accrual, terms.pays_at_default_time, protect,
                    upfront, None, last, terms.rebates_accrual, trade, terms.cash_settlement_days)
            cds.setPricingEngine(ql.MidPointCdsEngine(ql.DefaultProbabilityTermStructureHandle(curve),
                             recovery, ql.YieldTermStructureHandle(discount)))
            values.append(float(cds.NPV()))
            if include_premiums:
                clean.append(float(cds.couponLegNPV() + cds.accrualRebateNPV()))
                protection.append(float(cds.defaultLegNPV()))
            if include_premiums and len(values) == 1:
                signed_scale = (-1.0 if terms.buyer else 1.0) * fsum(v for _, v in terms.components) / notional
                coupons = (ql.as_coupon(flow) for flow in cds.coupons() if flow.date() > asof_q)
                premiums = tuple(CdsPremium(
                    c.date().to_date(), c.accrualStartDate().to_date(), c.accrualEndDate().to_date(),
                    c.accrualPeriod(), signed_scale * c.amount(), signed_scale * c.accruedAmount(asof_q) or 0.0,
                ) for c in coupons)
        result=fsum(values)
        if not isfinite(result):
            raise ValueError("CDS value must be finite")
        return MidpointCdsComponents(result, fsum(clean), fsum(protection), premiums)
    finally:
        settings.evaluationDate=prior
