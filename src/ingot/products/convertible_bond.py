"""Bounded fixed-coupon convertible pricing through QuantLib's CRR lattice."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention, _pydate, _ql_date
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.market.convertible_bond import ConvertibleBondMarket, ResolvedConvertibleMarket
from ingot.products.convertible_terms import ConvertibleBondContract, ConvertibleCallability
from ingot.products.convertible_exercise import (
    ResolvedConvertibleCallability, live_convertible_rights,
    resolve_convertible_callability, validate_convertible_event_grid,
)


@dataclass(frozen=True, slots=True)
class ConvertibleBondPrice:
    """Holding-scaled currency values and model-specific per-100 quotations."""

    trade_id: str
    security_id: str
    currency: str
    asof: date
    settlement_date: date
    exercise_date: date
    time_steps: int
    face_amount: float
    holdings: float
    redemption_per100: float
    conversion_ratio: float
    conversion_ratio_per100: float
    redemption_conversion_price: float
    signed_npv: float
    signed_settlement_value: float
    signed_accrued_amount: float
    dirty_price_per100: float
    clean_price_per100: float
    accrued_per100: float
    market: ResolvedConvertibleMarket
    exercise_style: str
    live_conversion_dates: tuple[date, ...]
    acknowledged_past_conversion_dates: tuple[date, ...]
    live_callability: tuple[ResolvedConvertibleCallability, ...]
    acknowledged_past_callability: tuple[ConvertibleCallability, ...]


def _ql_schedule(contract: ConvertibleBondContract) -> ql.Schedule:
    terms = contract.bond.coupon_terms
    # Shared INGOT schedule is the source of contractual dates.
    coupons = contract.coupon_schedule
    return ql.Schedule(
        [_ql_date(coupons[0].accrual_start), *(_ql_date(c.accrual_end) for c in coupons)],
        _calendar(terms.calendar), _convention(terms.convention))


def _ql_convertible(contract: ConvertibleBondContract, exercise, schedule,
                    callability: ql.CallabilitySchedule) -> ql.ConvertibleFixedCouponBond:
    bond = contract.bond
    terms = bond.coupon_terms
    coupons = contract.coupon_schedule
    instrument = ql.ConvertibleFixedCouponBond(
        exercise, contract.conversion_ratio_per100, callability,
        _ql_date(bond.issue_date), bond.settlement_days, [terms.fixed_rate],
        day_counter(terms.coupon_day_count), schedule, bond.redemption_per100)

    # QL's convertible constructor fixes face to 100. Verify its promised
    # coupon/redemption schedule on that face against the shared terms.
    # Do not publish those promised cashflows as realised conversion outcomes.
    flows = tuple(instrument.cashflows())
    if len(flows) != len(coupons) + 1:
        raise UnsupportedInputError("convertible QL cashflow schedule differs from bond terms")
    for flow, coupon in zip(flows[:-1], coupons, strict=True):
        expected = coupon.signed_amount() / bond.face_amount * 100.0
        if (_pydate(flow.date()) != coupon.payment_date
                or not isclose(float(flow.amount()), expected, rel_tol=1e-12, abs_tol=1e-10)):
            raise UnsupportedInputError("convertible QL coupon dates or amounts differ from bond terms")
    if (_pydate(flows[-1].date()) != contract.exercise_date
            or not isclose(float(flows[-1].amount()), bond.redemption_per100,
                           rel_tol=1e-12, abs_tol=1e-10)
            or float(instrument.notional(_ql_date(bond.issue_date))) != 100.0):
        raise UnsupportedInputError("convertible QL redemption or normalised face differs from bond terms")
    return instrument


def price_convertible_bond(
    contract: ConvertibleBondContract,
    market: ConvertibleBondMarket,
    *,
    time_steps: int,
) -> ConvertibleBondPrice:
    """Price the supported convertible in its own currency.

    Uses the installed QL Tsiveriotis-Fernandes implementation, its constant
    coefficients and coupon/conversion ordering. The engine starts at the
    settlement date, so monetary NPV is supported only when settlement is
    asof. Prices are per 100; holdings and contractual face are applied once.
    """
    if not isinstance(contract, ConvertibleBondContract):
        raise TypeError("typed convertible bond contract required")
    if not isinstance(market, ConvertibleBondMarket):
        raise TypeError("typed convertible bond market required")
    if type(time_steps) is not int or time_steps < 2:
        raise ValueError("CRR lattice requires at least two integer time steps")
    bond = contract.bond
    if market.asof < bond.issue_date:
        raise UnsupportedInputError("convertible pricing does not support future bond issuance")
    resolved = market.resolve(
        security_id=bond.security_id, underlying_id=contract.underlying_id,
        currency=bond.currency, reference_curve_id=bond.reference_curve_id,
        exercise_date=contract.exercise_date)
    asof = _ql_date(market.asof)
    dc = day_counter(resolved.day_count)
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_events = settings.includeReferenceDateEvents
    previous_flows = settings.includeTodaysCashFlows
    try:
        settings.evaluationDate = asof
        # Existing holdings are marked after reference-date cash payments.
        settings.includeReferenceDateEvents = False
        settings.includeTodaysCashFlows = False
        rights = live_convertible_rights(contract, market.asof)
        validate_convertible_event_grid(
            contract, rights, asof=market.asof, day_counter=dc, time_steps=time_steps,
        )
        schedule = _ql_schedule(contract)
        exercise = rights.ql_exercise()
        instrument = _ql_convertible(contract, exercise, schedule, ql.CallabilitySchedule())
        callability, resolved_callability = resolve_convertible_callability(contract, rights, instrument)
        if resolved_callability:
            instrument = _ql_convertible(contract, exercise, schedule, callability)
        settlement = instrument.settlementDate()
        if settlement != asof:
            raise UnsupportedInputError("CRR convertible settlement must equal market asof")
        risk_free = ql.YieldTermStructureHandle(ql.FlatForward(asof, resolved.risk_free_rate, dc))
        dividends = ql.YieldTermStructureHandle(ql.FlatForward(asof, resolved.dividend_yield, dc))
        volatility = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(
            asof, ql.NullCalendar(), resolved.volatility.volatility, dc))
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(resolved.spot.value)), dividends, risk_free, volatility)
        instrument.setPricingEngine(ql.BinomialCRRConvertibleEngine(
            process, time_steps, ql.QuoteHandle(ql.SimpleQuote(resolved.issuer_spread.spread))))
        npv100 = float(instrument.NPV())
        settlement100 = float(instrument.settlementValue())
        dirty100 = float(instrument.dirtyPrice())
        clean100 = float(instrument.cleanPrice())
        accrued100 = float(instrument.accruedAmount())
        if (not isclose(npv100, settlement100, rel_tol=1e-12, abs_tol=1e-10)
                or not isclose(dirty100, settlement100, rel_tol=1e-12, abs_tol=1e-10)):
            raise ValueError("convertible QL NPV, settlement value and dirty price must agree on settlement date")
        if not isclose(dirty100, clean100 + accrued100, rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError("convertible clean, dirty and accrued prices do not reconcile")
        scale = bond.holdings * bond.face_amount / 100.0
        npv = scale * npv100
        settled = scale * settlement100
        accrued = scale * accrued100
        if (any(not isfinite(value) for value in (npv, settled, accrued, dirty100, clean100, accrued100))
                or dirty100 < 0.0 or accrued100 < 0.0):
            raise ValueError("convertible valuation must produce finite monetary amounts and nonnegative dirty/accrued price")
        return ConvertibleBondPrice(
            bond.trade_id, bond.security_id, bond.currency, market.asof, _pydate(settlement),
            contract.exercise_date, time_steps, bond.face_amount, bond.holdings,
            bond.redemption_per100, contract.conversion_ratio, contract.conversion_ratio_per100,
            contract.redemption_conversion_price, npv, settled, accrued,
            dirty100, clean100, accrued100, resolved, rights.exercise_style, rights.conversion_dates,
            rights.acknowledged_past_conversion_dates, resolved_callability, rights.acknowledged_past_callability)
    finally:
        settings.evaluationDate = previous_date
        settings.includeReferenceDateEvents = previous_events
        settings.includeTodaysCashFlows = previous_flows
