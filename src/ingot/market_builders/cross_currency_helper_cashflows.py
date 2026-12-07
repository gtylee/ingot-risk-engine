"""Typed snapshots from live cross-currency QuantLib helpers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Mapping

import QuantLib as ql

from ingot.market_builders.rate_helper_cashflows import (
    RateHelperCashflow,
    RateHelperCashflowGroup,
)


@dataclass(frozen=True, slots=True)
class CrossCurrencyLegRole:
    """Source-configured role for one helper leg in ORE report order."""

    helper_leg_no: int
    currency: str
    payer: bool
    nominal_factor: float
    discount_curve: ql.YieldTermStructure
    spread: float = 0.0

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        if (isinstance(self.helper_leg_no, bool) or self.helper_leg_no not in (0, 1)
                or len(currency) != 3 or not currency.isalpha()
                or not isinstance(self.payer, bool)
                or not math.isfinite(self.nominal_factor) or self.nominal_factor <= 0
                or not math.isfinite(self.spread)
                or not isinstance(self.discount_curve, ql.YieldTermStructure)):
            raise ValueError("cross-currency helper leg role is invalid")
        object.__setattr__(self, "currency", currency)


def _as_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _discount(curve: ql.YieldTermStructure, pay_date: ql.Date,
              asof: ql.Date) -> float:
    return 0.0 if pay_date < asof else float(curve.discount(pay_date))


def _fx_roles(source: str, target: str, base: str, spot: float,
              settlement: ql.Date, curves: Mapping[str, ql.YieldTermStructure]
              ) -> tuple[tuple[str, float], ...]:
    source, target, base = source.upper(), target.upper(), base.upper()
    if (len(source) != 3 or len(target) != 3 or source == target
            or base != target or set(curves) != {source, target}
            or not math.isfinite(spot) or spot <= 0):
        raise ValueError("cross-currency helper FX roles are incomplete")
    source_curve, target_curve = curves[source], curves[target]
    source_to_base = spot * target_curve.discount(settlement) / source_curve.discount(settlement)
    if not math.isfinite(source_to_base) or source_to_base <= 0:
        raise ValueError("cross-currency helper FX conversion is invalid")
    return ((source, float(source_to_base)), (target, 1.0))


def _leg_currency(leg: ql.Leg) -> str:
    for flow in leg:
        coupon = ql.as_coupon(flow)
        floating = ql.as_floating_rate_coupon(flow)
        if coupon is not None and floating is not None:
            return floating.index().currency().code().upper()
    raise ValueError("cross-currency helper leg has no floating coupon")


def cross_currency_basis_helper_cashflows(
    curve_id: str,
    quote_key: str,
    quote: float,
    helper: ql.RateHelper,
    *,
    asof: ql.Date,
    source_currency: str,
    target_currency: str,
    base_currency: str,
    spot: float,
    settlement_date: ql.Date,
    fx_discount_curves: Mapping[str, ql.YieldTermStructure],
    flat_index_currency: str,
    spread_index_currency: str,
    flat_is_domestic: bool,
) -> RateHelperCashflowGroup:
    """Snapshot the actual two-leg helper using ORE's source/target conventions."""
    swap = helper.swap()
    if swap.numberOfLegs() != 2:
        raise ValueError(f"{quote_key} cross-currency helper must have two legs")
    source, target = source_currency.upper(), target_currency.upper()
    flat, spread = flat_index_currency.upper(), spread_index_currency.upper()
    if ({source, target} != {flat, spread} or source == target
            or not math.isfinite(quote)):
        raise ValueError(f"{quote_key} cross-currency index and FX roles disagree")
    leg_currencies = tuple(_leg_currency(swap.leg(i)) for i in range(2))
    if set(leg_currencies) != {source, target} or len(set(leg_currencies)) != 2:
        raise ValueError(f"{quote_key} helper legs do not match configured FX currencies")

    # ORE reports the FX source as the receive leg and the target as the pay leg.
    # Its flat notional is spot when the flat leg is domestic; otherwise the spread
    # notional is spot. The helper legs themselves use unit notionals.
    flat_factor = spot if flat_is_domestic else 1.0
    spread_factor = 1.0 if flat_is_domestic else spot
    factors = {flat: flat_factor, spread: spread_factor}
    curves = {currency.upper(): curve for currency, curve in fx_discount_curves.items()}
    fx_rates = _fx_roles(source, target, base_currency, spot, settlement_date, curves)
    rows: list[RateHelperCashflow] = []
    for report_leg_no, currency in enumerate((source, target)):
        helper_leg_no = leg_currencies.index(currency)
        role = CrossCurrencyLegRole(
            helper_leg_no, currency, currency == target, factors[currency],
            curves[currency], quote if currency == spread else 0.0,
        )
        leg = swap.leg(role.helper_leg_no)
        payer_sign = -1.0 if role.payer else 1.0
        factor = role.nominal_factor
        discount_curve = role.discount_curve
        basis_spread = role.spread
        for cashflow_no, flow in enumerate(leg, 1):
            pay_date = flow.date()
            coupon = ql.as_coupon(flow)
            if coupon is None:
                rows.append(RateHelperCashflow(
                    report_leg_no, cashflow_no, _as_date(pay_date), currency,
                    float(flow.amount()) * payer_sign * factor * 1_000_000.0,
                    _discount(discount_curve, pay_date, asof), "Notional",
                ))
                continue
            floating = ql.as_floating_rate_coupon(flow)
            if floating is None:
                raise ValueError(f"{quote_key} helper has a non-floating basis coupon")
            accrual = float(coupon.accrualPeriod())
            nominal = float(coupon.nominal())
            if nominal <= 0 or floating.gearing() == 0:
                raise ValueError(f"{quote_key} helper coupon has invalid notional or gearing")
            rate = float(coupon.rate()) + basis_spread
            amount = accrual * rate * nominal * payer_sign * factor * 1_000_000.0
            fixing_date = floating.fixingDate()
            fixing_value = (float(floating.rate()) - float(floating.spread())) / float(floating.gearing())
            accrued_spread = 0.0
            start, end = coupon.accrualStartDate(), coupon.accrualEndDate()
            if asof > start:
                accrued_end = min(asof, end)
                accrued_spread = basis_spread * float(
                    coupon.dayCounter().yearFraction(start, accrued_end)
                ) * nominal
            accrued = (float(coupon.accruedAmount(asof)) + accrued_spread)
            flow_type = "InterestProjected" if fixing_date > asof else "Interest"
            rows.append(RateHelperCashflow(
                report_leg_no, cashflow_no, _as_date(pay_date), currency,
                amount, _discount(discount_curve, pay_date, asof), flow_type,
                rate, accrual, _as_date(start), _as_date(end),
                accrued * payer_sign * factor * 1_000_000.0,
                _as_date(fixing_date), fixing_value,
                nominal * factor * 1_000_000.0,
            ))
    return RateHelperCashflowGroup(
        curve_id, "XCCY Swap", base_currency, fx_rates, quote_key,
        _as_date(helper.pillarDate()), tuple(rows),
    )


def fx_forward_helper_cashflows(
    curve_id: str,
    quote_key: str,
    helper: ql.RateHelper,
    *,
    asof: ql.Date,
    source_currency: str,
    target_currency: str,
    spot: float,
    source_discount_curve: ql.YieldTermStructure,
    target_discount_curve: ql.YieldTermStructure,
) -> RateHelperCashflowGroup:
    """Snapshot the two unit FX-forward helper legs used by ORE's report."""
    source, target = source_currency.upper(), target_currency.upper()
    if (len(source) != 3 or len(target) != 3 or source == target
            or not math.isfinite(spot) or spot <= 0):
        raise ValueError(f"{quote_key} FX-forward roles are invalid")
    pay_date = helper.latestDate()
    earliest = helper.earliestDate()
    outright = float(helper.impliedQuote()) + spot
    if not math.isfinite(outright) or outright <= 0:
        raise ValueError(f"{quote_key} FX-forward implied outright is invalid")
    source_to_target = spot * target_discount_curve.discount(earliest) / source_discount_curve.discount(earliest)
    rows = (
        RateHelperCashflow(
            0, 1, _as_date(pay_date), source, 1_000_000.0,
            _discount(source_discount_curve, pay_date, asof), "Notional",
        ),
        RateHelperCashflow(
            1, 1, _as_date(pay_date), target, -outright * 1_000_000.0,
            _discount(target_discount_curve, pay_date, asof), "Notional",
        ),
    )
    return RateHelperCashflowGroup(
        curve_id, "FX Forward", target,
        ((source, float(source_to_target)), (target, 1.0)),
        quote_key, _as_date(helper.pillarDate()), rows,
    )
