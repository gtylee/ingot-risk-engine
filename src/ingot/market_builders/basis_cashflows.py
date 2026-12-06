"""Reusable fair-spread calculations for resolved discount cashflows."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


def _positive(value: float) -> bool:
    return isfinite(value) and value > 0.0


@dataclass(frozen=True, slots=True)
class DiscountedCashflow:
    amount: float
    discount_factor: float

    def __post_init__(self) -> None:
        if not isfinite(self.amount) or not _positive(self.discount_factor):
            raise ValueError("cashflow amount must be finite and discount factor positive")


@dataclass(frozen=True, slots=True)
class CompoundedBasisCoupon:
    observation_rates: tuple[float, ...]
    accrual_fractions: tuple[float, ...]
    discount_factor: float
    spread_accrual_fraction: float

    def __post_init__(self) -> None:
        rates = tuple(float(rate) for rate in self.observation_rates)
        accruals = tuple(float(value) for value in self.accrual_fractions)
        if (not rates or len(rates) != len(accruals)
                or any(not isfinite(rate) for rate in rates)
                or any(not _positive(value) for value in accruals)
                or not _positive(self.discount_factor)
                or not _positive(self.spread_accrual_fraction)):
            raise ValueError("compounded coupon inputs are invalid")
        object.__setattr__(self, "observation_rates", rates)
        object.__setattr__(self, "accrual_fractions", accruals)


@dataclass(frozen=True, slots=True)
class ResettableBasisCoupon:
    reference_coupon_amount: float
    reference_payment_discount: float
    reference_accrual_fraction: float
    reset_coupon_amount: float
    reset_payment_discount: float
    reset_start_discount: float
    reset_end_discount: float
    reference_start_discount: float
    reference_reset_discount: float
    reset_reset_discount: float

    def __post_init__(self) -> None:
        amounts = (self.reference_coupon_amount, self.reset_coupon_amount)
        discounts = (self.reference_payment_discount, self.reset_payment_discount,
                     self.reset_start_discount, self.reset_end_discount,
                     self.reference_start_discount, self.reference_reset_discount,
                     self.reset_reset_discount)
        if (any(not isfinite(value) for value in amounts)
                or not _positive(self.reference_accrual_fraction)
                or any(not _positive(value) for value in discounts)):
            raise ValueError("resettable coupon inputs are invalid")


def fair_compounded_basis_spread(
    pay_leg: Sequence[DiscountedCashflow],
    receive_coupons: Sequence[CompoundedBasisCoupon],
) -> float:
    """Return the spread on the compounded receive leg that balances two legs."""
    payments, coupons = tuple(pay_leg), tuple(receive_coupons)
    if not payments or not coupons:
        raise ValueError("both resolved basis legs must contain cashflows")
    pay_value = sum(row.amount * row.discount_factor for row in payments)
    receive_value = 0.0
    spread_annuity = 0.0
    for row in coupons:
        product = 1.0
        for rate, accrual in zip(row.observation_rates, row.accrual_fractions):
            product *= 1.0 + rate * accrual
        receive_value += (product - 1.0) * row.discount_factor
        spread_annuity += row.spread_accrual_fraction * row.discount_factor
    if not isfinite(spread_annuity) or spread_annuity <= 0.0:
        raise ValueError("basis spread annuity must be positive and finite")
    result = (pay_value - receive_value) / spread_annuity
    if not isfinite(result):
        raise ValueError("fair basis spread is not finite")
    return result


def fair_resettable_basis_spread(
    spot_conversion: float,
    reference_start_discount: float,
    reference_end_discount: float,
    coupons: Sequence[ResettableBasisCoupon],
) -> float:
    """Price a resettable leg against a constant-notional reference leg.

    All dates, coupon amounts, and discount factors are resolved by the caller.
    Reset notionals use the supplied spot conversion and relative discount
    factors at the accrual start and reset reference date.
    """
    rows = tuple(coupons)
    if (not rows or not _positive(spot_conversion)
            or not _positive(reference_start_discount)
            or not _positive(reference_end_discount)):
        raise ValueError("resettable basis inputs are incomplete")
    reference_value = -reference_start_discount + reference_end_discount
    reset_value = 0.0
    spread_annuity = 0.0
    for row in rows:
        reset_notional = (
            spot_conversion * row.reference_start_discount / row.reset_start_discount
            * row.reset_reset_discount / row.reference_reset_discount
        )
        reference_value += row.reference_coupon_amount * row.reference_payment_discount
        spread_annuity += row.reference_accrual_fraction * row.reference_payment_discount
        reset_value += reset_notional * (
            row.reset_coupon_amount * row.reset_payment_discount
            - row.reset_start_discount + row.reset_end_discount
        )
    if not isfinite(spread_annuity) or spread_annuity <= 0.0:
        raise ValueError("resettable basis spread annuity must be positive and finite")
    result = (reset_value / spot_conversion - reference_value) / spread_annuity
    if not isfinite(result):
        raise ValueError("resettable basis spread is not finite")
    return result


__all__ = [
    "CompoundedBasisCoupon",
    "DiscountedCashflow",
    "ResettableBasisCoupon",
    "fair_compounded_basis_spread",
    "fair_resettable_basis_spread",
]
