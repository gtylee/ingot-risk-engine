"""Resolved cross-currency swap contract types and signed cashflow kernels."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

from ingot.domain.cashflows import CashflowSpec


@dataclass(frozen=True, slots=True)
class ResetNotional:
    foreign_currency: str
    foreign_amount: float
    source_fx_index: str
    resolved_fx_index: str
    fixing_date: date
    domestic_currency: str
    fx_base_currency: str
    fx_quote_currency: str

    def __post_init__(self) -> None:
        if (not self.foreign_currency or not self.domestic_currency
                or self.foreign_currency == self.domestic_currency
                or not self.source_fx_index or not self.resolved_fx_index
                or not self.fx_base_currency or not self.fx_quote_currency
                or self.fx_base_currency == self.fx_quote_currency
                or not isfinite(self.foreign_amount) or self.foreign_amount <= 0):
            raise ValueError("reset notional currencies, FX identities and amount must be explicit")
        if {self.fx_base_currency, self.fx_quote_currency} != {
                self.foreign_currency, self.domestic_currency}:
            raise ValueError("FX quote currencies must match reset domestic and foreign currencies")

    def amount(self, fx_quote: float) -> float:
        """Convert foreign notional into domestic amount using explicit FX quote orientation."""
        if not isfinite(fx_quote) or fx_quote <= 0:
            raise ValueError("FX fixing must be finite and positive")
        if self.fx_base_currency == self.domestic_currency:
            return self.foreign_amount / fx_quote
        return self.foreign_amount * fx_quote


@dataclass(frozen=True, slots=True)
class CCSCoupon:
    trade_id: str
    leg_no: int
    number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual: float
    currency: str
    payer: bool
    fixed_rate: float | None
    index: str | None
    spread: float
    fixing_date: date | None
    fixed_notional: float | None
    reset_notional: ResetNotional | None
    cashflow_spec: CashflowSpec | None


@dataclass(frozen=True, slots=True)
class CCSPrincipalEvent:
    trade_id: str
    leg_no: int
    event_id: str
    kind: str
    payment_date: date
    currency: str
    payer: bool
    leg_direction: int  # -1 at period start, +1 at period end before payer sign
    fixed_notional: float | None
    reset_notional: ResetNotional | None

    def signed_amount(self, fx_quote: float | None = None) -> float:
        if self.fixed_notional is not None:
            amount = self.fixed_notional
        elif self.reset_notional is not None and fx_quote is not None:
            amount = self.reset_notional.amount(fx_quote)
        else:
            raise ValueError("FX-reset principal requires a keyed source fixing")
        return self.leg_direction * (-1 if self.payer else 1) * amount


@dataclass(frozen=True, slots=True)
class CCSContract:
    trade_id: str
    counterparty: str
    netting_set: str
    coupons: tuple[CCSCoupon, ...]
    principal_events: tuple[CCSPrincipalEvent, ...]
    currencies: tuple[str, str]


@dataclass(frozen=True, slots=True)
class CCSContractBook:
    contracts: tuple[CCSContract, ...]
    source_sha256: str
    fx_convention_sha256: str

    def resolve_principal(self, fx_fixings: Mapping[tuple[str, date], float]
                          ) -> tuple[tuple[str, str, date, str, float], ...]:
        """Signed ledger keyed by each reset's source FX index and fixing date."""
        rows = []
        for contract in self.contracts:
            for event in contract.principal_events:
                reset = event.reset_notional
                fixing = None if reset is None else fx_fixings.get(
                    (reset.source_fx_index, reset.fixing_date))
                rows.append((contract.trade_id, event.event_id, event.payment_date,
                             event.currency, event.signed_amount(fixing)))
        return tuple(rows)


def signed_coupon_amount(notional: float, accrual: float, rate: float, payer: bool) -> float:
    """Return a fixed/floating coupon amount with its explicit leg direction."""
    if (not isfinite(notional) or notional <= 0 or not isfinite(accrual)
            or accrual < 0 or not isfinite(rate) or not isinstance(payer, bool)):
        raise ValueError("coupon notional, accrual, rate and payer direction are invalid")
    return (-1.0 if payer else 1.0) * notional * accrual * rate
