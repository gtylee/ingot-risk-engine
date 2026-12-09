"""Immutable deterministic bond forward terms and valuation receipts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _date, _finite, _positive, _text
from ingot.products.bond_financing import require_financed_bond
from ingot.products.bond_terms import BondCashflowValue, BondContract


@dataclass(frozen=True, slots=True)
class BondForwardContract:
    """Long receives bond economics, pays agreed strike and compensation.

    Strike can be a total currency amount (native ORE Amount) or per 100 of
    actual outstanding face at the bond delivery date. Clean adds accrued
    interest to strike; dirty already includes it. The bond's positive
    holdings is the number of securities, not another direction.
    """

    trade_id: str
    bond: BondContract
    forward_maturity: date
    settlement_type: str  # "Physical" or "Cash"
    strike: float
    strike_unit: str  # "amount" or "per100"
    price_basis: str  # "clean" or "dirty"
    long_in_forward: bool
    discount_curve_id: str
    cash_settlement_date: date | None = None
    compensation_amount: float = 0.0
    compensation_date: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "bond forward trade ID"))
        object.__setattr__(self, "discount_curve_id", _text(
            self.discount_curve_id, "forward discount curve ID"))
        require_financed_bond(self.bond)
        _date(self.forward_maturity, "forward maturity")
        if not self.bond.issue_date <= self.forward_maturity < self.bond.maturity_date:
            raise ValueError("forward maturity must fall in the underlying bond lifetime")
        if self.settlement_type not in {"Physical", "Cash"}:
            raise ValueError("forward settlement type must be Physical or Cash")
        if self.settlement_type == "Cash":
            if self.cash_settlement_date is None:
                raise ValueError("cash settlement date must be explicit")
            _date(self.cash_settlement_date, "cash settlement date")
            if self.cash_settlement_date < self.forward_maturity:
                raise ValueError("cash settlement cannot precede forward maturity")
        elif self.cash_settlement_date is not None:
            raise ValueError("physical delivery date follows bond settlement conventions")
        _positive(self.strike, "forward strike")
        if self.strike_unit not in {"amount", "per100"}:
            raise ValueError("bond forward strike unit must be amount or per100")
        if self.price_basis not in {"clean", "dirty"}:
            raise ValueError("bond forward price basis must be clean or dirty")
        if type(self.long_in_forward) is not bool:
            raise ValueError("forward direction must be explicit")
        _finite(self.compensation_amount, "forward compensation amount")
        if self.compensation_amount < 0:
            raise ValueError("compensation must be nonnegative and paid by the long")
        if self.compensation_date is None:
            if self.compensation_amount:
                raise ValueError("nonzero compensation requires an explicit payment date")
        else:
            _date(self.compensation_date, "forward compensation date")
            if self.compensation_date > self.forward_maturity:
                raise ValueError("compensation date cannot follow forward maturity")
        if any(resolve_index(index).overnight for index in self.bond.floating_indices):
            raise ValueError("overnight forward delivery accrued interest is unsupported")

    @property
    def currency(self) -> str:
        return self.bond.currency


@dataclass(frozen=True, slots=True)
class BondForwardPayoff:
    """Net projected forward payoff or separately dated compensation."""

    payment_date: date
    flow_type: str
    signed_amount: float
    discount_factor: float
    signed_npv: float


@dataclass(frozen=True, slots=True)
class BondForwardPrice:
    trade_id: str
    security_id: str
    currency: str
    asof: date
    forward_maturity: date
    bond_delivery_date: date
    payoff_date: date
    effective_face_at_delivery: float
    dirty_forward_amount: float
    clean_forward_amount: float
    accrued_amount_at_delivery: float
    dirty_strike_amount: float
    carry_cashflows: tuple[BondCashflowValue, ...]
    entitled_cashflows: tuple[BondCashflowValue, ...]
    carry_npv: float
    signed_npv: float
    cashflows: tuple[BondForwardPayoff, ...]
    reference_curve_identity: str
    income_curve_identity: str
    forward_discount_curve_identity: str
    projection_curve_identities: tuple[tuple[str, str], ...]
    security_spread: float
    spread_on_income_curve: bool


__all__ = ["BondForwardContract", "BondForwardPrice", "BondForwardPayoff"]
