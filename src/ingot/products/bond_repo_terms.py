"""Immutable established bond repo terms and valuation receipts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.bond_financing import require_financed_bond
from ingot.products.bond_terms import BondContract, BondPrice


@dataclass(frozen=True, slots=True)
class BondRepoContract:
    """Established repo financing with explicit notional, rate and direction.

    Cash leg is an ordinary fixed, IBOR or compounded overnight schedule.
    Its payer receives the security and owes principal + interest; the
    receiver is the opposite position. Final principal is added automatically
    as in ORE, so exchange flags are prohibited. Cash proceeds (including a
    negotiated haircut) enter as cash notional, not inferred from today's bond.
    """

    trade_id: str
    bond: BondContract
    cash_leg: ScheduleTerms
    include_security_leg: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "bond repo trade ID"))
        require_financed_bond(self.bond)
        terms = self.cash_leg
        if not isinstance(terms, ScheduleTerms):
            raise TypeError("repo cash leg requires explicit ScheduleTerms")
        if terms.index_override is not None:
            raise UnsupportedAnalyticsError("bond repo does not yet support configured index conventions")
        if (terms.notional_initial_exchange or terms.notional_final_exchange
                or terms.notional_payment_lag):
            raise ValueError("repo owns final principal; leg exchanges are prohibited")
        if terms.fixed_rate is not None and terms.spread:
            raise ValueError("fixed repo rate cannot carry a floating spread")
        if terms.index_name is not None and resolve_index(terms.index_name).currency != self.bond.currency:
            raise ValueError("repo financing index currency differs from security currency")
        if terms.start < self.bond.issue_date or terms.end >= self.bond.maturity_date:
            raise ValueError("repo cash schedule must lie within the bond lifetime")
        if type(self.include_security_leg) is not bool:
            raise ValueError("include_security_leg must be explicit")

    @property
    def currency(self) -> str:
        return self.bond.currency


@dataclass(frozen=True, slots=True)
class BondRepoCashflow:
    payment_date: date
    flow_type: str
    signed_amount: float
    discount_factor: float
    signed_npv: float
    coupon_rate: float | None
    accrual_start: date | None
    accrual_end: date | None
    fixing_source: str | None


@dataclass(frozen=True, slots=True)
class BondRepoPrice:
    trade_id: str
    currency: str
    asof: date
    maturity_date: date
    cash_notional: float
    cash_leg_npv: float
    security_leg_npv: float
    include_security_leg: bool
    signed_npv: float
    financing_cashflows: tuple[BondRepoCashflow, ...]
    underlying_price: BondPrice
    financing_curve_identity: str
    financing_projection_curve_identity: str | None


__all__ = ["BondRepoContract", "BondRepoPrice", "BondRepoCashflow"]
