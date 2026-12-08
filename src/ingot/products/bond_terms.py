"""Immutable terms and result contracts for constant-face cash bonds.

Holdings scale monetary cashflows; per-100 quotations remain instrument-level
prices. Reference, income and default-curve identities are explicit, not
inferred from a security identifier or its currency.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.cashflows.schedules import ScheduleTerms, _calendar, _convention
from ingot.conventions.indices import resolve_index
from ingot.credit.curves import HazardRateNodes, SurvivalProbabilityNodes
from ingot.domain.validation import _currency, _date, _finite, _positive, _text


@dataclass(frozen=True, slots=True)
class BondContract:
    """One bullet bond, with a constant face and zero or one coupon leg.

    ``maturity_date`` is the unadjusted contractual end. Coupon bonds redeem
    on the final coupon payment date; zero-coupon bonds use the explicit
    redemption convention. No amortisation, ex-coupon period, embedded option
    or principal issuance cashflow is implied by this contract.
    """

    trade_id: str
    security_id: str
    currency: str
    issue_date: date
    maturity_date: date
    settlement_days: int
    settlement_calendar: str
    face_amount: float
    holdings: float
    reference_curve_id: str
    coupon_terms: ScheduleTerms | None = None
    redemption_per100: float = 100.0
    redemption_convention: str = "Following"
    income_curve_id: str | None = None
    credit_curve_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("trade_id", "security_id", "reference_curve_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "currency", _currency(self.currency, "bond currency"))
        for name in ("income_curve_id", "credit_curve_id"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _text(getattr(self, name), name))
        _date(self.issue_date, "issue_date")
        _date(self.maturity_date, "maturity_date")
        if self.issue_date >= self.maturity_date:
            raise ValueError("bond maturity must follow issue date")
        if type(self.settlement_days) is not int or self.settlement_days < 0:
            raise ValueError("bond settlement days must be nonnegative business days")
        _calendar(self.settlement_calendar)
        _convention(self.redemption_convention)
        _positive(self.face_amount, "face_amount")
        _positive(self.redemption_per100, "redemption_per100")
        _finite(self.holdings, "holdings")
        terms = self.coupon_terms
        if terms is not None:
            if not isinstance(terms, ScheduleTerms):
                raise TypeError("bond coupon terms must be ScheduleTerms")
            if (terms.start < self.issue_date or terms.end != self.maturity_date
                    or terms.notional != self.face_amount or terms.payer
                    or terms.notional_initial_exchange or terms.notional_final_exchange
                    or terms.notional_payment_lag):
                raise ValueError("bond requires one constant-face receiver leg with no principal exchanges")
            if terms.fixed_rate is not None and terms.spread != 0.0:
                raise ValueError("fixed bond coupons cannot carry a floating spread")
            if terms.index_name is not None and resolve_index(terms.index_name).currency != self.currency:
                raise ValueError("bond coupon index currency differs from bond currency")


@dataclass(frozen=True, slots=True)
class BondCreditTerms:
    """Resolved credit curve and recovery for the selected bond credit role."""

    credit_curve_id: str
    survival_curve: HazardRateNodes | SurvivalProbabilityNodes
    recovery_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "credit_curve_id", _text(self.credit_curve_id, "credit_curve_id"))
        if not isinstance(self.survival_curve, (HazardRateNodes, SurvivalProbabilityNodes)):
            raise TypeError("bond credit requires validated dated survival or hazard nodes")
        if self.survival_curve.obligor != self.credit_curve_id:
            raise ValueError("bond credit curve identity differs from supplied survival nodes")
        _finite(self.recovery_rate, "recovery_rate")
        if not 0 <= self.recovery_rate <= 1:
            raise ValueError("recovery rate must lie between zero and one")


@dataclass(frozen=True, slots=True)
class BondCashflowValue:
    """One contractual payment or expected recovery, signed by holdings."""

    payment_date: date
    flow_type: str
    signed_amount: float
    signed_npv: float
    discount_factor: float
    survival_probability: float | None
    before_settlement: bool
    accrual_start: date | None = None
    accrual_end: date | None = None
    coupon_rate: float | None = None
    fixing_date: date | None = None
    fixing_value: float | None = None
    fixing_source: str | None = None


@dataclass(frozen=True, slots=True)
class BondPrice:
    """Currency monetary values and holding-independent per-100 quotations."""

    trade_id: str
    security_id: str
    currency: str
    asof: date
    settlement_date: date
    maturity_date: date
    signed_npv: float
    signed_settlement_value: float
    signed_accrued_amount: float
    dirty_price_per100: float
    clean_price_per100: float
    accrued_per100: float
    signed_recovery_npv: float
    cashflows: tuple[BondCashflowValue, ...]
    reference_curve_identity: str
    income_curve_identity: str
    projection_curve_identity: str | None
    credit_curve_id: str | None
    credit_curve_provenance: str | None
    security_spread: float


__all__ = ["BondContract", "BondCreditTerms", "BondCashflowValue", "BondPrice"]
