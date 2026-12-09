"""Immutable terms and result contracts for dated cash bonds.

Holdings scale monetary cashflows; per-100 quotations remain instrument-level
prices. Reference, income and default-curve identities are explicit, not
inferred from a security identifier or its currency.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.cashflows.schedules import ScheduleTerms, _calendar, _convention, _ql_date, _pydate
from ingot.conventions.indices import resolve_index
from ingot.credit.curves import HazardRateNodes, SurvivalProbabilityNodes
from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.products.principal_schedule import PrincipalSchedule, same_face


@dataclass(frozen=True, slots=True)
class BondRateStep:
    """A coupon rate (fixed leg) or spread (floating leg) from an accrual start."""

    effective_date: date
    value: float

    def __post_init__(self) -> None:
        _date(self.effective_date, "rate step effective date")
        _finite(self.value, "coupon rate or spread")


@dataclass(frozen=True, slots=True)
class BondCouponLeg:
    """Sequential coupon segment with optional explicit dated rate changes.

    The schedule notional is its opening face; subsequent coupons use the
    principal ledger. Dates for steps must coincide with adjusted accrual
    starts, rather than silently splitting a coupon period.
    """

    terms: ScheduleTerms
    rate_steps: tuple[BondRateStep, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.terms, ScheduleTerms):
            raise TypeError("bond coupon leg requires ScheduleTerms")
        if self.terms.index_override is not None:
            raise UnsupportedAnalyticsError("cash bond coupons do not yet support configured index conventions")
        rows = tuple(self.rate_steps)
        if any(not isinstance(row, BondRateStep) for row in rows):
            raise TypeError("bond rate steps require BondRateStep")
        if any(right.effective_date <= left.effective_date
               for left, right in zip(rows, rows[1:])):
            raise ValueError("bond rate steps must be strictly ordered")
        object.__setattr__(self, "rate_steps", rows)


@dataclass(frozen=True, slots=True)
class BondExCouponTerms:
    """Explicit cash-bond ex-coupon window, counted back from payment date."""

    period: str
    calendar: str
    convention: str
    end_of_month: bool = False

    def __post_init__(self) -> None:
        try:
            period = ql.Period(self.period)
            if period.length() <= 0:
                raise ValueError
        except (TypeError, RuntimeError, ValueError) as exc:
            raise ValueError("ex-coupon period must be positive") from exc
        _calendar(self.calendar)
        _convention(self.convention)
        if type(self.end_of_month) is not bool:
            raise ValueError("ex-coupon end-of-month must be explicit")

    def date_for_payment(self, payment: date) -> date:
        return _pydate(_calendar(self.calendar).advance(
            _ql_date(payment), -ql.Period(self.period), _convention(self.convention),
            self.end_of_month))


@dataclass(frozen=True, slots=True)
class BondContract:
    """Cash bond with one face balance and sequential fixed/floating coupons.

    ``coupon_terms`` denotes a single ordinary leg; ``coupon_legs`` represents
    dated steps or successive segments. Supply at most one of the two.
    An explicit principal ledger controls amortising face and repayments;
    otherwise face is fully redeemed at the final coupon payment (or the
    adjusted zero-coupon maturity). No issuance cashflow or embedded option.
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
    coupon_legs: tuple[BondCouponLeg, ...] = ()
    principal_schedule: PrincipalSchedule | None = None
    ex_coupon_terms: BondExCouponTerms | None = None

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
        legs = tuple(self.coupon_legs)
        if any(not isinstance(leg, BondCouponLeg) for leg in legs):
            raise TypeError("bond coupon_legs must contain BondCouponLeg")
        if self.coupon_terms is not None and legs:
            raise ValueError("choose coupon_terms or coupon_legs, not both")
        object.__setattr__(self, "coupon_legs", legs)
        if self.principal_schedule is not None:
            if not isinstance(self.principal_schedule, PrincipalSchedule):
                raise TypeError("bond principal schedule must be PrincipalSchedule")
            if not same_face(self.principal_schedule.initial_balance, self.face_amount):
                raise ValueError("principal initial balance must match bond face")
            if self.redemption_per100 != 100.0:
                raise ValueError("explicit principal schedule owns each redemption price")
        if self.ex_coupon_terms is not None:
            if not isinstance(self.ex_coupon_terms, BondExCouponTerms):
                raise TypeError("bond ex-coupon terms must be BondExCouponTerms")
            if self.credit_curve_id is not None:
                raise ValueError("ex-coupon risky bond pricing is not supported")
        resolved = self.resolved_coupon_legs
        if not resolved and self.ex_coupon_terms is not None:
            raise ValueError("ex-coupon terms require coupons")
        for previous, following in zip(resolved, resolved[1:]):
            if previous.terms.end != following.terms.start:
                raise ValueError("bond coupon legs must be contiguous and ordered")
        if resolved and (resolved[0].terms.start < self.issue_date
                         or resolved[-1].terms.end != self.maturity_date):
            raise ValueError("bond coupon legs must span the contractual maturity")
        for leg in resolved:
            terms = leg.terms
            if (terms.payer or terms.notional_initial_exchange
                    or terms.notional_final_exchange or terms.notional_payment_lag):
                raise ValueError("bond requires receiver coupons with no leg principal exchanges")
            if self.principal_schedule is None and not same_face(terms.notional, self.face_amount):
                raise ValueError("bond without explicit repayments requires constant-face coupons")
            if terms.fixed_rate is not None and terms.spread != 0.0:
                raise ValueError("fixed bond coupons cannot carry a floating spread")
            if terms.index_name is not None:
                index = resolve_index(terms.index_name)
                if index.currency != self.currency:
                    raise ValueError("bond coupon index currency differs from bond currency")
                if index.overnight and self.ex_coupon_terms is not None:
                    raise ValueError("overnight ex-coupon bond pricing is not supported")

    @property
    def resolved_coupon_legs(self) -> tuple[BondCouponLeg, ...]:
        return self.coupon_legs if self.coupon_terms is None else (BondCouponLeg(self.coupon_terms),)

    @property
    def floating_indices(self) -> tuple[str, ...]:
        """Ordered unique floating indexes requiring explicit projection roles."""
        return tuple(dict.fromkeys(leg.terms.index_name for leg in self.resolved_coupon_legs
                                   if leg.terms.index_name is not None))

    @property
    def has_extended_cashflows(self) -> bool:
        """Specialised constant-face engines must reject these new terms."""
        return bool(self.coupon_legs or self.principal_schedule is not None
                    or self.ex_coupon_terms is not None)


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
    ex_coupon_date: date | None = None
    excluded_ex_coupon_at_asof: bool = False
    excluded_ex_coupon_at_settlement: bool = False


@dataclass(frozen=True, slots=True)
class BondPrice:
    """Currency amounts and per-100 quotations on face outstanding at settlement."""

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
    outstanding_face_at_settlement: float
    projection_curve_identities: tuple[tuple[str, str], ...]


__all__ = ["BondContract", "BondCouponLeg", "BondRateStep", "BondExCouponTerms",
           "BondCreditTerms", "BondCashflowValue", "BondPrice"]
