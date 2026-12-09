"""Explicit deterministic mortgage pass-through contracts and prepayment rules.

Rates are decimals. WAC is the borrower's annual nominal weighted-average
coupon, not the investor's annual nominal pass-through coupon. No model
implicitly reads a mortgage rate from the risk-free discount curve.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import expm1, fsum, log1p

from ingot.cashflows.schedules import _calendar, _convention
from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.products.principal_schedule import PrincipalSchedule


def _cpr(value: float, name: str) -> None:
    _finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between zero and one")


def _period_probability(cpr: float, months: int) -> float:
    """Convert annual CPR to conditional principal prepayment in a period."""
    if cpr == 1.0:
        return 1.0
    return -expm1((months / 12.0) * log1p(-cpr))


@dataclass(frozen=True, slots=True)
class MbsConstantCPR:
    """Fixed annual CPR, compounded over the configured payment frequency."""

    annual_cpr: float

    def __post_init__(self) -> None:
        _cpr(self.annual_cpr, "annual CPR")

    def period_probability(self, wac: float, age_months: int, period_months: int) -> float:
        return _period_probability(self.annual_cpr, period_months)


@dataclass(frozen=True, slots=True)
class MbsPSA:
    """PSA ramp: 1.0 means 100% PSA, reaching 6% CPR in elapsed month 30.

    For a multi-month payment period multiply the individual monthly
    survival fractions, rather than applying the end-month CPR throughout.
    """

    multiplier: float = 1.0

    def __post_init__(self) -> None:
        _finite(self.multiplier, "PSA multiplier")
        if not 0.0 <= self.multiplier <= 1.0 / 0.06:
            raise ValueError("PSA multiplier must produce annual CPR between zero and one")

    def period_probability(self, wac: float, age_months: int, period_months: int) -> float:
        logs = []
        for month in range(1, period_months + 1):
            cpr = min(1.0, self.multiplier * min(age_months + month, 30) * .002)
            if cpr == 1.0:
                return 1.0
            logs.append(log1p(-cpr) / 12.0)
        return -expm1(fsum(logs))


@dataclass(frozen=True, slots=True)
class MbsRefinancingCPR:
    """Simple bounded deterministic incentive: base + slope * max(WAC-rate,0).

    The refinancing rate is a caller-provided annual mortgage rate, separate
    from the discount curve. The slope is CPR decimal per unit rate decimal.
    This is a transparent scenario assumption, not a fitted borrower model.
    """

    mortgage_rate: float
    base_cpr: float
    incentive_sensitivity: float
    min_cpr: float
    max_cpr: float

    def __post_init__(self) -> None:
        _finite(self.mortgage_rate, "explicit refinancing mortgage rate")
        _finite(self.incentive_sensitivity, "refinancing sensitivity")
        if self.incentive_sensitivity < 0.0:
            raise ValueError("refinancing sensitivity must be nonnegative")
        for name in ("base_cpr", "min_cpr", "max_cpr"):
            _cpr(getattr(self, name), name)
        if not self.min_cpr <= self.base_cpr <= self.max_cpr:
            raise ValueError("refinancing CPR bounds must contain base CPR")

    def period_probability(self, wac: float, age_months: int, period_months: int) -> float:
        # Avoid 0 * infinity when extreme but finite source rates differ.
        if self.incentive_sensitivity == 0.0 or wac <= self.mortgage_rate:
            cpr = self.base_cpr
        else:
            incentive = wac - self.mortgage_rate
            cpr = max(self.min_cpr, min(self.max_cpr,
                      self.base_cpr + self.incentive_sensitivity * incentive))
        return _period_probability(cpr, period_months)


MbsPrepaymentRule = MbsConstantCPR | MbsPSA | MbsRefinancingCPR


@dataclass(frozen=True, slots=True)
class MbsPoolContract:
    """A homogeneous surviving-loan pool observed at a completed accrual boundary.

    Balance date must equal market asof; no already-earned unpaid remittance
    or secondary-market settlement is inferred. Each period is a whole
    number of months and annual nominal rates are prorated by months/12.

    With no contractual payment input, recalculate the surviving pool's
    level amortisation (proportional surviving loans, unchanged term/WAC).
    An explicit contractual_payment instead keeps that aggregate borrower
    payment fixed until retirement; a final balloon requires explicit consent.
    """

    trade_id: str
    security_id: str
    currency: str
    balance_date: date
    outstanding_face: float
    holdings: float
    age_months: int
    remaining_periods: int
    period_months: int
    annual_wac: float
    annual_pass_through_rate: float
    payment_calendar: str
    payment_convention: str
    payment_delay_days: int
    end_of_month: bool
    discount_curve_id: str
    prepayment: MbsPrepaymentRule
    contractual_payment: float | None = None
    allow_final_balloon: bool = False

    def __post_init__(self) -> None:
        for name in ("trade_id", "security_id", "discount_curve_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "currency", _currency(self.currency, "MBS currency"))
        _date(self.balance_date, "pool balance date")
        _positive(self.outstanding_face, "pool outstanding face")
        _finite(self.holdings, "holdings")
        for name, minimum in (("age_months", 0), ("remaining_periods", 1),
                              ("payment_delay_days", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer at least {minimum}")
        if type(self.period_months) is not int or self.period_months not in (1, 2, 3, 4, 6, 12):
            raise ValueError("period_months must be a whole-month divisor of twelve")
        _finite(self.annual_wac, "annual WAC")
        _finite(self.annual_pass_through_rate, "annual pass-through rate")
        if self.periodic_wac <= -1.0:
            raise ValueError("periodic WAC must exceed minus one")
        if self.annual_pass_through_rate > self.annual_wac:
            raise ValueError("pass-through coupon cannot exceed borrower WAC")
        _calendar(self.payment_calendar)
        _convention(self.payment_convention)
        if type(self.end_of_month) is not bool or type(self.allow_final_balloon) is not bool:
            raise ValueError("end-of-month and final-balloon choices must be bool")
        if not isinstance(self.prepayment, (MbsConstantCPR, MbsPSA, MbsRefinancingCPR)):
            raise TypeError("explicit supported prepayment assumption is required")
        if self.contractual_payment is not None:
            _positive(self.contractual_payment, "contractual borrower payment")
        elif self.allow_final_balloon:
            raise ValueError("balloon permission only applies to fixed contractual payments")

    @property
    def periodic_wac(self) -> float:
        return self.annual_wac * (self.period_months / 12.0)

    @property
    def periodic_pass_through_rate(self) -> float:
        return self.annual_pass_through_rate * (self.period_months / 12.0)


@dataclass(frozen=True, slots=True)
class MbsPeriodCashflow:
    """One projected period at original pool scale, with holding-signed PV."""

    period_number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    opening_face: float
    borrower_interest: float
    borrower_scheduled_payment: float
    scheduled_principal: float
    prepaid_principal: float
    balloon_principal: float
    rounding_principal: float
    closing_face: float
    period_prepayment_probability: float
    pass_through_interest: float
    servicing_interest: float
    principal_payment: float
    discount_factor: float
    signed_amount: float
    signed_npv: float


@dataclass(frozen=True, slots=True)
class MbsPrice:
    """Deterministic projected cashflows; per-100 is on observed pool face."""

    trade_id: str
    security_id: str
    currency: str
    asof: date
    final_payment_date: date
    signed_npv: float
    price_per100: float
    signed_principal: float
    signed_interest: float
    weighted_average_life_years: float
    discount_curve_identity: str
    discount_spread: float
    principal_schedule: PrincipalSchedule
    cashflows: tuple[MbsPeriodCashflow, ...]
    prepayment: MbsPrepaymentRule


__all__ = ["MbsPoolContract", "MbsConstantCPR", "MbsPSA", "MbsRefinancingCPR",
           "MbsPeriodCashflow", "MbsPrice"]
