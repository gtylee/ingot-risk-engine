"""Explicit face-balance ledger shared by dated principal-paying products.

An effective date changes the balance used for subsequent coupon accrual.
A payment date changes the outstanding face used for settlement quotations.
Keeping the two clocks distinct also represents payment lag without treating a
principal cash payment as new interest. No amortisation algorithm or market
convention is inferred; callers supply the contractual reductions.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from math import fsum, ulp

from ingot.domain.validation import _date, _positive


def same_face(left: float, right: float) -> bool:
    """Allow only floating-point representation error in balance conservation."""
    return abs(left - right) <= 8.0 * max(ulp(left), ulp(right))


@dataclass(frozen=True, slots=True)
class PrincipalRepayment:
    """Reduce face by amount and pay that amount times redemption_per100/100."""

    effective_date: date
    payment_date: date
    amount: float
    redemption_per100: float = 100.0

    def __post_init__(self) -> None:
        _date(self.effective_date, "principal effective date")
        _date(self.payment_date, "principal payment date")
        _positive(self.amount, "principal reduction")
        _positive(self.redemption_per100, "principal redemption per 100")
        object.__setattr__(self, "amount", float(self.amount))
        object.__setattr__(self, "redemption_per100", float(self.redemption_per100))
        _positive(self.cash_amount, "principal cash payment")

    @property
    def cash_amount(self) -> float:
        return self.amount * (self.redemption_per100 / 100.0)


@dataclass(frozen=True, slots=True)
class PrincipalSchedule:
    """Strictly decreasing, fully repaid face, with ordered dates on both clocks."""

    initial_balance: float
    repayments: tuple[PrincipalRepayment, ...]
    _effective_dates: tuple[date, ...] = field(init=False, repr=False)
    _payment_dates: tuple[date, ...] = field(init=False, repr=False)
    _balances: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _positive(self.initial_balance, "initial principal")
        face = float(self.initial_balance)
        rows = tuple(self.repayments)
        if not rows or any(not isinstance(row, PrincipalRepayment) for row in rows):
            raise ValueError("principal schedule requires explicit PrincipalRepayment entries")
        effective = tuple(row.effective_date for row in rows)
        payments = tuple(row.payment_date for row in rows)
        for dates in (effective, payments):
            if any(right <= left for left, right in zip(dates, dates[1:])):
                raise ValueError("principal effective and payment dates must each be strictly increasing")
        reductions = tuple(-row.amount for row in rows)
        # Prefix balances are resolved once with accurate summation and reused
        # by every coupon, settlement and subsequent pricing calculation.
        try:
            balances = tuple(fsum((face, *reductions[:i])) for i in range(len(rows) + 1))
            total = fsum(row.amount for row in rows)
        except OverflowError as exc:
            raise ValueError("principal repayments exceed finite face") from exc
        if (any(value <= 0.0 for value in balances[:-1])
                or any(right >= left for left, right in zip(balances[:-2], balances[1:-1]))
                or not same_face(total, face)):
            raise ValueError("principal repayments must conserve and fully retire initial face")
        object.__setattr__(self, "initial_balance", face)
        object.__setattr__(self, "repayments", rows)
        object.__setattr__(self, "_effective_dates", effective)
        object.__setattr__(self, "_payment_dates", payments)
        object.__setattr__(self, "_balances", (*balances[:-1], 0.0))

    def coupon_balance(self, accrual_start: date) -> float:
        """Face after all reductions effective on/before an accrual start."""
        _date(accrual_start, "coupon accrual start")
        return self._balances[bisect_right(self._effective_dates, accrual_start)]

    def outstanding_balance(self, settlement: date) -> float:
        """Face after all principal cash payments on/before settlement."""
        _date(settlement, "principal settlement date")
        return self._balances[bisect_right(self._payment_dates, settlement)]
