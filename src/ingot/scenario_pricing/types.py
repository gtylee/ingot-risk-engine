"""Typed swap path results and contractual/fixing validation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from ingot.conventions.daycounts import year_fraction
from ingot.conventions.indices import resolve_index
from ingot.domain import CashflowSpec
from ingot.scenario_identity import ScenarioIdentity


FixingKey = tuple[str, int, int]
CONTRACTUAL_PERIOD_FORWARD = "contractual-accrual-period-forward"
NAMED_INDEX_FORWARD = "named-index-forward"
MODEL_CONSISTENT_CONDITIONAL = "model-consistent-conditional"
MARKET_SURFACE_DIAGNOSTIC = "market-surface-diagnostic"


@dataclass(frozen=True, slots=True)
class ScenarioTradePathValues:
    """One trade's path values, with the conditional-pricing basis declared."""
    dates: tuple[date, ...]
    marks: np.ndarray
    paid_cashflows: np.ndarray
    trade_id: str
    currency: str
    identity: ScenarioIdentity
    pricing_semantics: str
    model_spec_fingerprint: str

    def __post_init__(self):
        dates = tuple(self.dates)
        currency = self.currency.strip().upper()
        if (not dates or dates[0] != self.identity.clock_reference_date
                or not self.trade_id.strip() or len(currency) != 3
                or not currency.isalpha()
                or self.pricing_semantics not in {
                    MODEL_CONSISTENT_CONDITIONAL, MARKET_SURFACE_DIAGNOSTIC,
                }
                or not self.model_spec_fingerprint):
            raise ValueError("scenario trade values need dates, trade, currency, and path identity")
        shape = (len(dates), len(self.identity.path_ids))
        for name in ("marks", "paid_cashflows"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite [date,path] values")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "currency", currency)

    @property
    def is_model_consistent_conditional(self) -> bool:
        """Whether the value uses the stochastic model rather than a market surface."""
        return self.pricing_semantics == MODEL_CONSISTENT_CONDITIONAL

@dataclass(frozen=True, slots=True)
class SwapPathValues:
    """Ex-dividend swap marks and signed paid amounts in ``[date,path]`` order.

    Rows begin on the scenario reference date; arrays are copied, validated and
    made read-only. The trade ID and full scenario identity bind the result to
    its source path run.
    """
    dates: tuple[date, ...]
    values: np.ndarray                 # [date, path], ex-dividend
    paid_cashflows: np.ndarray         # [date, path], signed at payment dates
    identity: ScenarioIdentity
    trade_id: str
    rate_projection_convention: str | None
    index_period_mismatches: tuple[tuple[FixingKey, date, date], ...]
    paid_coupon_cashflows: tuple[tuple[FixingKey, tuple[float, ...]], ...] = ()
    projection_curve_identity: str | None = None

    def __post_init__(self):
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date or not self.trade_id
                or any(right <= left for left, right in zip(dates, dates[1:]))):
            raise ValueError("swap path result needs a trade ID and grid beginning at the scenario reference date")
        shape = (len(dates), len(self.identity.path_ids))
        values = np.array(self.values, dtype=float, copy=True)
        paid = np.array(self.paid_cashflows, dtype=float, copy=True)
        if values.shape != shape or paid.shape != shape or not np.isfinite(values).all() or not np.isfinite(paid).all():
            raise ValueError("swap values and paid cashflows must be finite [date, path] arrays")
        values.setflags(write=False)
        paid.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "paid_cashflows", paid)
        mismatches = tuple(self.index_period_mismatches)
        if self.rate_projection_convention not in {None, CONTRACTUAL_PERIOD_FORWARD,
                                                   NAMED_INDEX_FORWARD}:
            raise ValueError("unsupported floating-rate projection convention")
        if mismatches and self.rate_projection_convention not in {
                CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD}:
            raise ValueError("irregular index periods require an explicit projection convention")
        if (self.rate_projection_convention == NAMED_INDEX_FORWARD
                and (not isinstance(self.projection_curve_identity, str)
                     or not self.projection_curve_identity)):
            raise ValueError("named-index path results require projection curve identity")
        object.__setattr__(self, "index_period_mismatches", mismatches)
        detail = tuple((tuple(key), tuple(float(x) for x in amounts))
                       for key, amounts in self.paid_coupon_cashflows)
        if len({key for key, _ in detail}) != len(detail) or any(
                len(amounts) != shape[1] or not np.isfinite(amounts).all()
                for _, amounts in detail):
            raise ValueError("paid coupon details require unique IDs and one finite amount per path")
        object.__setattr__(self, "paid_coupon_cashflows", detail)

def _fixing_key(spec: CashflowSpec) -> FixingKey:
    return (spec.trade_id, spec.leg_no, spec.cashflow_no)


def _raw_fixing(value, npath: int, key: FixingKey) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        result = np.full(npath, float(array))
    elif array.shape == (npath,):
        result = np.array(array, dtype=float, copy=True)
    else:
        raise ValueError(f"raw fixing for {key} must be a scalar or one value per path")
    if not np.isfinite(result).all():
        raise ValueError(f"raw fixing for {key} must be finite")
    result.setflags(write=False)
    return result


def _check_specifications(specs: Sequence[CashflowSpec], asof: date,
                          currency: str) -> tuple[CashflowSpec, ...]:
    rows = tuple(specs)
    if not rows:
        raise ValueError("non-empty cashflow specs required")
    if len({row.trade_id for row in rows}) != 1:
        raise ValueError("first scenario pricing slice supports exactly one trade")
    currency = currency.upper()
    if any(row.currency != currency for row in rows):
        raise ValueError(f"cashflow currency must match scenario currency {currency}")
    coupon_ids = [(row.trade_id, row.leg_no, row.cashflow_no) for row in rows]
    if len(coupon_ids) != len(set(coupon_ids)):
        raise ValueError("cashflow identities must be unique within the trade")
    # Valuation is ex-dividend at as-of: cashflows due on or before that date
    # are settled and are not part of either the mark or its future paid ledger.
    active = tuple(row for row in rows if row.pay_date > asof)
    if any(row.pay_date != row.accrual_end for row in active):
        raise ValueError("delayed payment dates are unsupported in the first scenario pricing slice")
    floating = tuple(row for row in active if row.index is not None)
    for row in floating:
        try:
            convention = resolve_index(row.index)
        except ValueError as exc:
            raise ValueError(f"unsupported floating index {row.index!r}") from exc
        if convention.currency != currency:
            raise ValueError(
                f"floating index {row.index} currency must match scenario currency {currency}"
            )
        accrual_day_count = row.coupon_day_count or convention.day_count
        try:
            expected_accrual = year_fraction(
                accrual_day_count, row.accrual_start, row.accrual_end)
        except ValueError as exc:
            raise ValueError(
                f"unsupported coupon day count {accrual_day_count!r} for {row.index}"
            ) from exc
        if abs(row.accrual - expected_accrual) > 1e-10:
            raise ValueError("index/payment accrual mismatch is unsupported in the first slice")
        if row.fixing_date is None or row.fixing_date > row.accrual_start:
            raise ValueError("index fixing must be on or before the accrual start")
    keys = [_fixing_key(row) for row in floating]
    if len(keys) != len(set(keys)):
        raise ValueError("floating coupon fixing identities must be unique")
    return active
