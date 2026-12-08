"""Pure resolved deposit and vanilla swap helper residuals on physical zero nodes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.numerical.backend import NumericalBackend
from ingot.numerical.log_discount import (
    LogDiscountPoint, PhysicalCurveNodes, interpolate_discounts, log_discount_nodes, simple_forward_rates,
)
from ingot.risk_factors.types import RiskFactorKey


@dataclass(frozen=True, slots=True)
class DepositResidual:
    key: RiskFactorKey
    pillar: date
    start: date
    maturity: date
    accrual: float
    start_point: LogDiscountPoint
    end_point: LogDiscountPoint

    def validate(self, geometry: dict[str, PhysicalCurveNodes], asof: date) -> None:
        curve = geometry[self.key.qualifier]
        if (not asof <= self.start < self.maturity <= self.pillar
                or not isfinite(self.accrual) or self.accrual <= 0
                or self.start_point != curve.point(self.start) or self.end_point != curve.point(self.maturity)):
            raise ValueError("deposit residual dates/accrual differ from physical helper geometry")

    def implied(self, logs, ops: NumericalBackend):
        return simple_forward_rates(logs, (self.start_point,), (self.end_point,), (self.accrual,), ops)


@dataclass(frozen=True, slots=True)
class FixedAnnuityRow:
    payment: date
    start: date
    end: date
    nominal: float
    accrual: float
    point: LogDiscountPoint

    def validate(self, curve: PhysicalCurveNodes, asof: date) -> None:
        if (not asof <= self.start < self.end <= self.payment
                or any(not isfinite(v) or v <= 0 for v in (self.nominal, self.accrual))
                or self.point != curve.point(self.payment)):
            raise ValueError("fixed helper coupon differs from its resolved discount geometry")


@dataclass(frozen=True, slots=True)
class FloatParRow:
    coupon: FixedAnnuityRow
    fixing: date
    value_date: date
    maturity: date
    index_accrual: float
    forward_start: LogDiscountPoint
    forward_end: LogDiscountPoint

    def validate(self, discount: PhysicalCurveNodes, projection: PhysicalCurveNodes, asof: date):
        self.coupon.validate(discount, asof)
        if (not asof <= self.fixing <= self.coupon.start
                or not self.fixing <= self.value_date < self.maturity
                or not isfinite(self.index_accrual) or self.index_accrual <= 0
                or self.forward_start != projection.point(self.value_date)
                or self.forward_end != projection.point(self.maturity)):
            raise ValueError("floating helper coupon differs from resolved fixing/projection geometry")


@dataclass(frozen=True, slots=True)
class SwapParResidual:
    key: RiskFactorKey
    pillar: date
    discount_curve_id: str
    index_name: str
    at_par: bool
    fixed: tuple[FixedAnnuityRow, ...]
    floating: tuple[FloatParRow, ...]

    def __post_init__(self):
        object.__setattr__(self, "fixed", tuple(self.fixed))
        object.__setattr__(self, "floating", tuple(self.floating))
        if (not self.fixed or not self.floating or type(self.at_par) is not bool
                or any(not isinstance(row, FixedAnnuityRow) for row in self.fixed)
                or any(not isinstance(row, FloatParRow) for row in self.floating)):
            raise ValueError("swap helper requires actual fixed and floating coupon geometry")

    def validate(self, geometry: dict[str, PhysicalCurveNodes], asof: date) -> None:
        discount = geometry[self.discount_curve_id]
        projection = geometry[self.key.qualifier]
        if discount.currency != projection.currency:
            raise ValueError("swap helper discount and projection currencies differ")
        for row in self.fixed:
            row.validate(discount, asof)
        for row in self.floating:
            row.validate(discount, projection, asof)
        if max((*[r.payment for r in self.fixed], *[r.coupon.payment for r in self.floating],
                *[r.maturity for r in self.floating])) > self.pillar:
            raise ValueError("swap helper geometry exceeds its actual calibration pillar")

    def implied(self, logs, ops: NumericalBackend):
        """Par fixed rate of the actual helper swap, with unit-geared zero-spread float."""
        fixed_dfs = interpolate_discounts(logs, tuple(r.point for r in self.fixed), ops)
        annuity = ops.sum(fixed_dfs * ops.array(tuple(r.nominal * r.accrual for r in self.fixed)))
        ops.validate_positive(annuity)
        floating_dfs = interpolate_discounts(logs, tuple(r.coupon.point for r in self.floating), ops)
        forward = simple_forward_rates(logs, tuple(r.forward_start for r in self.floating),
                                       tuple(r.forward_end for r in self.floating),
                                       tuple(r.index_accrual for r in self.floating), ops)
        present = ops.sum(floating_dfs * forward * ops.array(tuple(
            r.coupon.nominal * r.coupon.accrual for r in self.floating)))
        return ops.stack((ops.array(present / annuity),))


def evaluate_residuals(rows, node_times, zero_rates, quote_rates, *, backend: NumericalBackend):
    """F(z,q)=helper-implied decimal rate minus actual raw quote, both ordered."""
    backend.validate(quote_rates)
    rows = tuple(rows)
    if quote_rates.shape != (len(rows),):
        raise ValueError("quote vector must align with actual calibration helper rows")
    logs = log_discount_nodes(zero_rates, node_times, backend)
    implied = backend.concatenate(tuple(row.implied(logs, backend) for row in rows))
    result = implied - quote_rates
    backend.validate(result)
    return result
