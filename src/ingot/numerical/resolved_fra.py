"""Authenticated deterministic FRA plan and shared float64 pricing graph."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite

from ingot.domain.fra import AdvanceFraContract
from ingot.domain.valuation_ir import ValuationIR
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.curve_contracts import validate_physical_curve_axis
from ingot.numerical.log_discount import (
    LogDiscountPoint, PhysicalCurveNodes, interpolate_discounts,
    log_discount_nodes, simple_forward_rates,
)
from ingot.products.fra import fra_payoff


@dataclass(frozen=True, slots=True)
class ResolvedFraNpv:
    """One future advance FRA; source dates and role-specific points are frozen."""

    selection: ValuationIR
    contract: AdvanceFraContract
    node_times: tuple[float, ...]
    zero_rates: tuple[float, ...]
    physical_curves: tuple[PhysicalCurveNodes, ...]
    fixing_date: date
    adjusted_end: date
    accrual: float
    discount_point: LogDiscountPoint
    forward_start: LogDiscountPoint
    forward_end: LogDiscountPoint

    def __post_init__(self) -> None:
        c = self.contract
        if (not isinstance(self.selection, ValuationIR) or not isinstance(c, AdvanceFraContract)
                or self.selection.valuation_currency != c.currency
                or type(self.fixing_date) is not date or type(self.adjusted_end) is not date
                or not self.selection.asof < self.fixing_date <= c.start < self.adjusted_end
                or not isfinite(self.accrual) or self.accrual <= 0):
            raise ValueError("resolved FRA must be a future advance-settled index period")
        geometry = validate_physical_curve_axis(
            self.selection, tuple(self.physical_curves), tuple(self.node_times), tuple(self.zero_rates))
        object.__setattr__(self, "physical_curves", tuple(self.physical_curves))
        object.__setattr__(self, "node_times", tuple(self.node_times))
        object.__setattr__(self, "zero_rates", tuple(self.zero_rates))
        roles = {(b.currency, b.role, b.index): geometry[b.curve_id] for b in self.selection.curve_bindings}
        if set(roles) != {(c.currency, "discount", None), (c.currency, "projection", c.index)}:
            raise ValueError("FRA must bind its discount and exact named projection roles")
        discount = roles[c.currency, "discount", None]
        forward = roles[c.currency, "projection", c.index]
        if (self.discount_point != discount.point(c.start)
                or self.forward_start != forward.point(c.start)
                or self.forward_end != forward.point(self.adjusted_end)):
            raise ValueError("FRA date and physical interpolation geometry differ")

    @property
    def identity(self) -> str:
        return sha256(repr(self).encode()).hexdigest()

    @property
    def risk_axis(self):
        return self.selection.risk_axis

    @property
    def factor_values(self) -> tuple[float, ...]:
        return self.zero_rates


def evaluate_fra_npv(plan: ResolvedFraNpv, *, backend: NumericalBackend, factor_values=None):
    """One scalar graph shared by NumPy and Torch. No QuantLib inside the graph."""
    if not isinstance(plan, ResolvedFraNpv):
        raise TypeError("typed resolved FRA plan required")
    values = backend.array(plan.factor_values) if factor_values is None else factor_values
    log_nodes = log_discount_nodes(values, plan.node_times, backend)
    forward = simple_forward_rates(log_nodes, (plan.forward_start,), (plan.forward_end,),
                                   (plan.accrual,), backend)
    denominator = 1.0 + forward * plan.accrual
    backend.validate_positive(denominator)
    c = plan.contract
    amount = fra_payoff(c.notional, c.strike, forward, plan.accrual, denominator, long=c.long)
    discount = interpolate_discounts(log_nodes, (plan.discount_point,), backend)
    return backend.sum(amount * discount)
