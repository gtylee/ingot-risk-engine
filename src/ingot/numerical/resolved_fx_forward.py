"""Deliverable FX forward graph with a single explicitly oriented spot leaf."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256

from ingot.domain.trades import FXForward
from ingot.domain.valuation_ir import ValuationIR
from ingot.market.fx_spot import FxSpotQuote
from ingot.numerical.backend import NumericalBackend
from ingot.products.fx_forward import deliverable_fx_forward_value
from ingot.numerical.curve_contracts import validate_physical_curve_axis
from ingot.numerical.log_discount import (
    LogDiscountPoint, PhysicalCurveNodes, interpolate_discounts, log_discount_nodes,
)


@dataclass(frozen=True, slots=True)
class ResolvedFxForwardNpv:
    """Future deliverable exchange, explicit delivery date and pair-local NPV."""

    selection: ValuationIR
    trade: FXForward
    settlement_date: date
    spot: FxSpotQuote
    node_times: tuple[float, ...]
    zero_rates: tuple[float, ...]
    physical_curves: tuple[PhysicalCurveNodes, ...]
    bought_discount: LogDiscountPoint
    sold_discount: LogDiscountPoint

    def __post_init__(self) -> None:
        if (not isinstance(self.selection, ValuationIR) or not isinstance(self.trade, FXForward)
                or not isinstance(self.spot, FxSpotQuote)):
            raise TypeError("FX forward requires typed trade and spot quote")
        currencies = {self.trade.bought_currency, self.trade.sold_currency}
        if (self.selection.valuation_currency not in currencies
                or {self.spot.base_currency, self.spot.quote_currency} != currencies
                or self.spot.asof != self.selection.asof
                or type(self.settlement_date) is not date
                or min(self.settlement_date, self.trade.maturity) <= self.selection.asof):
            raise ValueError("FX forward requires future pair-local delivery and spot")
        geometry = validate_physical_curve_axis(
            self.selection, tuple(self.physical_curves), tuple(self.node_times), tuple(self.zero_rates),
            extra_factor_count=1)
        object.__setattr__(self, "physical_curves", tuple(self.physical_curves))
        object.__setattr__(self, "node_times", tuple(self.node_times))
        object.__setattr__(self, "zero_rates", tuple(self.zero_rates))
        if self.selection.risk_axis.definitions[-1] != self.spot.definition:
            raise ValueError("physical FX spot axis differs from the explicit source quote orientation")
        roles = {(b.currency, b.role, b.index): geometry[b.curve_id] for b in self.selection.curve_bindings}
        if set(roles) != {(ccy, "discount", None) for ccy in currencies}:
            raise ValueError("FX forward must bind both currency discount roles")
        if (self.bought_discount != roles[self.trade.bought_currency, "discount", None].point(self.settlement_date)
                or self.sold_discount != roles[self.trade.sold_currency, "discount", None].point(self.settlement_date)):
            raise ValueError("FX settlement date and discount interpolation geometry differ")

    @property
    def identity(self) -> str:
        return sha256(repr(self).encode()).hexdigest()

    @property
    def risk_axis(self):
        return self.selection.risk_axis

    @property
    def factor_values(self) -> tuple[float, ...]:
        return (*self.zero_rates, self.spot.rate)


def evaluate_fx_forward_npv(plan: ResolvedFxForwardNpv, *, backend: NumericalBackend, factor_values=None):
    """Discount local legs independently and convert each into reporting currency."""
    if not isinstance(plan, ResolvedFxForwardNpv):
        raise TypeError("typed resolved FX forward plan required")
    values = backend.array(plan.factor_values) if factor_values is None else factor_values
    backend.validate(values)
    n = len(plan.zero_rates)
    if values.shape != (n + 1,):
        raise ValueError("FX values must align with physical rate nodes and one spot quote")
    log_nodes = log_discount_nodes(values[:n], plan.node_times, backend)
    raw_spot = backend.gather(values, (n,))
    backend.validate_positive(raw_spot)
    # Convert the non-reporting leg directly using the raw quote or its
    # reciprocal, preserving its orientation without a double inversion.
    trade = plan.trade
    reporting = plan.selection.valuation_currency
    conversion = raw_spot if reporting == plan.spot.quote_currency else 1.0 / raw_spot
    backend.validate_positive(conversion)
    bought = interpolate_discounts(log_nodes, (plan.bought_discount,), backend)
    sold = interpolate_discounts(log_nodes, (plan.sold_discount,), backend)
    bought_fx, sold_fx = ((1.0, conversion) if reporting == trade.bought_currency
                          else (conversion, 1.0))
    return backend.sum(deliverable_fx_forward_value(
        trade.bought_amount, bought, bought_fx, trade.sold_amount, sold, sold_fx))
