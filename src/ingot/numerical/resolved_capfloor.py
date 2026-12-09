"""Pure immutable cap/floor plan and common float64 optionlet graph."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite, sqrt

from ingot.domain.trades import CapFloorTrade
from ingot.domain.valuation_ir import ValuationIR
from ingot.market.optionlet_vol_quote import FlatOptionletVolQuote
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.curve_contracts import validate_physical_curve_axis
from ingot.numerical.log_discount import (
    ASOF_POINT, LogDiscountPoint, PhysicalCurveNodes, interpolate_discounts,
    log_discount_nodes, simple_forward_rates,
)
from ingot.products.black_option import black_graph_value
from ingot.products.normal_option import bachelier_graph_value


@dataclass(frozen=True, slots=True)
class ResolvedOptionlet:
    """Frozen dates, coupon accrual and either historical fixing or forecast geometry."""

    number: int
    payment: date
    coupon_start: date
    coupon_end: date
    fixing: date
    coupon_accrual: float
    discount: LogDiscountPoint
    observed_fixing: float | None = None
    forward_start: LogDiscountPoint = ASOF_POINT
    forward_end: LogDiscountPoint = ASOF_POINT
    index_value_date: date | None = None
    index_maturity_date: date | None = None
    index_accrual: float = 1.0
    expiry_time: float = 0.0

    def __post_init__(self) -> None:
        if (type(self.number) is not int or self.number < 1
                or any(type(d) is not date for d in (self.payment, self.coupon_start, self.coupon_end, self.fixing))
                or not self.fixing <= self.coupon_start < self.coupon_end <= self.payment
                or not isfinite(self.coupon_accrual) or self.coupon_accrual <= 0
                or any(not isinstance(p, LogDiscountPoint) for p in (self.discount, self.forward_start, self.forward_end))):
            raise ValueError("invalid resolved optionlet coupon geometry")
        if self.observed_fixing is not None:
            if (not isfinite(self.observed_fixing) or self.expiry_time != 0.0
                    or self.index_value_date is not None or self.index_maturity_date is not None
                    or self.index_accrual != 1.0 or self.forward_start != ASOF_POINT
                    or self.forward_end != ASOF_POINT):
                raise ValueError("historical optionlet cannot retain forecast geometry or volatility time")
        elif (not isfinite(self.expiry_time) or self.expiry_time <= 0
              or not isfinite(self.index_accrual) or self.index_accrual <= 0
              or type(self.index_value_date) is not date or type(self.index_maturity_date) is not date
              or not self.fixing <= self.index_value_date < self.index_maturity_date):
            raise ValueError("future optionlet requires complete index forecast geometry and expiry")


@dataclass(frozen=True, slots=True)
class ResolvedCapFloorNpv:
    """One cap/floor with explicit flat volatility and named curve roles."""

    selection: ValuationIR
    trade: CapFloorTrade
    quote: FlatOptionletVolQuote
    at_par: bool
    node_times: tuple[float, ...]
    zero_rates: tuple[float, ...]
    physical_curves: tuple[PhysicalCurveNodes, ...]
    optionlets: tuple[ResolvedOptionlet, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.selection, ValuationIR) or not isinstance(self.trade, CapFloorTrade)
                or not isinstance(self.quote, FlatOptionletVolQuote) or type(self.at_par) is not bool
                or self.selection.valuation_currency != self.trade.currency
                or self.quote.index != self.trade.index or self.quote.asof != self.selection.asof):
            raise ValueError("cap/floor plan requires trade-currency NPV and one same-asof named-index vol")
        geometry = validate_physical_curve_axis(
            self.selection, tuple(self.physical_curves), tuple(self.node_times), tuple(self.zero_rates),
            extra_factor_count=1)
        for name in ("physical_curves", "node_times", "zero_rates", "optionlets"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.optionlets or any(not isinstance(row, ResolvedOptionlet) for row in self.optionlets):
            raise ValueError("cap/floor requires live payable optionlets")
        if self.selection.risk_axis.definitions[-1] != self.quote.definition:
            raise ValueError("cap/floor volatility factor identity differs from explicit source quote")
        c = self.trade.currency
        roles = {(b.currency, b.role, b.index): geometry[b.curve_id] for b in self.selection.curve_bindings}
        if set(roles) != {(c, "discount", None), (c, "projection", self.quote.index)}:
            raise ValueError("cap/floor requires its discount and exact named-index projection roles")
        discount, forward = roles[c, "discount", None], roles[c, "projection", self.quote.index]
        if any(b.number <= a.number for a,b in zip(self.optionlets, self.optionlets[1:])):
            raise ValueError("optionlet numbers must be unique and ordered")
        for row in self.optionlets:
            if row.payment <= self.selection.asof or row.discount != discount.point(row.payment):
                raise ValueError("optionlet payment differs from live discount geometry")
            if row.observed_fixing is not None:
                if row.fixing > self.selection.asof:
                    raise ValueError("future optionlet cannot consume a historical fixing")
            elif (row.fixing <= self.selection.asof or row.expiry_time != self.quote.time(row.fixing)
                  or row.forward_start != forward.point(row.index_value_date)
                  or row.forward_end != forward.point(row.index_maturity_date)):
                raise ValueError("optionlet projection dates or volatility clock differ from bound source")
        if (self.quote.model == "shifted_lognormal"
                and self.effective_strike + self.quote.displacement <= 0
                and any(row.observed_fixing is None for row in self.optionlets)):
            raise ValueError("shifted Black requires strictly positive shifted strike")

    @property
    def effective_strike(self) -> float:
        return (self.trade.strike - self.trade.spread) / self.trade.gearing

    @property
    def call(self) -> bool:
        return (self.trade.option_type == "cap") == (self.trade.gearing > 0)

    @property
    def identity(self) -> str:
        return sha256(repr(self).encode()).hexdigest()

    @property
    def risk_axis(self):
        return self.selection.risk_axis

    @property
    def factor_values(self) -> tuple[float, ...]:
        return (*self.zero_rates, self.quote.volatility)


def evaluate_capfloor_npv(plan: ResolvedCapFloorNpv, *, backend: NumericalBackend, factor_values=None):
    """Price known and smooth future optionlets with one common graph."""
    if not isinstance(plan, ResolvedCapFloorNpv):
        raise TypeError("typed resolved cap/floor plan required")
    values = backend.array(plan.factor_values) if factor_values is None else factor_values
    backend.validate(values)
    n = len(plan.zero_rates)
    if values.shape != (n + 1,):
        raise ValueError("optionlet values must align with zero nodes and one flat vol")
    logs = log_discount_nodes(values[:n], plan.node_times, backend)
    vol = backend.gather(values, (n,))
    backend.validate_positive(vol)
    trade = plan.trade
    future = tuple(row for row in plan.optionlets if row.observed_fixing is None)
    known = tuple(row for row in plan.optionlets if row.observed_fixing is not None)
    scale = trade.position * trade.notional * abs(trade.gearing)
    strike = plan.effective_strike
    # Empty gather/sum is well defined and keeps exactly the same ordered
    # physical axis; unused projection and volatility sensitivities are zero.
    known_payoffs = backend.array(tuple(max((row.observed_fixing - strike) * (1 if plan.call else -1), 0.0)
                                         for row in known))
    known_df = interpolate_discounts(logs, tuple(row.discount for row in known), backend)
    known_value = backend.sum(known_payoffs * known_df * backend.array(tuple(scale*row.coupon_accrual for row in known)))
    if not future:
        return known_value
    forward = simple_forward_rates(logs, tuple(row.forward_start for row in future),
                                   tuple(row.forward_end for row in future),
                                   tuple(row.index_accrual for row in future), backend)
    stddev = vol * backend.array(tuple(sqrt(row.expiry_time) for row in future))
    strikes = backend.array(tuple(strike for _ in future))
    if plan.quote.model == "normal":
        option = bachelier_graph_value(forward, strikes, stddev, plan.call, ops=backend)
    else:
        shift = plan.quote.displacement
        option = black_graph_value(forward + shift, strikes + shift, stddev, plan.call, ops=backend)
    dfs = interpolate_discounts(logs, tuple(row.discount for row in future), backend)
    future_value = backend.sum(option * dfs * backend.array(tuple(scale*row.coupon_accrual for row in future)))
    # NumPy scalar addition yields np.float64, normalize at the boundary.
    return backend.array(known_value + future_value)
