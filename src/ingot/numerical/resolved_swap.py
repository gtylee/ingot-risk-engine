"""Immutable, date-resolved fixed/IBOR cashflow arrays and shared NPV kernel."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite

from ingot.domain.valuation_ir import ValuationIR
from ingot.risk_factors.types import BuiltNodeKey
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.log_discount import (
    ASOF_POINT, LogDiscountPoint, PhysicalCurveNodes, interpolate_discounts, log_discount_nodes,
)


@dataclass(frozen=True, slots=True)
class LinearCashflow:
    """One live cashflow; all schedule and fixing choices are already resolved."""

    trade_id: str
    leg_number: int
    coupon_number: int
    payment_date: date
    accrual_start: date
    accrual_end: date
    coupon_accrual: float
    fixing_date: date | None
    fixing_source: str
    projection_index: str | None
    discount_point: LogDiscountPoint
    forward_start: LogDiscountPoint = ASOF_POINT
    forward_end: LogDiscountPoint = ASOF_POINT
    index_value_date: date | None = None
    index_maturity_date: date | None = None
    observed_fixing: float | None = None
    index_accrual: float = 1.0
    known_signed_amount: float = 0.0
    signed_nominal_accrual: float = 0.0
    spread: float = 0.0

    def __post_init__(self) -> None:
        if (not self.trade_id or type(self.payment_date) is not date
                or type(self.leg_number) is not int or self.leg_number < 1
                or type(self.coupon_number) is not int or self.coupon_number < 1
                or type(self.accrual_start) is not date or type(self.accrual_end) is not date
                or not self.accrual_start < self.accrual_end
                or not isfinite(self.coupon_accrual) or self.coupon_accrual < 0):
            raise ValueError("invalid live cashflow identity")
        if self.fixing_source not in {"fixed", "historical", "projected"}:
            raise ValueError("unsupported cashflow fixing source")
        if any(not isfinite(x) for x in (self.index_accrual, self.known_signed_amount,
                                        self.signed_nominal_accrual, self.spread)):
            raise ValueError("cashflow arithmetic inputs must be finite")
        if (self.index_accrual <= 0 or any(not isinstance(p, LogDiscountPoint)
                for p in (self.discount_point, self.forward_start, self.forward_end))):
            raise ValueError("cashflow requires valid resolved discount geometry")
        if self.fixing_source == "projected":
            if (type(self.fixing_date) is not date or not self.projection_index
                    or type(self.index_value_date) is not date or type(self.index_maturity_date) is not date
                    or not self.fixing_date <= self.index_value_date < self.index_maturity_date
                    or self.observed_fixing is not None
                    or self.known_signed_amount != 0
                    or (self.signed_nominal_accrual == 0) != (self.coupon_accrual == 0)):
                raise ValueError("projected coupon requires its index, fixing and accrual")
        elif (self.signed_nominal_accrual != 0 or self.spread != 0
              or self.forward_start != ASOF_POINT or self.forward_end != ASOF_POINT
              or self.index_value_date is not None or self.index_maturity_date is not None
              or self.index_accrual != 1):
            raise ValueError("known coupons cannot retain projected rate dependencies")
        if self.fixing_source == "fixed" and (self.fixing_date is not None or self.projection_index
                                               or self.observed_fixing is not None):
            raise ValueError("fixed coupon cannot name a floating fixing")
        if self.fixing_source != "fixed" and (type(self.fixing_date) is not date or not self.projection_index):
            raise ValueError("floating coupon requires its named fixing identity")
        # Native fixed coupons allow a separately adjusted preceding payment,
        # while its typed term-IBOR worker still rejects that earlier payment.
        if self.fixing_source != "fixed" and self.payment_date < self.accrual_end:
            raise ValueError("native term IBOR requires payment no earlier than accrual end")
        if self.coupon_accrual == 0 and self.known_signed_amount != 0:
            raise ValueError("zero coupon accrual requires zero known signed amount")
        if self.fixing_source == "historical" and (
                self.observed_fixing is None or not isfinite(self.observed_fixing)):
            raise ValueError("historical coupon requires its observed fixing")


@dataclass(frozen=True, slots=True)
class ResolvedSwapNpv:
    """Immutable scalar/date plan; no QuantLib handles or tensor state retained."""

    selection: ValuationIR
    trade_ids: tuple[str, ...]
    node_times: tuple[float, ...]
    zero_rates: tuple[float, ...]
    cashflows: tuple[LinearCashflow, ...]
    physical_curves: tuple[PhysicalCurveNodes, ...]
    identity: str = field(init=False)
    trade_flow_positions: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        trade_ids, times, rates, flows = tuple(self.trade_ids), tuple(self.node_times), tuple(self.zero_rates), tuple(self.cashflows)
        if (not isinstance(self.selection, ValuationIR) or not trade_ids
                or any(not isinstance(t, str) or not t.strip() for t in trade_ids)
                or len(trade_ids) != len(set(trade_ids))):
            raise ValueError("resolved NPV requires unique trade IDs and market selection")
        if (len(times) != len(rates) or len(rates) != len(self.selection.risk_axis.definitions)
                or any(not isfinite(t) or t <= 0 for t in times)
                or any(not isfinite(r) for r in rates)):
            raise ValueError("resolved physical zero nodes and risk axis must align")
        if any(not isinstance(f, LinearCashflow) for f in flows):
            raise ValueError("resolved portfolio requires typed live cashflows")
        # Risk identities must describe exactly the selected physical curve
        # knots, not semantic role aliases or arbitrary unselected nodes.
        definitions = self.selection.risk_axis.definitions
        selected = {b.curve_id: b.currency for b in self.selection.curve_bindings}
        positions = {curve_id: {0} for curve_id in selected}
        axis_order = []
        for i, definition in enumerate(definitions, start=1):
            key = definition.key
            if (key.kind != "ZERO_RATE" or key.qualifier not in selected
                    or definition.currency != selected[key.qualifier]
                    or definition.representation != "continuous_zero_rate"
                    or definition.unit != "decimal_rate" or definition.domain != "built_curve_node"
                    or key.coordinate_type("date") != "date" or len(key.coordinate) != 1
                    or date.fromisoformat(key.coordinate_value("date")) <= self.selection.asof
                    or not isinstance(definition.source_key, BuiltNodeKey)
                    or definition.source_key.value != f"{key.qualifier}/{key.coordinate_value('date')}"):
                raise ValueError("resolved axis must contain physical selected zero-rate knots")
            axis_order.append((key.qualifier, key.coordinate_value("date")))
            positions[key.qualifier].add(i)
        if axis_order != sorted(axis_order) or any(len(v) < 2 for v in positions.values()):
            raise ValueError("resolved node coordinate order or selected coverage differs")
        curves = tuple(self.physical_curves)
        if any(not isinstance(c, PhysicalCurveNodes) for c in curves):
            raise ValueError("resolved plan needs authenticated physical curve snapshots")
        if tuple(c.curve_id for c in curves) != tuple(sorted(selected)):
            raise ValueError("physical curve snapshots differ from selected curve order")
        geometry = {c.curve_id: c for c in curves}
        expected_times, expected_rates = [], []
        expected_sources = dict(self.selection.curve_sources)
        for curve in curves:
            if (curve.currency != selected[curve.curve_id]
                    or curve.knots[0][0] != self.selection.asof
                    or curve.source_identity != expected_sources[curve.curve_id]
                    or set(curve.positions) != positions[curve.curve_id]):
                raise ValueError("physical curve snapshot differs from source identity or node axis")
            for (day, _df), position in zip(curve.knots[1:], curve.positions[1:], strict=True):
                if axis_order[position - 1] != (curve.curve_id, day.isoformat()):
                    raise ValueError("physical knot date differs from ordered risk axis")
            expected_times.extend(curve.times)
            expected_rates.extend(curve.zero_rates)
        if tuple(expected_times) != times or tuple(expected_rates) != rates:
            raise ValueError("base node times and rates must retain source-bound curve values")
        object.__setattr__(self, "physical_curves", curves)
        discounts = [b for b in self.selection.curve_bindings if b.role == "discount"]
        if (len(discounts) != 1 or any(b.currency != self.selection.valuation_currency
                                      for b in self.selection.curve_bindings)):
            raise ValueError("fixed/IBOR NPV requires one reporting-currency discount binding")
        projection = {b.index: b.curve_id for b in self.selection.curve_bindings if b.role == "projection"}
        def bound(point, curve_id):
            return point.left in positions[curve_id] and point.right in positions[curve_id]
        keys = tuple((f.trade_id, f.leg_number, f.coupon_number) for f in flows)
        if len(keys) != len(set(keys)):
            raise ValueError("resolved coupon identities must be unique")
        for flow in flows:
            if (flow.trade_id not in trade_ids or flow.payment_date < self.selection.asof
                    or any(p.right > len(rates) for p in (
                        flow.discount_point, flow.forward_start, flow.forward_end))):
                raise ValueError("cashflow dependencies outside resolved portfolio/axis")
            discount_id = discounts[0].curve_id
            if not bound(flow.discount_point, discount_id):
                raise ValueError("cashflow discount point uses the wrong selected curve")
            if flow.discount_point != geometry[discount_id].point(flow.payment_date):
                raise ValueError("cashflow discount point differs from payment date interpolation")
            if flow.fixing_source != "fixed":
                if (flow.fixing_date > flow.accrual_end or
                        (flow.fixing_source == "historical" and flow.fixing_date > self.selection.asof)
                        or (flow.fixing_source == "projected" and (
                            flow.fixing_date < self.selection.asof or flow.index_value_date < self.selection.asof))):
                    raise ValueError("cashflow fixing dates differ from the valuation boundary")
                if flow.projection_index not in projection:
                    raise ValueError("cashflow named index has no selected projection binding")
                if flow.fixing_source == "projected" and not all(
                    bound(p, projection[flow.projection_index])
                    for p in (flow.forward_start, flow.forward_end)
                ):
                    raise ValueError("cashflow projection point uses the wrong named curve")
                if flow.fixing_source == "projected":
                    curve = geometry[projection[flow.projection_index]]
                    if (flow.forward_start != curve.point(flow.index_value_date)
                            or flow.forward_end != curve.point(flow.index_maturity_date)):
                        raise ValueError("cashflow projection point differs from named index period")
        object.__setattr__(self, "trade_flow_positions", tuple(
            tuple(i for i, f in enumerate(flows) if f.trade_id == trade) for trade in trade_ids))
        for name, value in (("trade_ids", trade_ids), ("node_times", times),
                            ("zero_rates", rates), ("cashflows", flows)):
            object.__setattr__(self, name, value)
        payload = repr((self.selection.identity, trade_ids, times, rates, flows, curves))
        object.__setattr__(self, "identity", sha256(payload.encode()).hexdigest())

    @property
    def risk_axis(self):
        return self.selection.risk_axis


def evaluate_swap_npv(plan: ResolvedSwapNpv, *, backend: NumericalBackend,
                      zero_rates=None):
    """Return graph-bearing per-trade NPVs in explicit trade order.

    Both NumPy and Torch execute this single formula. All integer gathers,
    payment dates, curve coordinates, and historical/projected masks are fixed
    before evaluation; no curve construction or QuantLib call is made here.
    """
    if not isinstance(plan, ResolvedSwapNpv) or not isinstance(backend, NumericalBackend):
        raise TypeError("typed swap NPV plan and backend required")
    rates = backend.array(plan.zero_rates) if zero_rates is None else zero_rates
    logs = log_discount_nodes(rates, plan.node_times, backend)
    flows = plan.cashflows
    payment = interpolate_discounts(logs, tuple(f.discount_point for f in flows), backend)
    start = interpolate_discounts(logs, tuple(f.forward_start for f in flows), backend)
    end = interpolate_discounts(logs, tuple(f.forward_end for f in flows), backend)
    forward = (start / end - 1.0) / backend.array(tuple(f.index_accrual for f in flows))
    amount = (backend.array(tuple(f.known_signed_amount for f in flows))
              + backend.array(tuple(f.signed_nominal_accrual for f in flows))
              * (forward + backend.array(tuple(f.spread for f in flows))))
    pv = amount * payment
    backend.validate(pv)
    # A legitimately empty trade has a zero derivative, not a disconnected
    # risk graph. All selected physical knots remain on the canonical axis.
    zero = backend.sum(rates) * 0.0
    values = tuple(backend.sum(backend.gather(pv, rows)) if rows else backend.array(zero)
                   for rows in plan.trade_flow_positions)
    result = backend.stack(values)
    backend.validate(result)
    return result
