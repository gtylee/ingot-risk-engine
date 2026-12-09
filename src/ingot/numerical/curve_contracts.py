"""Authentication of physical curve axes shared by deterministic kernels."""
from __future__ import annotations

from datetime import date
from math import isfinite

from ingot.domain.valuation_ir import ValuationIR
from ingot.numerical.log_discount import PhysicalCurveNodes
from ingot.risk_factors.types import BuiltNodeKey


def validate_physical_curve_axis(selection: ValuationIR, physical_curves, times, rates,
                                 *, extra_factor_count: int = 0):
    """Return curve geometry only after checking its exact source and ordered nodes."""
    if (not isinstance(selection, ValuationIR)
            or type(extra_factor_count) is not int or extra_factor_count < 0
            or len(times) != len(rates)
            or len(rates) + extra_factor_count != len(selection.risk_axis.definitions)
            or any(not isfinite(t) or t <= 0 for t in times)
            or any(not isfinite(r) for r in rates)):
        raise ValueError("resolved physical zero nodes and risk axis must align")
    # Risk identities must describe exactly the selected physical curve
    # knots, not semantic role aliases or arbitrary unselected nodes.
    definitions = selection.risk_axis.definitions[:len(rates)]
    selected = {b.curve_id: b.currency for b in selection.curve_bindings}
    if any(selected[b.curve_id] != b.currency for b in selection.curve_bindings):
        raise ValueError("one physical curve cannot bind different currencies")
    positions = {curve_id: {0} for curve_id in selected}
    axis_order = []
    for i, definition in enumerate(definitions, start=1):
        key = definition.key
        if (key.kind != "ZERO_RATE" or key.qualifier not in selected
                or definition.currency != selected[key.qualifier]
                or definition.representation != "continuous_zero_rate"
                or definition.unit != "decimal_rate" or definition.domain != "built_curve_node"
                or key.coordinate_type("date") != "date" or len(key.coordinate) != 1
                or date.fromisoformat(key.coordinate_value("date")) <= selection.asof
                or not isinstance(definition.source_key, BuiltNodeKey)
                or definition.source_key.value != f"{key.qualifier}/{key.coordinate_value('date')}"):
            raise ValueError("resolved axis must contain physical selected zero-rate knots")
        axis_order.append((key.qualifier, key.coordinate_value("date")))
        positions[key.qualifier].add(i)
    if axis_order != sorted(axis_order) or any(len(v) < 2 for v in positions.values()):
        raise ValueError("resolved node coordinate order or selected coverage differs")
    curves = tuple(physical_curves)
    if any(not isinstance(c, PhysicalCurveNodes) for c in curves):
        raise ValueError("resolved plan needs authenticated physical curve snapshots")
    if tuple(c.curve_id for c in curves) != tuple(sorted(selected)):
        raise ValueError("physical curve snapshots differ from selected curve order")
    geometry = {c.curve_id: c for c in curves}
    expected_times, expected_rates = [], []
    expected_sources = dict(selection.curve_sources)
    for curve in curves:
        if (curve.currency != selected[curve.curve_id]
                or curve.knots[0][0] != selection.asof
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
    return geometry
