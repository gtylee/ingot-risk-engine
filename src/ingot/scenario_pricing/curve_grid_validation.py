"""Validation for source-sampled ScenarioSimMarket conditional curves."""
from __future__ import annotations

from datetime import date
from math import isclose
from typing import Mapping

import QuantLib as ql

from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
from ingot.simulation.paths import ScenarioPaths


def scenario_curve_fingerprint_key(role: str, reference: str) -> str:
    """Identify a physical curve within its ORE discount/index role."""
    if role not in {"discount", "projection"} or not reference:
        raise ValueError("scenario curve fingerprint requires a selected role and reference")
    return f"ore-scenario-role:{role}:{reference}"


def validate_conditional_curve_views(
    paths: ScenarioPaths,
    discount_bindings: Mapping[str, object],
    projection_bindings: Mapping[str, object],
    conditional_discounts: Mapping[str, object],
    conditional_projections: Mapping[str, object],
    grid: ScenarioCurveGrid | None,
) -> None:
    """Verify complete role coverage and actual values from the selected recipe."""
    if grid is None:
        if conditional_discounts or conditional_projections:
            raise ValueError("conditional scenario curves require their source grid recipe")
        return
    if not isinstance(grid, ScenarioCurveGrid):
        raise ValueError("conditional scenario curves require a typed source grid recipe")
    if (set(conditional_discounts) != set(discount_bindings)
            or set(conditional_projections) != set(projection_bindings)):
        raise ValueError("conditional curve roles must cover the complete configured role set")

    asof = paths.identity.clock_reference_date
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    node_dates = [ql_asof + ql.Period(token) for token in grid.tenors]
    last_date = date(node_dates[-1].year(), node_dates[-1].month(), node_dates[-1].dayOfMonth())
    probes = {asof, last_date}
    probes.update(date(node.year(), node.month(), node.dayOfMonth()) for node in node_dates)
    for left, right in zip(node_dates, node_dates[1:]):
        middle = left + (right - left) // 2
        probes.add(date(middle.year(), middle.month(), middle.dayOfMonth()))
    probes.update(day for day in paths.grid.calendar_dates if asof <= day <= last_date)

    probe_dates = tuple(ql.Date(day.day, day.month, day.year) for day in probes)
    roles = (
        ("projection", projection_bindings, conditional_projections),
        ("discount", discount_bindings, conditional_discounts),
    )
    for role, bindings, sampled_views in roles:
        for key, binding in bindings.items():
            curve = sampled_views[key]
            source = getattr(binding.curve, "term_structure", None)
            actual = getattr(curve, "term_structure", None)
            role_key = scenario_curve_fingerprint_key(role, binding.reference)
            path_fingerprint = paths.curve_fingerprints.get(
                role_key, paths.curve_fingerprints.get(binding.reference))
            if (source is None or actual is None
                    or getattr(curve, "source_curve_fingerprint", None)
                    != path_fingerprint
                    or getattr(curve, "scenario_curve_grid_sha256", None) != grid.digest):
                raise ValueError(f"conditional {role} grid identity differs from source: {key}")
            expected = grid.sample(source, asof)
            if (type(actual).__name__ != "DiscountCurve"
                    or actual.referenceDate() != expected.referenceDate()
                    or actual.dayCounter().name() != expected.dayCounter().name()
                    or actual.maxDate() != expected.maxDate()
                    or bool(actual.allowsExtrapolation())
                    != bool(expected.allowsExtrapolation())):
                raise ValueError(f"conditional {role} curve differs from its configured grid recipe: {key}")
            extrapolate = bool(expected.allowsExtrapolation())
            for qdate in probe_dates:
                expected_value = float(expected.discount(qdate, extrapolate))
                actual_value = float(actual.discount(qdate, extrapolate))
                if not isclose(actual_value, expected_value, rel_tol=1e-13, abs_tol=1e-14):
                    raise ValueError(f"conditional {role} sampled values differ from source recipe: {key}")


__all__ = ["validate_conditional_curve_views"]
