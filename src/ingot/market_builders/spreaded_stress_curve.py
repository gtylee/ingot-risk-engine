"""Pinned ORE spreaded rate-curve scenario arithmetic for bounded probes.

This module models only a source curve's configured scenario nodes, absolute or
relative stress buckets, and the ``SpreadedDiscountCurve`` interpolation used
by the EUR-ESTER zero-to-par example. It is not a public stress/CLI adapter.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import exp, isfinite, log
from types import MappingProxyType
from typing import Literal, Mapping


class SpreadedStressCurveError(ValueError):
    """The supplied source curve or spreaded scenario is unsupported."""


def _numbers(values: tuple[float, ...], label: str, *, positive: bool = False,
             nonnegative: bool = False) -> tuple[float, ...]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpreadedStressCurveError(f"{label} must contain finite numbers") from exc
    if (not result or any(not isfinite(value) for value in result)
            or positive and any(value <= 0.0 for value in result)
            or nonnegative and any(value < 0.0 for value in result)):
        raise SpreadedStressCurveError(f"{label} must contain valid finite values")
    return result


def _increasing(values: tuple[float, ...], label: str) -> None:
    if any(right <= left for left, right in zip(values, values[1:])):
        raise SpreadedStressCurveError(f"{label} must be strictly increasing")


@dataclass(frozen=True, slots=True)
class SpreadedStressCurve:
    """One selected source curve plus one ORE stress case's rate-node inputs.

    ``grid_times`` and ``base_discounts`` are the positive-tenor nodes from
    ScenarioSimMarket. ``query_base_discounts`` are the selected original
    curve's discounts at the caller's valuation dates. The scenario returned
    by this component is applied as a multiplicative spread over that source.
    """

    curve_id: str
    source_sha256: str
    grid_times: tuple[float, ...]
    base_discounts: tuple[float, ...]
    shift_times: tuple[float, ...]
    shifts: tuple[float, ...]
    shift_type: Literal["Absolute", "Relative"]
    query_times: tuple[float, ...]
    query_base_discounts: tuple[float, ...]
    interpolation: Literal["LogLinear"] = "LogLinear"
    extrapolation: Literal["FlatZero"] = "FlatZero"

    def __post_init__(self) -> None:
        if (not isinstance(self.curve_id, str) or not self.curve_id.strip()
                or not isinstance(self.source_sha256, str)
                or len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise SpreadedStressCurveError("curve ID and lowercase source digest are required")
        if self.interpolation != "LogLinear" or self.extrapolation != "FlatZero":
            raise SpreadedStressCurveError("only the selected LogLinear/FlatZero spreaded curve is supported")
        if self.shift_type not in {"Absolute", "Relative"}:
            raise SpreadedStressCurveError("stress shift type must be Absolute or Relative")
        grid_times = _numbers(self.grid_times, "curve grid times", positive=True)
        base_discounts = _numbers(self.base_discounts, "base node discounts", positive=True)
        shift_times = _numbers(self.shift_times, "stress shift times", positive=True)
        shifts = _numbers(self.shifts, "stress shifts")
        query_times = _numbers(self.query_times, "query times", nonnegative=True)
        query_base_discounts = _numbers(
            self.query_base_discounts, "query base discounts", positive=True)
        if len(grid_times) != len(base_discounts) or len(shift_times) != len(shifts):
            raise SpreadedStressCurveError("curve nodes and stress bucket vectors must align")
        if len(query_times) != len(query_base_discounts):
            raise SpreadedStressCurveError("query dates and source discounts must align")
        _increasing(grid_times, "curve grid times")
        _increasing(shift_times, "stress shift times")
        if any(time > grid_times[-1] for time in query_times) and self.extrapolation != "FlatZero":
            raise SpreadedStressCurveError("query requires an unsupported curve extrapolation")
        object.__setattr__(self, "grid_times", grid_times)
        object.__setattr__(self, "base_discounts", base_discounts)
        object.__setattr__(self, "shift_times", shift_times)
        object.__setattr__(self, "shifts", shifts)
        object.__setattr__(self, "query_times", query_times)
        object.__setattr__(self, "query_base_discounts", query_base_discounts)


def _shift_weight(node: int, time: float, shift_times: tuple[float, ...]) -> float:
    """The one-dimensional ORE ShiftScenarioGenerator triangular basis."""
    if len(shift_times) == 1:
        return 1.0
    knot = shift_times[node]
    if node == 0:
        next_knot = shift_times[1]
        if time <= knot:
            return 1.0
        if time <= next_knot:
            return (next_knot - time) / (next_knot - knot)
        return 0.0
    if node == len(shift_times) - 1:
        previous_knot = shift_times[node - 1]
        if previous_knot <= time <= knot:
            return (time - previous_knot) / (knot - previous_knot)
        return 1.0 if time > knot else 0.0
    previous_knot, next_knot = shift_times[node - 1], shift_times[node + 1]
    if previous_knot <= time <= knot:
        return (time - previous_knot) / (knot - previous_knot)
    if knot < time <= next_knot:
        return (next_knot - time) / (next_knot - knot)
    return 0.0


def _log_spread_nodes(state: SpreadedStressCurve) -> tuple[float, ...]:
    # ScenarioSimMarket's spreaded curve has a time-zero ratio node of one.
    result = [0.0]
    for time, discount in zip(state.grid_times, state.base_discounts, strict=True):
        base_zero = -log(discount) / time
        shifted_zero = base_zero
        for bucket, shift in enumerate(state.shifts):
            weighted = _shift_weight(bucket, time, state.shift_times) * shift
            shifted_zero += weighted if state.shift_type == "Absolute" else base_zero * weighted
        # StressScenarioGenerator writes shiftedDF/baseDF to the spreaded quote.
        result.append(-(shifted_zero - base_zero) * time)
    return tuple(result)


def spreaded_stress_discount_factors(state: SpreadedStressCurve) -> tuple[float, ...]:
    """Apply the ORE stress node ratios and LogLinear/FlatZero spread curve."""
    if not isinstance(state, SpreadedStressCurve):
        raise TypeError("a source-bound SpreadedStressCurve is required")
    curve_times = (0.0, *state.grid_times)
    log_spreads = _log_spread_nodes(state)
    result: list[float] = []
    for time, base_discount in zip(state.query_times, state.query_base_discounts, strict=True):
        if time == 0.0:
            log_spread = 0.0
        elif time > curve_times[-1]:
            log_spread = log_spreads[-1] * time / curve_times[-1]
        else:
            right = bisect_right(curve_times, time)
            if right >= len(curve_times):
                log_spread = log_spreads[-1]
            else:
                left = max(0, right - 1)
                width = curve_times[right] - curve_times[left]
                weight = (time - curve_times[left]) / width
                log_spread = log_spreads[left] + weight * (log_spreads[right] - log_spreads[left])
        value = base_discount * exp(log_spread)
        if not isfinite(value) or value <= 0.0:
            raise SpreadedStressCurveError("spreaded stress produced an invalid discount factor")
        result.append(value)
    return tuple(result)


def spreaded_stress_discounts_by_role(
    roles: Mapping[str, SpreadedStressCurve],
) -> Mapping[str, tuple[float, ...]]:
    """Resolve role aliases without applying a same-source stress twice.

    Discount and forwarding roles may name the same built curve. Such aliases
    must carry identical source nodes, stress buckets, and query discounts;
    conflicting role inputs fail instead of silently choosing one.
    """
    if not isinstance(roles, Mapping) or not roles:
        raise SpreadedStressCurveError("at least one selected curve role is required")
    if any(not isinstance(role, str) or not role.strip()
           or not isinstance(state, SpreadedStressCurve) for role, state in roles.items()):
        raise SpreadedStressCurveError("curve roles must bind named source scenarios")
    by_curve: dict[str, list[tuple[str, SpreadedStressCurve]]] = {}
    for role, state in roles.items():
        by_curve.setdefault(state.curve_id, []).append((role, state))
    result: dict[str, tuple[float, ...]] = {}
    for entries in by_curve.values():
        reference = entries[0][1]
        if any(state != reference for _, state in entries[1:]):
            raise SpreadedStressCurveError(
                f"aliased role for {reference.curve_id!r} has conflicting source or stress inputs")
        values = spreaded_stress_discount_factors(reference)
        for role, _state in entries:
            result[role] = values
    return MappingProxyType(result)


__all__ = [
    "SpreadedStressCurve", "SpreadedStressCurveError",
    "spreaded_stress_discount_factors", "spreaded_stress_discounts_by_role",
]
