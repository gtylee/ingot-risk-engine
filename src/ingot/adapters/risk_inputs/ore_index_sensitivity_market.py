"""Configured projection-curve grids and node shifts for ORE sensitivities."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log
from typing import TYPE_CHECKING, Literal, Mapping

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_sensitivity_curve import sensitivity_discount_curve
from ingot.market_types import BuiltMarket
from ingot.sensitivity.types import UnsupportedSensitivityError

if TYPE_CHECKING:
    from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket


@dataclass(frozen=True, slots=True)
class OREIndexCurveGrid:
    """One configured index's ORE simulation dates and forwarding discounts."""

    index: str
    tenors: tuple[str, ...]
    dates: tuple[ql.Date, ...]
    times: tuple[float, ...]
    discounts: tuple[float, ...]
    day_counter: ql.DayCounter
    fixing_calendar: ql.Calendar
    allows_extrapolation: bool


@dataclass(frozen=True, slots=True)
class OREIndexCurveBump:
    index: str
    tenor: str
    shift_tenors: tuple[str, ...]
    size: float
    shift_type: Literal["absolute", "relative"]
    direction: Literal["up", "down"] = "up"


def _index_curve_grid(market: BuiltMarket, index: str, source: ql.YieldTermStructure,
                      fixing_calendar: ql.Calendar,
                      tenors: tuple[tuple[str, ql.Period], ...],
                      pillar_dates: Mapping[str, ql.Date] | None = None) -> OREIndexCurveGrid:
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    dates = tuple(pillar_dates[name] if pillar_dates is not None else asof + period
                  for name, period in tenors)
    day_counter = source.dayCounter()
    times = tuple(day_counter.yearFraction(asof, item) for item in dates)
    if any(not isfinite(time) or time <= 0 for time in times) or any(
            later <= earlier for earlier, later in zip(times, times[1:])):
        raise UnsupportedSensitivityError(
            f"ORE sensitivity dates do not form a valid {index} curve clock")
    discounts = tuple(float(source.discount(date)) for date in dates)
    if any(not isfinite(value) or value <= 0 for value in discounts):
        raise UnsupportedSensitivityError(
            f"ORE sensitivity grid has an invalid {index} discount factor")
    names = tuple(name for name, _period in tenors)
    return OREIndexCurveGrid(index, names, dates, times, discounts, day_counter,
                             fixing_calendar, bool(source.allowsExtrapolation()))


def ore_index_zero_rate(state: ORESensitivityMarket, index: str, tenor: str) -> float:
    """Return the configured simulation-market zero rate at an index node."""
    grid = state.index_curve_grids.get(index)
    if grid is None or tenor not in grid.tenors:
        raise UnsupportedSensitivityError("ORE index node does not resolve to a selected grid point")
    position = grid.tenors.index(tenor)
    return -log(grid.discounts[position]) / grid.times[position]


def bump_ore_index_curve(state: ORESensitivityMarket,
                         bump: OREIndexCurveBump) -> ORESensitivityMarket:
    """Apply ORE's triangular zero-rate move to one configured projection node."""
    if (bump.direction not in {"up", "down"} or bump.shift_type not in {"absolute", "relative"}
            or not isfinite(bump.size) or bump.size <= 0 or not bump.shift_tenors
            or len(set(bump.shift_tenors)) != len(bump.shift_tenors)
            or bump.tenor not in bump.shift_tenors):
        raise UnsupportedSensitivityError("ORE index-curve bump is incomplete or invalid")
    grid = state.index_curve_grids.get(bump.index)
    if grid is None or bump.tenor not in grid.tenors:
        raise UnsupportedSensitivityError("ORE index-curve bump does not resolve to a selected grid node")
    if any(tenor not in grid.tenors for tenor in bump.shift_tenors):
        raise UnsupportedSensitivityError(
            "ORE index shift tenors are not a subset of the selected simulation grid")
    shift_times = tuple(grid.times[grid.tenors.index(tenor)] for tenor in bump.shift_tenors)
    if any(not isfinite(time) or time <= 0 for time in shift_times) or any(
            later <= earlier for earlier, later in zip(shift_times, shift_times[1:])):
        raise UnsupportedSensitivityError("ORE index-curve shift tenors have an invalid curve clock")

    zeros = [-log(discount) / time for discount, time in zip(grid.discounts, grid.times)]
    shifted = list(zeros)
    node = bump.shift_tenors.index(bump.tenor)
    knot = shift_times[node]
    for position, time in enumerate(grid.times):
        if len(shift_times) == 1:
            weight = 1.0
        elif node == 0:
            next_knot = shift_times[1]
            weight = 1.0 if time <= knot else (
                (next_knot - time) / (next_knot - knot) if time <= next_knot else 0.0)
        elif node == len(shift_times) - 1:
            previous_knot = shift_times[node - 1]
            weight = ((time - previous_knot) / (knot - previous_knot)
                      if previous_knot <= time <= knot else (1.0 if time > knot else 0.0))
        else:
            previous_knot, next_knot = shift_times[node - 1], shift_times[node + 1]
            if previous_knot <= time <= knot:
                weight = (time - previous_knot) / (knot - previous_knot)
            elif knot < time <= next_knot:
                weight = (next_knot - time) / (next_knot - knot)
            else:
                weight = 0.0
        if bump.direction == "down":
            weight = -weight
        shifted[position] += (weight * bump.size if bump.shift_type == "absolute"
                              else zeros[position] * weight * bump.size)
    new_discounts = tuple(exp(-zero * time) for zero, time in zip(shifted, grid.times))
    curve = sensitivity_discount_curve(
        state.market.asof, grid.dates, new_discounts, grid.day_counter,
        grid.allows_extrapolation, grid.fixing_calendar, state.interpolation)
    curves = dict(state.market.forwarding_curves)
    curves[bump.index] = curve
    grids = dict(state.index_curve_grids)
    grids[bump.index] = replace(grid, discounts=new_discounts)
    return replace(state, market=replace(state.market, forwarding_curves=curves),
                   index_curve_grids=grids)


__all__ = ["OREIndexCurveBump", "OREIndexCurveGrid", "_index_curve_grid",
           "bump_ore_index_curve", "ore_index_zero_rate"]
