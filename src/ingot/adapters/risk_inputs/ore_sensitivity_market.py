"""Reconstruct ORE's configured sensitivity-market discount curves."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import QuantLib as ql

from ingot.conventions.indices import make_index
from ingot.market_types import BuiltMarket
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_sensitivity_curve import sensitivity_discount_curve
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveGrid, _index_curve_grid,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import (
    LinearZeroPolicy, ORESensitivityCurveSelection, read_ore_sensitivity_curve_settings,
    select_ore_sensitivity_curve,
)


@dataclass(frozen=True, slots=True)
class OREDiscountCurveGrid:
    """One currency's ORE simulation dates, clocks, and base discounts."""

    currency: str
    tenors: tuple[str, ...]
    dates: tuple[ql.Date, ...]
    times: tuple[float, ...]
    discounts: tuple[float, ...]
    day_counter: ql.DayCounter
    allows_extrapolation: bool


@dataclass(frozen=True, slots=True)
class ORESensitivityMarket:
    """Sensitivity market state plus the immutable grids used to build it."""

    market: BuiltMarket
    curve_grids: Mapping[str, OREDiscountCurveGrid]
    index_curve_grids: Mapping[str, OREIndexCurveGrid]
    extrapolation: str
    interpolation: Literal["LogLinear", "LinearZero"] = "LogLinear"
    yield_curve_grids: Mapping[str, OREDiscountCurveGrid] = field(default_factory=dict)
    yield_curves: Mapping[str, ql.YieldTermStructure] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "curve_grids", MappingProxyType(dict(self.curve_grids)))
        object.__setattr__(self, "index_curve_grids", MappingProxyType(dict(self.index_curve_grids)))
        object.__setattr__(self, "yield_curve_grids", MappingProxyType(dict(self.yield_curve_grids)))
        object.__setattr__(self, "yield_curves", MappingProxyType(dict(self.yield_curves)))


@dataclass(frozen=True, slots=True)
class OREDiscountCurveBump:
    currency: str
    tenor: str
    shift_tenors: tuple[str, ...]
    size: float
    shift_type: Literal["absolute", "relative"]
    direction: Literal["up", "down"] = "up"


@dataclass(frozen=True, slots=True)
class OREFxSpotBump:
    binding: FxSpotNodeBinding
    size: float
    shift_type: Literal["absolute", "relative"]
    direction: Literal["up", "down"] = "up"


def _curve_grid(market: BuiltMarket, currency: str,
                tenors: tuple[tuple[str, ql.Period], ...],
                pillar_dates: Mapping[str, ql.Date] | None = None, *,
                source: ql.YieldTermStructure | None = None) -> OREDiscountCurveGrid:
    if source is None:
        source = market.discount_curves[currency]
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    dates = tuple(pillar_dates[name] if pillar_dates is not None else asof + period
                  for name, period in tenors)
    dc = source.dayCounter()
    if not dates:
        raise UnsupportedSensitivityError(f"ORE curve {currency!r} has no configured simulation grid")
    times = tuple(dc.yearFraction(asof, item) for item in dates)
    if any(not isfinite(t) or t <= 0 for t in times) or any(
            later <= earlier for earlier, later in zip(times, times[1:])):
        raise UnsupportedSensitivityError(f"ORE sensitivity dates do not form a valid {currency} curve clock")
    discounts = tuple(float(source.discount(item)) for item in dates)
    if any(not isfinite(value) or value <= 0 for value in discounts):
        raise UnsupportedSensitivityError(f"ORE sensitivity grid has an invalid {currency} discount factor")
    names = tuple(name for name, _period in tenors)
    return OREDiscountCurveGrid(currency, names, dates, times, discounts, dc,
                                bool(source.allowsExtrapolation()))


def ore_discount_zero_rate(state: ORESensitivityMarket, currency: str, tenor: str) -> float:
    """Return the configured simulation-market zero rate at one named node."""
    grid = state.curve_grids.get(currency)
    if grid is None or tenor not in grid.tenors:
        raise UnsupportedSensitivityError("ORE discount node does not resolve to a selected grid point")
    index = grid.tenors.index(tenor)
    return -log(grid.discounts[index]) / grid.times[index]


def build_ore_sensitivity_market(simulation_xml: Path,
                                 source_market: BuiltMarket, *,
                                 curve_coupon_mode: bool,
                                 required_index_names: Sequence[str],
                                 aligned_discount_dates: Mapping[str, Mapping[str, ql.Date]] | None = None,
                                 aligned_index_dates: Mapping[str, Mapping[str, ql.Date]] | None = None,
                                 curve_selection: ORESensitivityCurveSelection | None = None,
                                 named_yields: Mapping[str, ql.YieldTermStructure] | None = None,
                                 ) -> ORESensitivityMarket:
    """Build the source-selected sensitivity market under an explicit policy."""
    selection = curve_selection or select_ore_sensitivity_curve(simulation_xml)
    if (not isinstance(selection, ORESensitivityCurveSelection)
            or sha256(Path(simulation_xml).read_bytes()).hexdigest() != selection.source_sha256):
        raise UnsupportedSensitivityError("ORE sensitivity curve selection does not match its source file")
    return _build_ore_sensitivity_market(
        simulation_xml, source_market, curve_coupon_mode=curve_coupon_mode,
        required_index_names=required_index_names,
        aligned_discount_dates=aligned_discount_dates,
        aligned_index_dates=aligned_index_dates,
        curve_selection=selection, named_yields=named_yields)


def _build_ore_sensitivity_market(simulation_xml: Path,
                                  source_market: BuiltMarket, *,
                                  curve_coupon_mode: bool,
                                  required_index_names: Sequence[str],
                                  aligned_discount_dates: Mapping[str, Mapping[str, ql.Date]] | None = None,
                                  aligned_index_dates: Mapping[str, Mapping[str, ql.Date]] | None = None,
                                  curve_selection: ORESensitivityCurveSelection,
                                  named_yields: Mapping[str, ql.YieldTermStructure] | None = None,
                                  ) -> ORESensitivityMarket:
    """Resample selected pricing curves on ORE's configured simulation grid.

    ORE's ScenarioSimMarket uses unadjusted ``asof + tenor`` dates, computes
    each currency's times with that source curve's day counter, and rebuilds
    log-linear discount curves with TARGET as the discount calendar. Index
    curves use the selected index's source forwarding term structure, its
    day-counter clock, and its fixing calendar. If the ORE par-helper
    configuration aligns pillars, explicit latest-relevant dates replace
    nominal dates but keep the shift labels. Source term structures are
    sampled under the configured curve coupon policy at market as-of.
    """
    aligned_discount_dates = aligned_discount_dates or {}
    aligned_index_dates = aligned_index_dates or {}
    if not isinstance(curve_coupon_mode, bool):
        raise UnsupportedSensitivityError("ORE sensitivity market needs an explicit curve coupon policy")
    if isinstance(required_index_names, (str, bytes)):
        raise UnsupportedSensitivityError("selected trade projection dependencies must be a sequence")
    required = tuple(required_index_names)
    if (any(not isinstance(name, str) or not name.strip() for name in required)
            or len(required) != len(set(required))):
        raise UnsupportedSensitivityError("selected trade projection dependencies are invalid")
    settings = ql.Settings.instance()
    previous_evaluation_date = settings.evaluationDate
    asof = ql.Date(source_market.asof.day, source_market.asof.month, source_market.asof.year)
    try:
        settings.evaluationDate = asof
        with coupon_mode(curve_coupon_mode):
            by_curve, defaults, interpolation, extrapolation, configured_indices = read_ore_sensitivity_curve_settings(Path(simulation_xml))
            if (sha256(Path(simulation_xml).read_bytes()).hexdigest() != curve_selection.source_sha256
                    or interpolation != curve_selection.interpolation
                    or extrapolation != curve_selection.extrapolation):
                raise UnsupportedSensitivityError("ORE sensitivity curve selection changed during construction")
            missing_config = set(required).difference(configured_indices)
            if missing_config:
                raise UnsupportedSensitivityError(
                    f"selected trade projection {sorted(missing_config)[0]!r} is absent from ORE simulation indices")
            grids: dict[str, OREDiscountCurveGrid] = {}
            curves = {}
            for currency in source_market.discount_curves:
                tenors = by_curve.get(currency, defaults)
                if not tenors:
                    raise UnsupportedSensitivityError(
                        f"ORE sensitivity market has no configured grid for discount curve {currency!r}")
                if currency in aligned_discount_dates:
                    # Aligned native grid consists of the par-helper pillars;
                    # keep the nominal shift labels in that same order.
                    tenors = tuple((label, ql.Period(label)) for label in aligned_discount_dates[currency])
                grid = _curve_grid(source_market, currency, tenors, aligned_discount_dates.get(currency))
                grids[currency] = grid
                curves[currency] = sensitivity_discount_curve(
                    source_market.asof, grid.dates, grid.discounts, grid.day_counter,
                    grid.allows_extrapolation, interpolation=interpolation)

            index_grids: dict[str, OREIndexCurveGrid] = {}
            forwarding_curves = dict(source_market.forwarding_curves)
            for index_name in configured_indices:
                source = source_market.forwarding_curves.get(index_name)
                if source is None:
                    if index_name in required:
                        raise UnsupportedSensitivityError(
                            f"selected trade projection {index_name!r} has no resolved source curve")
                    continue
                tenors = by_curve.get(index_name, defaults)
                if not tenors:
                    raise UnsupportedSensitivityError(
                        f"ORE sensitivity market has no configured grid for index {index_name!r}")
                override = next((value for key, value in source_market.index_overrides.items()
                                 if key.casefold() == index_name.casefold()), None)
                try:
                    index = make_index(index_name, forwarding_curve=ql.YieldTermStructureHandle(source),
                                       override=override)
                except (RuntimeError, ValueError) as exc:
                    raise UnsupportedSensitivityError(
                        f"ORE sensitivity index {index_name!r} has unsupported conventions") from exc
                if index_name in aligned_index_dates:
                    tenors = tuple((label, ql.Period(label)) for label in aligned_index_dates[index_name])
                grid = _index_curve_grid(source_market, index_name, source,
                                         index.fixingCalendar(), tenors, aligned_index_dates.get(index_name))
                index_grids[index_name] = grid
                forwarding_curves[index_name] = sensitivity_discount_curve(
                    source_market.asof, grid.dates, grid.discounts, grid.day_counter,
                    grid.allows_extrapolation, grid.fixing_calendar, interpolation)
            missing_grids = set(required).difference(index_grids)
            if missing_grids:
                raise UnsupportedSensitivityError(
                    f"selected trade projection {sorted(missing_grids)[0]!r} has no resolved simulation grid")
            market = replace(source_market, discount_curves=curves,
                             forwarding_curves=forwarding_curves)
            yield_grids, yield_curves = {}, {}
            for name, source in (named_yields or {}).items():
                grid = _curve_grid(source_market, name, by_curve.get(name, defaults), source=source)
                yield_grids[name] = grid
                yield_curves[name] = sensitivity_discount_curve(
                    source_market.asof, grid.dates, grid.discounts, grid.day_counter,
                    grid.allows_extrapolation, interpolation=interpolation)
            return ORESensitivityMarket(market, grids, index_grids, extrapolation, interpolation,
                                        yield_grids, yield_curves)
    finally:
        settings.evaluationDate = previous_evaluation_date


def bump_ore_discount_curve(state: ORESensitivityMarket,
                            bump: OREDiscountCurveBump) -> ORESensitivityMarket:
    """Apply ORE's triangular zero-rate node shift to a sensitivity curve."""
    if (bump.direction not in {"up", "down"} or bump.shift_type not in {"absolute", "relative"}
            or not isfinite(bump.size) or bump.size <= 0 or not bump.shift_tenors
            or len(set(bump.shift_tenors)) != len(bump.shift_tenors)
            or bump.tenor not in bump.shift_tenors):
        raise UnsupportedSensitivityError("ORE discount-curve bump is incomplete or invalid")
    grid = state.curve_grids.get(bump.currency)
    if grid is None or bump.tenor not in grid.tenors:
        raise UnsupportedSensitivityError("ORE discount-curve bump does not resolve to a selected grid node")
    if any(tenor not in grid.tenors for tenor in bump.shift_tenors):
        raise UnsupportedSensitivityError("ORE shift tenors are not a subset of the selected simulation grid")
    shift_times = tuple(grid.times[grid.tenors.index(tenor)] for tenor in bump.shift_tenors)
    if any(not isfinite(t) or t <= 0 for t in shift_times):
        raise UnsupportedSensitivityError("ORE discount-curve shift has an invalid curve clock")
    if any(not isfinite(x) for x in shift_times) or any(b <= a for a, b in zip(shift_times, shift_times[1:])):
        raise UnsupportedSensitivityError("ORE discount-curve shift tenors must be increasing")

    zeros = [-log(discount) / time for discount, time in zip(grid.discounts, grid.times)]
    shifted = list(zeros)
    j = bump.shift_tenors.index(bump.tenor)
    t1 = shift_times[j]
    for k, time in enumerate(grid.times):
        if len(shift_times) == 1:
            weight = 1.0
        elif j == 0:
            t2 = shift_times[j + 1]
            weight = 1.0 if time <= t1 else ((t2 - time) / (t2 - t1) if time <= t2 else 0.0)
        elif j == len(shift_times) - 1:
            t0 = shift_times[j - 1]
            weight = ((time - t0) / (t1 - t0) if t0 <= time <= t1
                      else (1.0 if time > t1 else 0.0))
        else:
            t0, t2 = shift_times[j - 1], shift_times[j + 1]
            if t0 <= time <= t1:
                weight = (time - t0) / (t1 - t0)
            elif t1 < time <= t2:
                weight = (t2 - time) / (t2 - t1)
            else:
                weight = 0.0
        if bump.direction == "down":
            weight = -weight
        shifted[k] += (weight * bump.size if bump.shift_type == "absolute"
                       else zeros[k] * weight * bump.size)
    new_discounts = tuple(exp(-zero * time) for zero, time in zip(shifted, grid.times))
    curves = dict(state.market.discount_curves)
    curves[bump.currency] = sensitivity_discount_curve(
        state.market.asof, grid.dates, new_discounts, grid.day_counter,
        grid.allows_extrapolation, interpolation=state.interpolation)
    grids = dict(state.curve_grids)
    grids[bump.currency] = replace(grid, discounts=new_discounts)
    return replace(state, market=replace(state.market, discount_curves=curves),
                   curve_grids=grids)


def bump_ore_fx_spot(state: ORESensitivityMarket, bump: OREFxSpotBump) -> ORESensitivityMarket:
    """Apply ORE's spot-node move without rebuilding dependent discount curves."""
    if (bump.direction not in {"up", "down"} or bump.shift_type not in {"absolute", "relative"}
            or not isfinite(bump.size) or bump.size <= 0):
        raise UnsupportedSensitivityError("ORE FX spot bump is incomplete or invalid")
    source = state.market.fx_spots_asof.get(bump.binding.source_pair)
    if source is None:
        raise UnsupportedSensitivityError("ORE FX spot binding has no selected market quote")
    node = bump.binding.node_value_from_source(float(source))
    signed = bump.size if bump.direction == "up" else -bump.size
    bumped_node = node + signed if bump.shift_type == "absolute" else node * (1.0 + signed)
    try:
        bumped_source = bump.binding.source_value_from_node(bumped_node)
    except ValueError as exc:
        raise UnsupportedSensitivityError("ORE FX spot bump maps to an invalid source quote") from exc
    spots = dict(state.market.fx_spots_asof)
    spots[bump.binding.source_pair] = bumped_source
    return replace(state, market=replace(state.market, fx_spots_asof=spots))


__all__ = ["OREDiscountCurveBump", "OREDiscountCurveGrid", "OREFxSpotBump",
           "ORESensitivityMarket", "build_ore_sensitivity_market",
           "bump_ore_discount_curve", "bump_ore_fx_spot",
           "ore_discount_zero_rate"]
