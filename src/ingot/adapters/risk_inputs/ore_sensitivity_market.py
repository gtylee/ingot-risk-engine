"""Reconstruct ORE's configured sensitivity-market discount curves."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Sequence
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.conventions.indices import make_index
from ingot.market_types import BuiltMarket
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import UnsupportedSensitivityError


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
class ORESensitivityMarket:
    """Sensitivity market state plus the immutable grids used to build it."""

    market: BuiltMarket
    curve_grids: Mapping[str, OREDiscountCurveGrid]
    index_curve_grids: Mapping[str, OREIndexCurveGrid]
    extrapolation: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "curve_grids", MappingProxyType(dict(self.curve_grids)))
        object.__setattr__(self, "index_curve_grids", MappingProxyType(dict(self.index_curve_grids)))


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


def _periods(value: str, label: str) -> tuple[tuple[str, ql.Period], ...]:
    result = []
    for item in value.split(","):
        tenor = item.strip()
        if not tenor:
            continue
        try:
            period = ql.Period(tenor)
        except RuntimeError as exc:
            raise UnsupportedSensitivityError(f"invalid ORE {label} tenor {tenor!r}") from exc
        if period.length() <= 0:
            raise UnsupportedSensitivityError(f"ORE {label} tenor must be positive")
        result.append((tenor, period))
    if not result or len({name for name, _period in result}) != len(result):
        raise UnsupportedSensitivityError(f"ORE {label} tenors must be non-empty and unique")
    return tuple(result)


def _settings(simulation_xml: Path) -> tuple[dict[str, tuple[tuple[str, ql.Period], ...]],
                                              tuple[tuple[str, ql.Period], ...], str, tuple[str, ...]]:
    try:
        root = ET.parse(simulation_xml).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedSensitivityError("ORE sensitivity simulation market cannot be read") from exc
    if root.tag != "Simulation":
        raise UnsupportedSensitivityError("ORE sensitivity market input must be a Simulation document")
    nodes = root.findall("./Market/YieldCurves/Configuration")
    if not nodes:
        raise UnsupportedSensitivityError("ORE sensitivity market has no yield-curve grid")
    by_curve: dict[str, tuple[tuple[str, ql.Period], ...]] = {}
    defaults: tuple[tuple[str, ql.Period], ...] | None = None
    interpolation = "LogLinear"
    extrapolation = "FlatFwd"
    for node in nodes:
        key = (node.get("curve") or "").strip()
        tenor_nodes = node.findall("./Tenors")
        if len(tenor_nodes) > 1:
            raise UnsupportedSensitivityError("ORE curve grid has duplicate Tenors elements")
        if tenor_nodes:
            parsed = _periods(tenor_nodes[0].text or "", "simulation-market")
            if key:
                if key in by_curve:
                    raise UnsupportedSensitivityError(f"duplicate ORE curve grid for {key!r}")
                by_curve[key] = parsed
            else:
                if defaults is not None:
                    raise UnsupportedSensitivityError("duplicate default ORE simulation curve grid")
                defaults = parsed
        if not key:
            interpolation = (node.findtext("./Interpolation") or interpolation).strip()
            extrapolation = (node.findtext("./Extrapolation") or extrapolation).strip()
    if interpolation != "LogLinear":
        raise UnsupportedSensitivityError(
            f"ORE sensitivity curve interpolation {interpolation!r} is outside this raw risk slice")
    if extrapolation.casefold() in {"y", "yes", "true", "1", "n", "no", "false", "0"}:
        # ScenarioSimMarketParameters retains ORE's deprecated boolean mapping.
        extrapolation = "FlatFwd"
    if extrapolation != "FlatFwd":
        raise UnsupportedSensitivityError(
            f"ORE sensitivity curve extrapolation {extrapolation!r} is outside this raw risk slice")
    if defaults is None and not by_curve:
        raise UnsupportedSensitivityError("ORE sensitivity market has no usable yield-curve tenors")
    indices = tuple((node.text or "").strip() for node in root.findall("./Market/Indices/Index")
                    if (node.text or "").strip())
    if len(indices) != len(set(indices)):
        raise UnsupportedSensitivityError("ORE simulation market has duplicate index names")
    return by_curve, defaults or (), extrapolation, indices


def _curve_grid(market: BuiltMarket, currency: str,
                tenors: tuple[tuple[str, ql.Period], ...]) -> OREDiscountCurveGrid:
    source = market.discount_curves[currency]
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    dates = tuple(asof + period for _name, period in tenors)
    dc = source.dayCounter()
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


def _index_curve_grid(market: BuiltMarket, index: str, source: ql.YieldTermStructure,
                      fixing_calendar: ql.Calendar,
                      tenors: tuple[tuple[str, ql.Period], ...]) -> OREIndexCurveGrid:
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    dates = tuple(asof + period for _name, period in tenors)
    dc = source.dayCounter()
    times = tuple(dc.yearFraction(asof, item) for item in dates)
    if any(not isfinite(t) or t <= 0 for t in times) or any(
            later <= earlier for earlier, later in zip(times, times[1:])):
        raise UnsupportedSensitivityError(f"ORE sensitivity dates do not form a valid {index} curve clock")
    discounts = tuple(float(source.discount(item)) for item in dates)
    if any(not isfinite(value) or value <= 0 for value in discounts):
        raise UnsupportedSensitivityError(f"ORE sensitivity grid has an invalid {index} discount factor")
    names = tuple(name for name, _period in tenors)
    return OREIndexCurveGrid(index, names, dates, times, discounts, dc,
                             fixing_calendar, bool(source.allowsExtrapolation()))


def _quantlib_curve(market: BuiltMarket, grid: OREDiscountCurveGrid | OREIndexCurveGrid,
                    discounts: Sequence[float], calendar: ql.Calendar | None = None):
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    curve = ql.DiscountCurve(
        [asof, *grid.dates], [1.0, *discounts], grid.day_counter,
        calendar if calendar is not None else ql.TARGET())
    if grid.allows_extrapolation:
        curve.enableExtrapolation()
    return curve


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
                                 required_index_names: Sequence[str]) -> ORESensitivityMarket:
    """Resample selected pricing curves on ORE's configured simulation grid.

    ORE's ScenarioSimMarket uses unadjusted ``asof + tenor`` dates, computes
    each currency's times with that source curve's day counter, and rebuilds
    log-linear discount curves with TARGET as the discount calendar. Index
    curves use the selected index's source forwarding term structure, its
    day-counter clock, and its fixing calendar. Source term structures are
    sampled at the market as-of under the configured curve coupon policy.
    """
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
            by_curve, defaults, extrapolation, configured_indices = _settings(Path(simulation_xml))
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
                grid = _curve_grid(source_market, currency, tenors)
                grids[currency] = grid
                curves[currency] = _quantlib_curve(source_market, grid, grid.discounts)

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
                grid = _index_curve_grid(source_market, index_name, source,
                                         index.fixingCalendar(), tenors)
                index_grids[index_name] = grid
                forwarding_curves[index_name] = _quantlib_curve(
                    source_market, grid, grid.discounts, grid.fixing_calendar)
            missing_grids = set(required).difference(index_grids)
            if missing_grids:
                raise UnsupportedSensitivityError(
                    f"selected trade projection {sorted(missing_grids)[0]!r} has no resolved simulation grid")
            market = replace(source_market, discount_curves=curves,
                             forwarding_curves=forwarding_curves)
            return ORESensitivityMarket(market, grids, index_grids, extrapolation)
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
    asof = ql.Date(state.market.asof.day, state.market.asof.month, state.market.asof.year)
    shift_times = tuple(grid.day_counter.yearFraction(asof, asof + ql.Period(tenor))
                        for tenor in bump.shift_tenors)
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
    curves[bump.currency] = _quantlib_curve(state.market, grid, new_discounts)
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


__all__ = ["OREDiscountCurveBump", "OREDiscountCurveGrid", "OREIndexCurveGrid", "OREFxSpotBump",
           "ORESensitivityMarket", "build_ore_sensitivity_market",
           "bump_ore_discount_curve", "bump_ore_fx_spot", "ore_discount_zero_rate"]
