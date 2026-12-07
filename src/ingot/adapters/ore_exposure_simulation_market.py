"""Pinned Exposure t0 simulation curves, distinct from today's pricing curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.curve_views import ContinuousCurveView
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly, ExposureRoleMarket


class ExposureSimulationMarketError(ValueError):
    pass


_SIMULATION_SHA256 = "bd635f6d82f62494dc23cbc52d561a5165e9d3d656bfd2f3b4b8bc6c4805ed22"
_TENORS = ("3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y")


@dataclass(frozen=True)
class ExposureSimulationMarket:
    source_sha256: str
    asof: object
    tenors: tuple[str, ...]
    selected_role: ExposureRoleMarket
    source_curve_fingerprints: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_curve_fingerprints",
                           MappingProxyType(dict(self.source_curve_fingerprints)))


def build_exposure_fra_simulation_market(market: ExposureMarketAssembly) -> ExposureSimulationMarket:
    """Sample the original source curves at ORE's simulation dates, then log-interpolate.

    This is the t0 scenario-market construction only. It does not simulate paths
    or replace the distinct curves held by ``market.roles``.
    """
    if market.entrypoint.stem != "ore_fra":
        raise ExposureSimulationMarketError("only the unchanged Exposure FRA run is supported")
    simulation = market.simulation_source
    if simulation.path.name != "simulation.xml":
        raise ExposureSimulationMarketError("unsupported Exposure simulation source selector")
    try:
        simulation.assert_unchanged()
    except ValueError as exc:
        raise ExposureSimulationMarketError(str(exc)) from exc
    if simulation.source_sha256 != _SIMULATION_SHA256:
        raise ExposureSimulationMarketError("modified or unsupported Exposure simulation.xml")
    if (simulation.curve_tenors != _TENORS
            or simulation.curve_interpolation != "LogLinear"
            or simulation.curve_extrapolation != "Y"):
        raise ExposureSimulationMarketError("unsupported Exposure simulation curve recipe")
    selected = market.roles["simulation"]
    if selected.missing:
        raise ExposureSimulationMarketError(f"simulation market dependencies missing: {selected.missing}")
    asof = ql.Date.from_date(market.asof)
    dates = (asof,) + tuple(asof + ql.Period(tenor) for tenor in _TENORS)
    cache: dict[int, ql.YieldTermStructure] = {}
    fingerprints: dict[str, tuple[float, ...]] = {}

    def sample(name: str, curve: ql.YieldTermStructure) -> ql.YieldTermStructure:
        if curve.referenceDate() != asof:
            raise ExposureSimulationMarketError(f"{name} source reference date differs from asof")
        discounts = tuple(float(curve.discount(d)) for d in dates)
        if abs(discounts[0] - 1.0) > 1e-12 or any(v <= 0 for v in discounts):
            raise ExposureSimulationMarketError(f"{name} has invalid source discounts")
        fingerprints[name] = discounts
        if id(curve) not in cache:
            sampled = ql.DiscountCurve(list(dates), list(discounts), curve.dayCounter(),
                                       ql.NullCalendar(), ql.LogLinear())
            sampled.enableExtrapolation()
            cache[id(curve)] = sampled
        return cache[id(curve)]

    discounts = {key: sample(f"discount:{key}", curve)
                 for key, curve in selected.discount_curves.items()}
    indexes = {key: sample(f"index:{key}", curve)
               for key, curve in selected.index_curves.items()}
    view = ExposureRoleMarket(selected.selector, discounts, indexes, selected.fx_spots,
                              selected.fx_volatilities, selected.missing)
    return ExposureSimulationMarket(simulation.source_sha256, market.asof,
                                    simulation.curve_tenors, view, fingerprints)


def build_exposure_fra_path_curves(market: ExposureMarketAssembly) -> dict[str, ContinuousCurveView]:
    """Pure model-clock views of the source-resampled EUR/USD discount curves."""
    sampled = build_exposure_fra_simulation_market(market)
    asof = market.asof
    result = {}
    for currency in ("EUR", "USD"):
        curve = sampled.selected_role.discount_curves[currency]
        if curve.dayCounter().name() != "Actual/365 (Fixed)":
            raise ExposureSimulationMarketError("FRA path clock requires source ACT/365F curves")
        nodes = tuple((float(t), float(df)) for t, (_, df) in zip(curve.times(), curve.nodes()))
        def time_from_date(day: date, base=asof) -> float:
            return (day - base).days / 365.0
        result[currency] = ContinuousCurveView(
            asof, "ACT/365F", "source-sampled-log-linear", nodes[-1][0],
            f"Exposure-FRA:{sampled.source_sha256}:{currency}:{sampled.source_curve_fingerprints[f'discount:{currency}']!r}",
            time_from_date, lambda t, source=curve: float(source.discount(float(t))), nodes)
    return result
