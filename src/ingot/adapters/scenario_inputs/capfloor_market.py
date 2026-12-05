"""USD cap/floor path diagnostic using source normal vols and LGM forwards.

The bounded adapter reads the raw cubic normal surface and maps the remaining
optionlet tenor onto its rolled source-term coordinate. Its LGM payment-measure
forward is a separate model convention, not native ORE scenario parity.
Projection and trade payment discounting retain separate source curve roles.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from math import erf, isfinite, sqrt
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql
import xml.etree.ElementTree as ET

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView, curve_fingerprint
from ingot.products.raw_capfloor import RawUsdCapFloorCase
from ingot.exposure import TradeMarkCube
from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              model_spec_fingerprint, parameter_fingerprint)
from ingot.scenario_identity import canonical_day_counter
from ingot.scenario_identity import ScenarioIdentity

Curve = ContinuousCurveView | ModelClockCurveView
from ingot.adapters.scenario_inputs.capfloor_types import CapFloorPathValues

def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())

def _model_clock_view(curve: ql.YieldTermStructure, asof: date,
                      role: str, source_digest: str) -> ModelClockCurveView:
    """Retain a selected QL source curve on the canonical ACT/365F clock."""
    if curve.referenceDate() != ql.Date.from_date(asof):
        raise ValueError(f"{role} curve reference date differs from raw Exposure as-of")
    dates = tuple(_pydate(node[0]) for node in curve.nodes())
    discounts = tuple(float(node[1]) for node in curve.nodes())
    times = tuple(float(value) for value in curve.times())
    if (not dates or len(dates) != len(discounts) or len(dates) != len(times)
            or dates[0] != asof or discounts[0] != 1.0):
        raise ValueError(f"{role} source curve has invalid dated nodes")
    day_counter = curve.dayCounter()
    q_asof = ql.Date.from_date(asof)
    def source_time(day: date) -> float:
        return float(day_counter.yearFraction(q_asof, ql.Date.from_date(day)))
    source_knots = tuple(zip(times, discounts))
    provenance = f"market:{role}:{sha256(repr((source_digest,dates,source_knots)).encode()).hexdigest()}"
    source = ContinuousCurveView(asof, day_counter.name(), "LogLinearDiscount",
        float(curve.maxTime()), provenance, source_time,
        lambda time: float(curve.discount(float(time), True)), source_knots)
    return ModelClockCurveView(source, tuple(zip(dates,discounts)), "ACT/365F")

def exposure_capfloor_scenario_curves(assembly, dates) -> tuple[Curve,Curve]:
    """Build role-bound USD-IN-EUR discount and USD3M projection views.

    The exact mappings must come from the pricing selector in the checked raw
    Exposure assembly. Their date nodes and interpolation are inherited from
    those selected QL curves, then clock-mapped to ACT/365F for LGM paths.
    """
    from ingot.market_builders.exposure_assembly import ExposureMarketAssembly
    from ingot.products.raw_capfloor import read_raw_usd_capfloor_case
    if not isinstance(assembly, ExposureMarketAssembly) or "CapFloor" not in assembly.product_types:
        raise TypeError("source-bound Exposure cap/floor market assembly required")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    if assembly.asof != case.asof or assembly.cubic_optionlet_diagnostic is None:
        raise ValueError("Exposure assembly lacks matching source cap/floor surface")
    pricing = assembly.roles.get("pricing")
    if pricing is None:
        raise ValueError("selected pricing market role is required")
    discount_mapping = pricing.selector.objects.get("DiscountingCurves")
    projection_mapping = pricing.selector.objects.get("IndexForwardingCurves")
    if (discount_mapping is None or projection_mapping is None
            or discount_mapping.values.get("USD") != "Yield/USD/USD-IN-EUR"
            or projection_mapping.values.get("USD-LIBOR-3M") != "Yield/USD/USD3M"
            or case.pricing_discount_curve_id != "Yield/USD/USD-IN-EUR"
            or case.projection_curve_id != "Yield/USD/USD3M"):
        raise ValueError("pricing role must select USD-IN-EUR discount and USD3M projection")
    if ("USD" not in pricing.discount_curves
            or "USD-LIBOR-3M" not in pricing.index_curves):
        raise ValueError("selected pricing market lacks USD curves")
    dates = tuple(dates)
    if not dates or dates[0] != case.asof or any(b <= a for a,b in zip(dates,dates[1:])):
        raise ValueError("scenario curve dates must increase from original Exposure as-of")
    digest = repr(sorted(assembly.source_sha256.items()))
    discount = _model_clock_view(pricing.discount_curves["USD"],case.asof,
                                  "USD-IN-EUR",digest)
    projection = _model_clock_view(pricing.index_curves["USD-LIBOR-3M"],case.asof,
                                    "USD3M",digest)
    for curve in (discount,projection):
        for day in dates:
            curve.discount_date(day)
    return discount,projection

def _bachelier(forward: np.ndarray, strike: float, stddev: float, call: bool) -> np.ndarray:
    if stddev <= 0:
        return np.maximum(forward-strike,0.0) if call else np.maximum(strike-forward,0.0)
    z = (forward-strike)/stddev
    cdf = .5*(1.0+np.vectorize(erf)(z/sqrt(2.0)))
    density = np.exp(-.5*z*z)/sqrt(2.0*np.pi)
    return ((forward-strike)*cdf+stddev*density if call
            else (strike-forward)*(1.0-cdf)+stddev*density)

def _source_capfloor_vol_decay(case: RawUsdCapFloorCase) -> tuple[Path,str]:
    """Read the selected simulation config's cap/floor volatility decay mode."""
    ore_path = case.source_paths[0]
    root = ET.parse(ore_path).getroot()
    analytics = root.findall("./Analytics/Analytic[@type='simulation']")
    if len(analytics) != 1:
        raise ValueError("one selected simulation analytic is required for cap/floor vol decay")
    analytic = analytics[0]
    active = analytic.findall("./Parameter[@name='active']")
    selected = analytic.findall("./Parameter[@name='simulationConfigFile']")
    if (len(active) != 1 or (active[0].text or "").strip().upper() != "Y"
            or len(selected) != 1 or not (selected[0].text or "").strip()):
        raise ValueError("active simulation analytic must select one simulation config")
    filename = (selected[0].text or "").strip()
    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("simulationConfigFile must be a file in the selected raw Input directory")
    simulation_path = (ore_path.parent / filename).resolve()
    if simulation_path.parent != ore_path.parent.resolve() or not simulation_path.is_file():
        raise ValueError("selected simulation config must resolve within the raw Input directory")
    simulation = ET.parse(simulation_path).getroot()
    vol_groups = simulation.findall(".//CapFloorVolatilities")
    if len(vol_groups) != 1:
        raise ValueError("one cap/floor volatility simulation config is required")
    decay_nodes = vol_groups[0].findall("./ReactionToTimeDecay")
    if len(decay_nodes) != 1 or not (decay_nodes[0].text or "").strip():
        raise ValueError("one explicit cap/floor ReactionToTimeDecay is required")
    return simulation_path, (decay_nodes[0].text or "").strip()

def _constant_variance_source_vol(surface, asof: date, observation: date,
                                  fixing: date, strike: float,
                                  decay_mode: str) -> float:
    """Query the raw source surface using ConstantVariance remaining tenor.

    QuantExt DynamicOptionletVolatilityStructure forwards ``optionTime``
    directly to its source surface in ``volatilityImpl``. Therefore the raw
    source query is ``asof + (fixing - observation)``, not the original
    contractual fixing date. The Bachelier standard deviation also uses the
    remaining time from observation to fixing.

    This implements only the source-volatility decay convention for the USD
    diagnostic, not full native scenario valuation. Other decay modes are
    rejected rather than silently treated as ConstantVariance.
    """
    if not asof <= observation < fixing:
        raise ValueError("dynamic normal vol needs an observation before its fixing")
    if decay_mode != "ConstantVariance":
        raise ValueError("USD cap/floor path diagnostic supports ConstantVariance decay only")
    remaining = fixing - observation
    source_expiry = asof + timedelta(days=remaining.days)
    return float(surface.volatility(source_expiry,strike,extrapolate=True))
