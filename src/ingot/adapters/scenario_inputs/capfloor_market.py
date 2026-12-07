"""USD cap/floor path diagnostic using source normal vols and LGM forwards.

The bounded adapter reads the raw cubic normal surface and maps the remaining
optionlet tenor onto its rolled source-term coordinate. Its LGM payment-measure
forward is a separate model convention, not native ORE scenario parity.
Projection and trade payment discounting retain separate source curve roles.
"""
from __future__ import annotations

from datetime import date, timedelta
from hashlib import sha256
from math import isfinite

import QuantLib as ql

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.adapters.product_inputs.raw_capfloor import read_raw_usd_capfloor_case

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
    from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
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
