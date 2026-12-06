"""Resolve and build one ORE Deposit/OIS curve from its declared source recipe."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market.ql_conventions import _day_counter
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_types import SelectedCurveSpec


@dataclass(frozen=True, slots=True)
class OreHelperCurveClosure:
    """Built curve and quote evidence tied to its resolved ORE recipe."""

    spec: SelectedCurveSpec
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]


def build_ore_helper_curve(
    *, asof: date, curve_id: str, curve_config_file: Path,
    conventions_file: Path, market_file: Path,
) -> OreHelperCurveClosure:
    """Resolve one role-selected curve and build its configured Deposit/OIS helpers.

    Curve and convention identifiers come from the caller's resolved market
    role and the referenced ORE files. Only helper segment types supported by
    the generic market builder are accepted.
    """
    if not isinstance(curve_id, str) or not curve_id.strip():
        raise ValueError("a resolved selected curve ID is required")
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("asof must be a calendar date")
    sources = {
        "curve_config_file": bind_source_file(curve_config_file, "curve configuration"),
        "conventions_file": bind_source_file(conventions_file, "conventions"),
        "market_file": bind_source_file(market_file, "market quote source"),
    }
    source_request = SimpleNamespace(
        curve_config_file=sources["curve_config_file"].path,
        conventions_file=sources["conventions_file"].path)
    specs = resolve_curve_specs(source_request, {curve_id})
    spec = specs[curve_id]
    if (spec.zero_convention is not None or not spec.helper_segments
            or any(segment.segment_type not in {"Deposit", "OIS"}
                   for segment in spec.helper_segments)):
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} is outside the resolved Deposit/OIS builder")
    if spec.extrapolation_method != "ContinuousForward":
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} uses unsupported extrapolation "
            f"{spec.extrapolation_method!r}")

    requested = {item.quote_id: item for item in spec.quote_specs}
    quotes: dict[str, float] = {}
    for line in sources["market_file"].contents.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError("ORE market quote rows require date, ID, and value")
        day, quote_id, raw = fields
        if quote_id not in requested:
            continue
        if day != asof.strftime("%Y%m%d") or quote_id in quotes:
            raise UnsupportedInputError(f"selected quote {quote_id!r} has wrong date or is duplicated")
        try:
            value = float(raw)
        except ValueError as exc:
            raise UnsupportedInputError(f"selected quote {quote_id!r} is invalid") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"selected quote {quote_id!r} is nonfinite")
        quotes[quote_id] = value
    missing = {key for key, item in requested.items() if key not in quotes and not item.optional}
    if missing:
        raise UnsupportedInputError(f"missing selected ORE helper quote(s): {sorted(missing)}")
    curve, pillars = build_helper_curve_with_evidence(asof, spec, quotes)
    dates = tuple(curve.dates())
    curve = DiscountCurveNodes.from_quantlib(
        dates, tuple(float(curve.discount(day)) for day in dates),
    ).to_quantlib(_day_counter(spec.day_counter), extrapolate=spec.extrapolate)
    return OreHelperCurveClosure(
        spec, curve, pillars,
        tuple((name, source.sha256) for name, source in sources.items()))


__all__ = ["OreHelperCurveClosure", "build_ore_helper_curve"]
