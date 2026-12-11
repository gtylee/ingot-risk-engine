"""Resolve and build ORE deposit, OIS, FRA, and swap helper recipes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.conventions.indices import resolve_index
from ingot.adapters.market_inputs.ore_market_csv import _date as _ore_date, _tokens as _ore_tokens
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.market.curves import build_helper_curve_with_evidence
from ingot.market.ql_conventions import _day_counter
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_types import SelectedCurveSpec


@dataclass(frozen=True, slots=True)
class OreHelperCurveClosure:
    """Built curve and quote evidence tied to its resolved ORE recipe."""

    spec: SelectedCurveSpec
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    source_sha256: tuple[tuple[str, str], ...]
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()


def build_ore_helper_curve(
    *, asof: date, curve_id: str, curve_config_file: Path,
    conventions_file: Path, market_file: Path,
    dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None,
    segment_types: Sequence[str] | None = None,
    capture_cashflows: bool = False,
    at_par_coupons: bool = True,
    fixings_file: Path | None = None,
) -> OreHelperCurveClosure:
    """Resolve one role-selected curve and build its configured helper segments.

    Curve and convention identifiers come from the caller's resolved market
    role and referenced ORE files. Optional ``segment_types`` permits a caller
    with a specialized second segment (for example a tenor-basis recipe) to
    build only an explicitly named supported subset.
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
    if fixings_file is not None:
        sources["fixing_data_file"] = bind_source_file(fixings_file, "calibration fixing source")
    source_request = SimpleNamespace(
        curve_config_file=sources["curve_config_file"].path,
        conventions_file=sources["conventions_file"].path,
        use_at_par_coupons_curves=at_par_coupons,
        fixing_data_file=(sources["fixing_data_file"].path if fixings_file is not None else None))
    specs = resolve_curve_specs(source_request, {curve_id})
    spec = specs[curve_id]
    available_types = {"Deposit", "OIS", "FRA", "Swap", "Future", "Average OIS",
                       "Tenor Basis Swap"}
    if (spec.calibration_fixing_sha256 is not None
            and (fixings_file is None or spec.calibration_fixing_sha256 != sources["fixing_data_file"].sha256)):
        raise UnsupportedInputError("calibration fixing source changed during helper resolution")
    if spec.zero_convention is not None or not spec.helper_segments:
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} is outside the resolved helper-curve builder")
    if spec.extrapolation_method != "ContinuousForward":
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} uses unsupported extrapolation "
            f"{spec.extrapolation_method!r}")

    dependencies = dict(dependency_curves or {})
    dependency_specs = {}
    external_projection_ids = {
        projection_id for segment in spec.helper_segments
        if segment.segment_type == "Tenor Basis Swap"
        for projection_id in (segment.projection_curve_pay, segment.projection_curve_receive)
        if projection_id and projection_id != curve_id
    }
    if spec.discount_curve_id and spec.discount_curve_id != curve_id:
        external_projection_ids.add(spec.discount_curve_id)
    if external_projection_ids:
        dependency_specs = resolve_curve_specs(
            source_request, {curve_id, *external_projection_ids})
        if any(dependency_specs[item].currency != spec.currency
               for item in external_projection_ids):
            raise UnsupportedInputError(
                f"curve {curve_id!r} projection or discount dependency currency differs from the curve")
    if set(dependencies) - external_projection_ids:
        raise UnsupportedInputError("helper curve received an unselected dependency curve")
    requested_types = (tuple(segment_types) if segment_types is not None else
                       tuple(sorted({segment.segment_type for segment in spec.helper_segments})))
    if (not requested_types or len(requested_types) != len(set(requested_types))
            or any(item not in available_types for item in requested_types)):
        raise UnsupportedInputError("requested helper segment subset is invalid or unsupported")
    selected_segments = tuple(segment for segment in spec.helper_segments
                              if segment.segment_type in requested_types)
    if (not selected_segments
            or {segment.segment_type for segment in selected_segments} != set(requested_types)):
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} lacks requested helper segment types")
    for segment in selected_segments:
        if segment.projection_curve and segment.projection_curve != curve_id:
            raise UnsupportedInputError(
                f"{segment.segment_type} segment on {curve_id!r} references unsupported "
                f"projection curve {segment.projection_curve!r}")
    if (any(segment.segment_type in {"Swap","Average OIS"} for segment in selected_segments)
            and spec.discount_curve_id is not None
            and spec.discount_curve_id != curve_id
            and spec.discount_curve_id not in dependencies):
        raise UnsupportedInputError(
            f"curve {curve_id!r} requires dependency curve {spec.discount_curve_id!r}")
    requested_ids = {quote_id for segment in selected_segments for quote_id in segment.quote_ids}
    requested = {item.quote_id: item for item in spec.quote_specs
                 if item.quote_id in requested_ids}
    build_spec = replace(spec, helper_segments=selected_segments,
                         quote_specs=tuple(requested.values()))
    quotes: dict[str, float] = {}
    for line in sources["market_file"].contents.decode("utf-8").splitlines():
        fields = _ore_tokens(line.partition("#")[0])
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError("ORE market quote rows require date, ID, and value")
        day, quote_id, raw = fields
        if quote_id not in requested:
            continue
        try:
            quote_date = _ore_date(day)
        except ValueError as exc:
            raise UnsupportedInputError(f"selected quote {quote_id!r} has invalid date") from exc
        if quote_date != asof:
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise UnsupportedInputError(f"selected quote {quote_id!r} is invalid") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"selected quote {quote_id!r} is nonfinite")
        # ORE CSVLoader keeps the first market datum for a date/name pair.
        quotes.setdefault(quote_id, value)
    missing = {key for key, item in requested.items() if key not in quotes and not item.optional}
    if missing:
        raise UnsupportedInputError(f"missing selected ORE helper quote(s): {sorted(missing)}")
    overnight_basis = tuple(
        segment for segment in selected_segments
        if segment.segment_type == "Tenor Basis Swap" and segment.tenor_basis is not None
        and resolve_index(segment.tenor_basis.pay_index).overnight
    )
    if overnight_basis:
        if (len(overnight_basis) != 1 or sum(
                segment.segment_type == "Tenor Basis Swap" for segment in selected_segments) != 1):
            raise UnsupportedInputError("selected curve has an ambiguous overnight tenor-basis recipe")
        basis = overnight_basis[0]
        required = {basis.projection_curve_receive}
        if spec.discount_curve_id and spec.discount_curve_id != curve_id:
            required.add(spec.discount_curve_id)
        if set(dependencies) != required:
            raise UnsupportedInputError(
                f"selected overnight tenor-basis curve requires source dependencies {sorted(required)}")
        from ingot.market_builders.compounded_tenor_basis_curve import (
            build_compounded_tenor_basis_curve,
        )
        result = build_compounded_tenor_basis_curve(
            asof, build_spec, quotes, dependencies,
            capture_cashflows=capture_cashflows)
        if capture_cashflows:
            curve, pillars, cashflows = result
        else:
            curve, pillars = result
            cashflows = ()
        return OreHelperCurveClosure(
            spec, curve, pillars,
            tuple((name, source.sha256) for name, source in sources.items()),
            tuple(cashflows),
        )
    if capture_cashflows:
        closure = build_helper_curve_with_cashflows(
            asof, build_spec, quotes, dependency_curves=dependencies)
        return OreHelperCurveClosure(
            spec, closure.curve, closure.pillars,
            tuple((name, source.sha256) for name, source in sources.items()),
            closure.cashflows,
        )
    curve, pillars = build_helper_curve_with_evidence(
        asof, build_spec, quotes, dependency_curves=dependencies)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = ql.Date.from_date(asof)
    try:
        dates = tuple(curve.dates())
        curve = DiscountCurveNodes.from_quantlib(
            dates, tuple(float(curve.discount(day)) for day in dates),
        ).to_quantlib(_day_counter(spec.day_counter), extrapolate=spec.extrapolate)
    finally:
        settings.evaluationDate = previous
    return OreHelperCurveClosure(
        spec, curve, pillars,
        tuple((name, source.sha256) for name, source in sources.items()))


__all__ = ["OreHelperCurveClosure", "build_ore_helper_curve"]
