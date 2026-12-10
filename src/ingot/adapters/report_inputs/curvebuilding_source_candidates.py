"""Source-driven candidates using existing CCS and direct-zero builders."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_types import CcsYieldRecipe
from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import (
    _compounding,
    _frequency,
    _period,
    _required_text,
    _unique_id,
    read_quotes,
)
from ingot.market.ql_conventions import _bday, _day_counter, _source_calendar
from ingot.ore_definitions.curves import UnsupportedCurvesReport
from ingot.market_types import ResolvedMarketRole
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _reference


def _source_bytes(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedCurvesReport(f"{label} must be a regular raw source file")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise UnsupportedCurvesReport(f"{label} is unavailable") from exc


def discount_ratio_references(node: ET.Element) -> tuple[str, str, str] | None:
    """Resolve a DiscountRatio node's configured Yield dependencies."""
    segments = node.findall("./Segments/*")
    if len(segments) != 1 or segments[0].tag != "DiscountRatio":
        return None
    if (segments[0].findtext("Type") or "").strip() != "Discount Ratio":
        return None
    references = []
    for tag in ("BaseCurve", "NumeratorCurve", "DenominatorCurve"):
        source = segments[0].find(tag)
        if source is None:
            raise UnsupportedCurvesReport(f"DiscountRatio is missing {tag}")
        currency = (source.get("currency") or "").strip()
        curve_id = (source.text or "").strip()
        if not currency or not curve_id:
            raise UnsupportedCurvesReport(f"DiscountRatio {tag} needs currency and curve ID")
        references.append(f"Yield/{currency}/{curve_id}")
    if len(set(references)) != 3:
        raise UnsupportedCurvesReport("DiscountRatio dependencies must be distinct")
    return tuple(references)


def ratio_cross_currency_ids(curves: Mapping[str, ET.Element]) -> set[str]:
    cross_ids = {
        curve_id for curve_id, node in curves.items()
        if node.findall("./Segments/CrossCurrency")
    }
    result: set[str] = set()
    for node in curves.values():
        references = discount_ratio_references(node)
        if references is None:
            continue
        for reference in references:
            parsed = _reference(reference)
            if parsed is not None and parsed[1] in cross_ids:
                result.add(parsed[1])
    return result


def secondary_dependency_ids(node: ET.Element) -> tuple[str, ...] | None:
    segments = node.findall("./Segments/*")
    if len(segments) != 1:
        return None
    segment = segments[0]
    if segment.tag == "ZeroSpread" and (segment.findtext("Type") or "").strip() == "Zero Spread":
        curve_id = (segment.findtext("ReferenceCurve") or "").strip()
        return (curve_id,) if curve_id else None
    if segment.tag == "Simple" and (segment.findtext("Type") or "").strip() == "BMA Basis Swap":
        discount = (node.findtext("DiscountCurve") or "").strip()
        projection = (segment.findtext("ProjectionCurve") or "").strip()
        return (discount or projection, projection) if projection else None
    return None


def is_bma_curve(node: ET.Element) -> bool:
    segment = node.find("./Segments/Simple")
    return segment is not None and (segment.findtext("Type") or "").strip() == "BMA Basis Swap"


def supports_ccs_source_recipe(node: ET.Element) -> bool:
    supported = {
        "Deposit", "OIS", "FRA", "Swap", "Tenor Basis Swap",
        "Tenor Basis Two Swaps", "BMA Basis Swap", "Average OIS",
    }
    segments = node.findall("./Segments/*")
    return bool(segments) and all(
        segment.tag in {"Simple", "TenorBasis", "AverageOIS"}
        and (segment.findtext("Type") or "").strip() in supported
        for segment in segments
    )


def _source_spots(
    nodes: Mapping[str, ET.Element], references: tuple[str, ...],
    role: ResolvedMarketRole, market_data: Path, asof: date,
) -> dict[str, CcsFxSpot]:
    selected: dict[str, str] = {}
    for reference in references:
        node = nodes.get(reference.rsplit("/", 1)[-1])
        if node is None:
            continue
        for segment in node.findall("./Segments/CrossCurrency"):
            quote_id = (segment.findtext("SpotRate") or "").strip()
            parts = quote_id.split("/")
            if len(parts) != 4 or parts[:2] != ["FX", "RATE"] or not all(parts[2:]):
                raise UnsupportedCurvesReport("selected cross-currency curve has an invalid spot quote")
            pair = "".join(parts[2:])
            spot_reference = f"FX/{parts[2]}/{parts[3]}"
            if role.objects["FxSpots"].values.get(pair) != spot_reference:
                raise UnsupportedCurvesReport(
                    f"selected spot {spot_reference!r} differs from the raw market role mapping")
            previous = selected.setdefault(spot_reference, quote_id)
            if previous != quote_id:
                raise UnsupportedCurvesReport("one selected FX spot maps to multiple raw quotes")
    values = read_quotes(_source_bytes(market_data, "marketDataFile"), set(selected.values()), asof)
    return {
        reference: CcsFxSpot(reference, "".join(reference.split("/")[1:]), quote_id, values[quote_id])
        for reference, quote_id in selected.items()
    }


def build_ccs_candidate(
    reference: str, *, asof: date, curve_config: Path, conventions: Path,
    market_data: Path, fixings: Path | None, available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
) -> CcsYieldRecipe:
    """Build one selected raw curve with the established CCS market recipe."""
    return build_ccs_source_yield_curve(
        reference=reference,
        asof=asof,
        curve_config_file=curve_config,
        conventions_file=conventions,
        market_file=market_data,
        fixings_file=fixings,
        available_curves=available_curves,
        selected_spots=selected_spots,
    )


def build_direct_zero_candidate(
    curve_id: str, node: ET.Element, *, conventions_path: Path,
    market_data_path: Path, asof: date,
) -> tuple[ql.YieldTermStructure, int, float]:
    """Build an ORE Direct/Zero curve from its configured raw zero quotes."""
    currency = _required_text(node, "Currency", curve_id)
    segments = node.findall("./Segments/Direct")
    if len(segments) != 1 or len(node.findall("./Segments/*")) != 1:
        raise UnsupportedCurvesReport("direct zero curve requires one Direct segment")
    segment = segments[0]
    if _required_text(segment, "Type", curve_id) != "Zero":
        raise UnsupportedCurvesReport("selected Direct segment is not a Zero curve")
    convention_id = _required_text(segment, "Conventions", curve_id)
    try:
        convention_root = ET.fromstring(_source_bytes(conventions_path, "conventionsFile"))
    except ET.ParseError as exc:
        raise UnsupportedCurvesReport("raw conventions XML is invalid") from exc
    convention = _unique_id(convention_root, "Zero", convention_id)
    quote_dc_name = _required_text(convention, "DayCounter", convention_id)
    if _required_text(convention, "TenorBased", convention_id).casefold() != "true":
        raise UnsupportedCurvesReport("direct zero builder requires tenor-based source conventions")
    compounding = _compounding((convention.findtext("Compounding") or "Continuous").strip())
    frequency = _frequency((convention.findtext("CompoundingFrequency") or "Annual").strip())
    quote_dc = _day_counter(quote_dc_name)
    curve_dc = _day_counter((node.findtext("YieldCurveDayCounter") or "A365").strip())
    variable = (node.findtext("InterpolationVariable") or "Discount").strip()
    method = (node.findtext("InterpolationMethod") or "LogLinear").strip()
    if variable != "Discount" or method != "LogLinear":
        raise UnsupportedCurvesReport("direct zero builder supports configured Discount/LogLinear interpolation")
    if (node.findtext("ExcludeT0FromInterpolation") or "false").strip().casefold() in {"true", "yes", "1", "y"}:
        raise UnsupportedCurvesReport("direct zero builder does not support excluding t0 from interpolation")
    extrapolate = (node.findtext("Extrapolation") or "true").strip().casefold()
    if extrapolate not in {"true", "yes", "1", "y", "false", "no", "0", "n"}:
        raise UnsupportedCurvesReport("direct zero curve has invalid Extrapolation")
    if (node.findtext("ExtrapolationMethod") or "ContinuousForward").strip() != "ContinuousForward":
        raise UnsupportedCurvesReport("direct zero builder requires ContinuousForward extrapolation")

    quote_keys = tuple((entry.text or "").strip() for entry in segment.findall("./Quotes/Quote"))
    if not quote_keys or len(set(quote_keys)) != len(quote_keys) or any(not key for key in quote_keys):
        raise UnsupportedCurvesReport("direct zero curve has missing or duplicate quote IDs")
    values = read_quotes(_source_bytes(market_data_path, "marketDataFile"), set(quote_keys), asof)
    tenor_calendar_name = _required_text(convention, "TenorCalendar", convention_id)
    tenor_calendar = _source_calendar(tenor_calendar_name)
    spot_lag = int((convention.findtext("SpotLag") or "0").strip())
    if spot_lag < 0:
        raise UnsupportedCurvesReport("direct zero convention has a negative SpotLag")
    spot_calendar_name = (convention.findtext("SpotCalendar") or tenor_calendar_name).strip()
    spot_calendar = _source_calendar(spot_calendar_name)
    if tenor_calendar is None or spot_calendar is None:
        raise UnsupportedCurvesReport("direct zero tenor and spot calendars are required")
    roll = _bday(_required_text(convention, "RollConvention", convention_id))
    eom_raw = (convention.findtext("EOM") or "false").strip().casefold()
    if eom_raw not in {"true", "yes", "1", "y", "false", "no", "0", "n"}:
        raise UnsupportedCurvesReport("direct zero convention has invalid EOM")
    eom = eom_raw in {"true", "yes", "1", "y"}
    asof_ql = ql.Date.from_date(asof)
    spot_date = spot_calendar.advance(asof_ql, spot_lag, ql.Days) if spot_lag else asof_ql
    rows = []
    for key in quote_keys:
        parts = key.split("/")
        if (len(parts) != 6 or parts[:4] != ["ZERO", "RATE", currency, curve_id]
                or parts[4] != quote_dc_name):
            raise UnsupportedCurvesReport(f"direct zero quote {key!r} disagrees with its source curve")
        try:
            tenor = _period(parts[5])
        except ValueError as exc:
            raise UnsupportedCurvesReport(f"direct zero quote {key!r} has an unsupported tenor") from exc
        maturity = tenor_calendar.advance(spot_date, tenor, roll, eom)
        if maturity <= asof_ql:
            raise UnsupportedCurvesReport(f"direct zero quote {key!r} resolves at or before as-of")
        rows.append((maturity, key, values[key]))
    rows.sort(key=lambda row: (row[0], row[1]))
    if len({row[0] for row in rows}) != len(rows):
        raise UnsupportedCurvesReport("direct zero quotes resolve to duplicate dates")

    dates = [asof_ql]
    discounts = [1.0]
    for maturity, _, rate in rows:
        time = quote_dc.yearFraction(asof_ql, maturity)
        discounts.append(float(ql.InterestRate(rate, quote_dc, compounding, frequency).discountFactor(time)))
        dates.append(maturity)
    curve = ql.DiscountCurve(dates, discounts, curve_dc)
    if extrapolate in {"true", "yes", "1", "y"}:
        curve.enableExtrapolation()
    residuals = tuple(
        float(curve.zeroRate(day, quote_dc, compounding, frequency, True).rate()) - rate
        for day, (_, _, rate) in zip(dates[1:], rows)
    )
    if any(not isfinite(value) for value in residuals):
        raise UnsupportedCurvesReport("direct zero curve returned nonfinite quote repricing")
    return curve, len(rows), max((abs(value) for value in residuals), default=0.0)


def build_missing_candidates(
    *, direct_zero_ids: Mapping[str, str], source_curve_ids: Mapping[str, str],
    curve_config: Mapping[str, ET.Element], selected: tuple[tuple[str, str, str], ...],
    pricing_role: ResolvedMarketRole, actual_curve_config_path: Path,
    conventions_path: Path, market_data_path: Path, fixings_path: Path | None,
    asof: date, existing: Mapping[str, ql.YieldTermStructure],
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str], dict[str, tuple[int, float]]]:
    """Build selected direct-zero and remaining supported CCS source candidates."""
    built: dict[str, ql.YieldTermStructure] = {}
    blockers: dict[str, str] = {}
    residuals: dict[str, tuple[int, float]] = {}
    for reference, curve_id in direct_zero_ids.items():
        try:
            curve, count, maximum = build_direct_zero_candidate(
                curve_id, curve_config[curve_id], conventions_path=conventions_path,
                market_data_path=market_data_path, asof=asof,
            )
            built[reference] = curve
            residuals[reference] = (count, maximum)
        except (UnsupportedCurvesReport, ValueError, RuntimeError) as exc:
            blockers[reference] = f"configured Direct/Zero builder failed: {exc}"

    spots: dict[str, CcsFxSpot] = {}
    if source_curve_ids:
        try:
            spots = _source_spots(
                curve_config, tuple(source_curve_ids), pricing_role, market_data_path, asof
            )
        except (UnsupportedCurvesReport, ValueError, RuntimeError) as exc:
            for reference, curve_id in source_curve_ids.items():
                if curve_config[curve_id].findall("./Segments/CrossCurrency"):
                    blockers[reference] = f"selected cross-currency spot binding failed: {exc}"

    available = {
        reference: curve for _, _, reference in selected
        if (curve := existing.get(reference)) is not None
    }
    available.update(built)
    for reference in source_curve_ids:
        if reference in blockers:
            continue
        try:
            recipe = build_ccs_candidate(
                reference, asof=asof, curve_config=actual_curve_config_path,
                conventions=conventions_path, market_data=market_data_path,
                fixings=fixings_path, available_curves=available, selected_spots=spots,
            )
            built[reference] = recipe.curve
            available[reference] = recipe.curve
            residuals[reference] = (
                len(recipe.pillars), max(abs(pillar.residual) for pillar in recipe.pillars)
            )
        except (UnsupportedCurvesReport, ValueError, RuntimeError, ArithmeticError) as exc:
            blockers[reference] = f"configured source curve builder failed: {exc}"
    return built, blockers, residuals


__all__ = [
    "build_missing_candidates", "discount_ratio_references", "is_bma_curve",
    "ratio_cross_currency_ids", "secondary_dependency_ids", "supports_ccs_source_recipe",
]
