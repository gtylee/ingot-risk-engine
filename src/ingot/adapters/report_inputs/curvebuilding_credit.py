"""Raw-selected credit series for the pinned CurveBuilding report."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import _period
from ingot.adapters.ore_credit_input import parse_spread_cds_inputs
from ingot.adapters.market_inputs.credit_quote_index import CreditQuoteIndex, selected_curve_quote_keys
from ingot.adapters.report_inputs.curvebuilding_credit_benchmark import build_benchmark_series
from ingot.credit.bootstrap import (
    SpreadCdsHelperSemantics,
    bootstrap_spread_cds,
)
from ingot.conventions.daycounts import day_counter
from ingot.credit.term_structures import build_hazard_rate_curve
from ingot.market_types import ResolvedMarketRole


class _CreditSourceError(ValueError):
    pass


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _required(node: ET.Element, field: str, label: str) -> str:
    value = (node.findtext(field) or "").strip()
    if not value:
        raise _CreditSourceError(f"{label} requires {field}")
    return value


def _unique(node: ET.Element, label: str) -> None:
    tags = [child.tag for child in node]
    if len(tags) != len(set(tags)):
        raise _CreditSourceError(f"{label} has duplicate fields")


def _enabled(node: ET.Element) -> bool:
    raw = (node.findtext("Extrapolation") or "true").strip().casefold()
    if raw not in {"true", "false"}:
        raise _CreditSourceError("invalid Extrapolation flag")
    return raw == "true"


def _reference(reference: str) -> tuple[str, str]:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Default" or not parts[1] or not parts[2]:
        raise _CreditSourceError("selected credit reference must be Default/<currency>/<curveId>")
    return parts[1], parts[2]


def _default_nodes(raw: bytes) -> dict[str, ET.Element]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise _CreditSourceError("invalid raw DefaultCurve configuration") from exc
    if root.tag != "CurveConfiguration":
        raise _CreditSourceError("CurveConfiguration root is required")
    result: dict[str, ET.Element] = {}
    for node in root.findall("./DefaultCurves/DefaultCurve"):
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id or curve_id in result:
            raise _CreditSourceError("raw DefaultCurve IDs are empty or duplicated")
        result[curve_id] = node
    return result


def _selected_names(role: ResolvedMarketRole, selected: tuple[tuple[str, str, str], ...]) -> None:
    mappings = role.objects["DefaultCurves"].values
    for item_role, name, reference in selected:
        if item_role != "credit" or mappings.get(name) != reference:
            raise _CreditSourceError(f"selected default curve differs from resolved {role.role} market role")


def _spread_series(
    node: ET.Element, *, currency: str, curve_id: str, curve_config: bytes,
    conventions: bytes, market_quotes: CreditQuoteIndex, asof: date,
    pricing_role: ResolvedMarketRole, yields: Mapping[str, ql.YieldTermStructure],
    grid: tuple[tuple[str, date], ...],
) -> tuple[tuple[float, ...], tuple[int, float]]:
    allowed = {"CurveId", "CurveDescription", "Currency", "Type", "DiscountCurve", "DayCounter",
               "RecoveryRate", "Quotes", "Conventions", "Extrapolation"}
    if {child.tag for child in node} - allowed:
        raise _CreditSourceError("unsupported SpreadCDS field")
    configured = _required(node, "DiscountCurve", curve_id)
    if node.findtext("Currency", "").strip() != currency:
        raise _CreditSourceError("selected currency differs from SpreadCDS configuration")
    selected_references = set()
    for section in ("YieldCurves", "IndexForwardingCurves"):
        selected_references.update(pricing_role.objects[section].values.values())
    if configured not in selected_references or configured not in yields:
        raise _CreditSourceError(f"SpreadCDS discount curve {configured} is not selected and built")
    recovery = _required(node, "RecoveryRate", curve_id).split("/")
    if len(recovery) != 5 or recovery[0:2] != ["RECOVERY_RATE", "RATE"]:
        raise _CreditSourceError("SpreadCDS recovery quote key is malformed")
    parsed = parse_spread_cds_inputs(
        asof=asof, curve_id=curve_id, obligor=recovery[2],
        curveconfig_xml=curve_config.decode("utf-8"),
        conventions_xml=conventions.decode("utf-8"), market_text=market_quotes.text,
        market_index=market_quotes,
    )
    source_digest = sha256("\n".join(
        f"{name}:{digest}" for name, digest in parsed.source_digests
    ).encode()).hexdigest()
    # Use ORE's helper schedule, as-of trade date, and midpoint clean-spread
    # convention; QuantLib 1.44's default helper has different trade semantics.
    result = bootstrap_spread_cds(
        parsed,
        discount_curves={configured: ql.YieldTermStructureHandle(yields[configured])},
        discount_source_digests={configured: source_digest},
        validate_instruments=False,
        helper_semantics=SpreadCdsHelperSemantics.ORE,
    )
    # ORE copies SpreadCDS pillar survivals into a LogLinear survival curve.
    # The typed bootstrap sampler applies the same interpolation; HazardRate
    # definitions use the separate backward-flat hazard builder below.
    survival = result.survival(tuple(day for _, day in grid), obligor=parsed.obligor)
    return survival, (len(result.quote_residuals), max(abs(value) for value in result.quote_residuals))


def _cds_calendar(conventions: bytes, convention_id: str) -> ql.Calendar:
    try:
        root = ET.fromstring(conventions)
    except ET.ParseError as exc:
        raise _CreditSourceError("invalid raw conventions XML") from exc
    if root.tag != "Conventions":
        raise _CreditSourceError("Conventions root is required")
    nodes = [item for item in root.findall("./CDS") if item.findtext("Id") == convention_id]
    if len(nodes) != 1:
        raise _CreditSourceError("selected CDS calendar convention is missing or duplicated")
    _unique(nodes[0], "CDS convention")
    name = _required(nodes[0], "Calendar", convention_id)
    if name == "WeekendsOnly":
        return ql.WeekendsOnly()
    if name == "TARGET":
        return ql.TARGET()
    if name == "US":
        return ql.UnitedStates(ql.UnitedStates.Settlement)
    if name == "UK":
        return ql.UnitedKingdom()
    raise _CreditSourceError(f"unsupported CDS calendar {name!r}")


def _hazard_series(
    node: ET.Element, *, currency: str, curve_id: str, conventions: bytes,
    market_quotes: CreditQuoteIndex, asof: date, grid: tuple[tuple[str, date], ...],
) -> tuple[tuple[float, ...], tuple[int, float]]:
    allowed = {"CurveId", "CurveDescription", "Currency", "Type", "DiscountCurve", "DayCounter",
               "RecoveryRate", "Quotes", "Conventions", "Extrapolation", "AllowNegativeRates"}
    if {child.tag for child in node} - allowed:
        raise _CreditSourceError("unsupported HazardRate field")
    if node.findtext("Currency", "").strip() != currency or (node.findtext("DiscountCurve") or "").strip():
        raise _CreditSourceError("HazardRate currency or discount dependency differs from source")
    negative = (node.findtext("AllowNegativeRates") or "false").strip().casefold()
    if negative not in {"true", "false"} or negative == "true":
        raise _CreditSourceError("negative HazardRate support is not implemented")
    day_count = day_counter(_required(node, "DayCounter", curve_id))
    extrapolate = _enabled(node)
    recovery_key = _required(node, "RecoveryRate", curve_id)
    recovery_parts = recovery_key.split("/")
    if (len(recovery_parts) != 5 or recovery_parts[:2] != ["RECOVERY_RATE", "RATE"]
            or recovery_parts[-1] != currency):
        raise _CreditSourceError("HazardRate recovery quote disagrees with selected currency")
    quote_nodes = node.findall("./Quotes/Quote")
    if not quote_nodes or any(item.attrib or not (item.text or "").strip() for item in quote_nodes):
        raise _CreditSourceError("HazardRate requires explicit quote IDs")
    quote_keys = [(item.text or "").strip() for item in quote_nodes]
    if len(set(quote_keys)) != len(quote_keys):
        raise _CreditSourceError("HazardRate quote IDs are duplicated")
    convention_id = _required(node, "Conventions", curve_id)
    calendar = _cds_calendar(conventions, convention_id)
    parsed_quotes = []
    obligor_seniority = tuple(recovery_parts[2:4])
    for key in quote_keys:
        parts = key.split("/")
        if (len(parts) != 6 or parts[:2] != ["HAZARD_RATE", "RATE"]
                or tuple(parts[2:4]) != obligor_seniority or parts[4] != currency):
            raise _CreditSourceError("HazardRate quote key disagrees with recovery or currency")
        try:
            period = _period(parts[5])
        except ValueError as exc:
            raise _CreditSourceError(f"unsupported HazardRate tenor {parts[5]!r}") from exc
        parsed_quotes.append((calendar.advance(_qdate(asof), period, ql.Following, False), key))
    parsed_quotes.sort(key=lambda item: (item[0], item[1]))
    if len({item[0] for item in parsed_quotes}) != len(parsed_quotes):
        raise _CreditSourceError("HazardRate quotes resolve to duplicate dates")
    values = market_quotes.read(set(quote_keys) | {recovery_key})
    recovery = values[recovery_key]
    if not 0 <= recovery < 1:
        raise _CreditSourceError("HazardRate recovery is outside [0, 1)")
    if any(values[key] < 0 for key in quote_keys):
        raise _CreditSourceError("negative HazardRate quote is unsupported")
    dates = [item[0] for item in parsed_quotes]
    rates = [values[item[1]] for item in parsed_quotes]
    anchor = _qdate(asof)
    if dates[0] != anchor:
        dates.insert(0, anchor)
        rates.insert(0, rates[0])
    if any(right <= left for left, right in zip(dates, dates[1:])):
        raise _CreditSourceError("HazardRate dates must increase strictly")
    if not extrapolate and _qdate(grid[-1][1]) > dates[-1]:
        raise _CreditSourceError("HazardRate grid exceeds the configured final pillar")
    curve = build_hazard_rate_curve(asof, tuple(_date(day) for day in dates),
                                    tuple(rates), day_count, extrapolate=extrapolate)
    residuals = tuple(curve.hazardRate(day, True) - values[key] for day, key in parsed_quotes)
    series = tuple(float(curve.survivalProbability(_qdate(day), extrapolate)) for _, day in grid)
    return series, (len(residuals), max(abs(value) for value in residuals))


def bind_selected_credit_quotes(selected, curve_config: bytes, market_data: bytes, asof: date):
    nodes = _default_nodes(curve_config)
    curve_ids = {item[2].split("/")[-1] for item in selected if item[0] == "credit"}
    keys = selected_curve_quote_keys(nodes.values(), curve_ids)
    return CreditQuoteIndex(market_data, keys, asof)


def build_credit_series(
    selected: tuple[tuple[str, str, str], ...], *, curve_config: bytes,
    conventions: bytes, market_data: bytes, pricing_role: ResolvedMarketRole,
    yields: Mapping[str, ql.YieldTermStructure], asof: date,
    grid: tuple[tuple[str, date], ...], supported_types: frozenset[str] | None = None,
    supported_spread_cds_references: frozenset[str] | None = None,
    market_quotes: CreditQuoteIndex | None = None,
) -> tuple[dict[str, tuple[float, ...]], dict[str, str], tuple[tuple[str, int, float], ...]]:
    """Build selected source default curves, retaining unsupported objects as blockers.

    ``supported_types`` narrows a caller's report slice to curve families with
    independently established output parity; other selected types remain
    explicit blockers rather than being published as successful values.
    ``supported_spread_cds_references`` can narrow the ORE SpreadCDS bootstrap
    to exact selected references with a native report parity receipt.
    """
    credits = tuple(item for item in selected if item[0] == "credit")
    if not credits:
        return {}, {}, ()
    _selected_names(pricing_role, credits)
    nodes = _default_nodes(curve_config)
    if market_quotes is None:
        curve_ids = {item[2].split("/")[-1] for item in credits}
        market_quotes = CreditQuoteIndex(market_data, selected_curve_quote_keys(nodes.values(), curve_ids), asof)
    elif market_quotes.raw != market_data or market_quotes.asof != asof or market_quotes.strip_comments:
        raise _CreditSourceError("selected credit quote index differs from source snapshot")
    values: dict[str, tuple[float, ...]] = {}
    blockers: dict[str, str] = {}
    residuals: dict[str, tuple[int, float]] = {}
    for _, _, reference in credits:
        if reference in values or reference in blockers:
            continue
        try:
            currency, curve_id = _reference(reference)
            node = nodes.get(curve_id)
            if node is None:
                raise _CreditSourceError("selected DefaultCurve is missing from raw configuration")
            _unique(node, "DefaultCurve")
            if (node.findtext("CurveId", "").strip() != curve_id
                    or node.findtext("Currency", "").strip() != currency):
                raise _CreditSourceError("selected reference differs from raw DefaultCurve identity")
            curve_type = _required(node, "Type", curve_id)
            if supported_types is not None and curve_type not in supported_types:
                raise _CreditSourceError(f"selected DefaultCurve type {curve_type!r} is outside the verified slice")
            if curve_type == "SpreadCDS":
                if (supported_spread_cds_references is not None
                        and reference not in supported_spread_cds_references):
                    raise _CreditSourceError(
                        "selected SpreadCDS reference is outside the verified slice")
                series, residual = _spread_series(
                    node, currency=currency, curve_id=curve_id, curve_config=curve_config,
                    conventions=conventions, market_quotes=market_quotes, asof=asof,
                    pricing_role=pricing_role, yields=yields,
                    grid=grid,
                )
                residuals[reference] = residual
            elif curve_type == "HazardRate":
                series, residual = _hazard_series(
                    node, currency=currency, curve_id=curve_id, conventions=conventions,
                    market_quotes=market_quotes, asof=asof, grid=grid,
                )
                residuals[reference] = residual
            elif curve_type == "Benchmark":
                series = build_benchmark_series(
                    node, currency=currency, curve_id=curve_id, asof=asof, grid=grid,
                    yields=yields, pricing_role=pricing_role, market_quotes=market_quotes,
                )
            else:
                raise _CreditSourceError(f"unsupported selected DefaultCurve type {curve_type!r}")
            if len(series) != len(grid) or any(not isfinite(value) or value <= 0 for value in series):
                raise _CreditSourceError("default curve produced invalid survival probabilities")
            values[reference] = tuple(series)
        except (ValueError, RuntimeError, KeyError, UnicodeDecodeError) as exc:
            blockers[reference] = f"selected credit curve builder failed: {exc}"
    return values, blockers, tuple((ref, count, maximum) for ref, (count, maximum) in sorted(residuals.items()))


__all__ = ["build_credit_series", "bind_selected_credit_quotes"]
