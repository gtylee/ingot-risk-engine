"""Build one selected ORE resettable FX-basis discount curve for raw risk pricing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.ore_cross_currency_curve import (
    ConfiguredCrossCurrencySegment as _Segment, build_cross_currency_curve,
)
from ingot.adapters.risk_inputs.ore_fx_risk_market import load_fx_risk_market_snapshot
from ingot.domain import FXForward, RunRequest
from ingot.market.ql_conventions import _date, _source_calendar
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_types import BuiltMarket, MarketSnapshot, ResolvedMarketRole
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class QuoteNodeProvenance:
    quote_id: str
    segment_type: str
    maturity: date
    source_quote: float
    implied_quote: float
    residual: float


@dataclass(frozen=True, slots=True)
class CrossCurrencyMarketEvidence:
    curve_id: str
    currency: str
    spot_quote_id: str
    dependency_curve_ids: tuple[str, ...]
    quote_nodes: tuple[QuoteNodeProvenance, ...]


@dataclass(frozen=True, slots=True)
class BuiltRiskMarket:
    market: BuiltMarket
    evidence: CrossCurrencyMarketEvidence
    risk_snapshot: MarketSnapshot
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]


def _unique_text(node: ET.Element, child: str, label: str, *, required: bool = True) -> str:
    values = [(item.text or "").strip() for item in node.findall(f"./{child}")]
    if len(values) > 1 or (required and (not values or not values[0])):
        raise UnsupportedSensitivityError(f"selected {label} has missing or duplicate {child}")
    return values[0] if values else ""


def _source_flag(value: str, label: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0", ""}:
        return False
    raise UnsupportedSensitivityError(f"selected {label} flag {value!r} is invalid")


def _source_segments(curve: ET.Element) -> tuple[_Segment, ...]:
    rows = []
    for node in curve.findall("./Segments/CrossCurrency"):
        kind = _unique_text(node, "Type", "cross-currency curve")
        quotes = tuple((quote.text or "").strip() for quote in node.findall("./Quotes/Quote"))
        if not quotes or any(not item for item in quotes) or len(set(quotes)) != len(quotes):
            raise UnsupportedSensitivityError("cross-currency segment quotes must be unique and explicit")
        rows.append(_Segment(
            kind, _unique_text(node, "Conventions", "cross-currency segment"), quotes,
            _unique_text(node, "DiscountCurve", "cross-currency segment"),
            _unique_text(node, "SpotRate", "cross-currency segment"),
            _unique_text(node, "ProjectionCurveDomestic", "basis segment", required=False),
            _unique_text(node, "ProjectionCurveForeign", "basis segment", required=False),
        ))
    return tuple(rows)


def _configured_convention(path: Path, identifier: str, tag: str) -> dict[str, str]:
    root = ET.parse(path).getroot()
    matches = [node for node in root.iter(tag)
               if _unique_text(node, "Id", f"{tag} convention") == identifier]
    if len(matches) != 1:
        raise UnsupportedSensitivityError(
            f"selected {tag} convention {identifier!r} is missing or ambiguous")
    return {child.tag: (child.text or "").strip() for child in matches[0]
            if child.tag != "Id"}


def _quote_values(request: RunRequest, quote_ids: set[str], discounts: Mapping[str, str],
                  role: ResolvedMarketRole, specs) -> MarketSnapshot:
    """Read only the quotes resolved by the selected curve dependency closure."""
    if not quote_ids:
        raise UnsupportedSensitivityError("selected curve dependency closure has no raw quotes")
    raw: dict[str, float] = {}
    asof_text = request.context.asof.strftime("%Y%m%d")
    for line_no, line in enumerate(request.market_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise UnsupportedSensitivityError(f"invalid selected market quote record on line {line_no}")
        qdate, quote_id, raw_value = fields
        try:
            parsed_date = datetime.strptime(qdate, "%Y%m%d").date()
            value = float(raw_value)
        except ValueError as exc:
            raise UnsupportedSensitivityError(f"invalid selected market quote on line {line_no}") from exc
        if parsed_date.strftime("%Y%m%d") != qdate:
            raise UnsupportedSensitivityError(f"invalid selected market quote date on line {line_no}")
        if quote_id not in quote_ids or qdate != asof_text:
            continue
        if quote_id in raw:
            raise UnsupportedSensitivityError(f"selected market quote {quote_id!r} is duplicated")
        if not isfinite(value):
            raise UnsupportedSensitivityError(f"selected market quote {quote_id!r} is non-finite")
        raw[quote_id] = value
    missing = quote_ids.difference(raw)
    # Only explicitly optional helper quotes may be absent from a selected curve.
    optional = {item.quote_id for spec in specs.values() for item in spec.quote_specs if item.optional}
    missing_required = missing.difference(optional)
    if missing_required:
        raise UnsupportedSensitivityError(f"selected market quote {sorted(missing_required)[0]!r} is missing")
    hashes = {
        "curve_config_file": sha256(request.curve_config_file.read_bytes()).hexdigest(),
        "conventions_file": sha256(request.conventions_file.read_bytes()).hexdigest(),
        "market_config_file": sha256(request.market_config_file.read_bytes()).hexdigest(),
        "market_data_file": sha256(request.market_data_file.read_bytes()).hexdigest(),
    }
    if request.fixing_data_file is not None:
        hashes["fixing_data_file"] = sha256(request.fixing_data_file.read_bytes()).hexdigest()
    overrides = {}
    for spec in specs.values():
        overrides.update(spec.index_overrides)
    return MarketSnapshot(
        request.context.asof, request.context.base_currency, raw, {}, discounts, {}, {},
        role, {}, {}, hashes, overrides, {}, {},
    )


def _role_curve_ids(request: RunRequest, shifts: Sequence[ResolvedShift]) -> tuple[
        dict[str, str], ResolvedMarketRole]:
    role, discounts, _forwards, _spots = _selected_mappings(
        request, risk_factor_keys=tuple(shift.key for shift in shifts))
    return discounts, role


def _curve_nodes(path: Path) -> dict[str, ET.Element]:
    root = ET.parse(path).getroot()
    result: dict[str, ET.Element] = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        identifier = (node.findtext("./CurveId") or "").strip()
        if not identifier:
            continue
        if identifier in result:
            raise UnsupportedSensitivityError(f"curve configuration duplicates {identifier!r}")
        result[identifier] = node
    return result


def _selected_curve(request: RunRequest, discounts: Mapping[str, str],
                    nodes: Mapping[str, ET.Element]) -> tuple[str, str, ET.Element, tuple[_Segment, ...]]:
    currencies = {trade.bought_currency for trade in request.portfolio if isinstance(trade, FXForward)}
    currencies.update(trade.sold_currency for trade in request.portfolio if isinstance(trade, FXForward))
    candidates = []
    for currency in currencies:
        curve_id = discounts.get(currency)
        curve = nodes.get(curve_id or "")
        if curve is not None:
            segments = _source_segments(curve)
            if segments:
                candidates.append((currency, curve_id, curve, segments))
    if len(candidates) != 1:
        raise UnsupportedSensitivityError(
            "selected FX-forward scope requires exactly one configured cross-currency discount curve")
    currency, curve_id, curve, segments = candidates[0]
    configured_currency = _unique_text(curve, "Currency", "selected cross-currency curve").upper()
    if configured_currency != currency:
        raise UnsupportedSensitivityError("selected discount role differs from its cross-currency curve currency")
    if (len(segments) != 2
            or {segment.kind for segment in segments} != {"FX Forward", "Cross Currency Basis Swap"}):
        raise UnsupportedSensitivityError("selected cross-currency curve needs one FX-forward and one basis segment")
    return curve_id, currency, curve, segments


def _dependency_specs(request: RunRequest, segments: Sequence[_Segment]):
    needed = {segment.discount_curve_id for segment in segments}
    basis = next(segment for segment in segments if segment.kind == "Cross Currency Basis Swap")
    needed.update((basis.projection_domestic_id, basis.projection_foreign_id))
    if "" in needed:
        raise UnsupportedSensitivityError("selected basis segment has an empty projection curve role")
    specs = {}
    while needed.difference(specs):
        pending = needed.difference(specs)
        resolved = resolve_curve_specs(request, pending)
        if set(resolved) != pending:
            raise UnsupportedSensitivityError("selected cross-currency dependency curve is not configured")
        specs.update(resolved)
        for spec in resolved.values():
            if spec.discount_curve_id and spec.discount_curve_id != spec.curve_id:
                needed.add(spec.discount_curve_id)
    return specs


def _build_dependencies(asof: date, specs, quote_values: Mapping[str, float]):
    pending = set(specs)
    curves = {}
    pillars: dict[str, tuple[HelperPillar, ...]] = {}
    while pending:
        ready = []
        for curve_id in pending:
            spec = specs[curve_id]
            dependency = spec.discount_curve_id
            has_swap = any(segment.segment_type in {"FRA", "Swap"}
                           for segment in spec.helper_segments)
            if not has_swap or not dependency or dependency == curve_id or dependency in curves:
                ready.append(curve_id)
        if not ready:
            raise UnsupportedSensitivityError("selected helper curve dependencies contain a cycle or missing node")
        for curve_id in sorted(ready):
            spec = specs[curve_id]
            has_swap = any(segment.segment_type in {"FRA", "Swap"}
                           for segment in spec.helper_segments)
            dependencies = ({spec.discount_curve_id: curves[spec.discount_curve_id]}
                            if has_swap and spec.discount_curve_id != curve_id else {})
            configured_quotes = {item.quote_id: quote_values[item.quote_id]
                                 for item in spec.quote_specs if item.quote_id in quote_values}
            closure = build_helper_curve_with_cashflows(
                asof, spec, configured_quotes, dependency_curves=dependencies)
            curves[curve_id] = closure.curve
            pillars[curve_id] = closure.pillars
            pending.remove(curve_id)
    return curves, pillars


def build_market_risk_cross_currency_market(
    ore_xml: Path,
    request: RunRequest,
    shifts: Sequence[ResolvedShift],
    quote_values: Mapping[str, float] | None = None,
) -> BuiltRiskMarket:
    """Resolve and build the selected FX-forward market from each raw quote state."""
    if not shifts or any(shift.key.kind != "FX_SPOT" for shift in shifts):
        raise UnsupportedSensitivityError("cross-currency FX-forward scope requires FX spot shifts only")
    if any(not isinstance(trade, FXForward) for trade in request.portfolio):
        raise UnsupportedSensitivityError("cross-currency curve recipe is scoped to FX forwards")

    discounts, role = _role_curve_ids(request, shifts)
    nodes = _curve_nodes(request.curve_config_file)
    curve_id, curve_currency, curve_node, segments = _selected_curve(request, discounts, nodes)
    fx_segment = next(item for item in segments if item.kind == "FX Forward")
    basis_segment = next(item for item in segments if item.kind == "Cross Currency Basis Swap")
    if (fx_segment.spot_rate_id != basis_segment.spot_rate_id
            or fx_segment.discount_curve_id != basis_segment.discount_curve_id):
        raise UnsupportedSensitivityError("selected FX and basis segments do not share explicit discount and spot roles")
    asof = request.context.asof
    specs = _dependency_specs(request, segments)
    selected_quote_ids = {
        quote_id for spec in specs.values() for item in spec.quote_specs
        for quote_id in (item.quote_id,)
    }
    selected_quote_ids.update(
        quote_id for segment in segments for quote_id in segment.quote_ids)
    selected_quote_ids.update(segment.spot_rate_id for segment in segments)
    raw_snapshot = _quote_values(request, selected_quote_ids, discounts, role, specs)
    quote_values = (dict(raw_snapshot.quote_values) if quote_values is None
                    else dict(quote_values))
    # Validate the node-to-source map against the selected ORE sensitivity role.
    risk_snapshot, bindings = load_fx_risk_market_snapshot(
        ore_xml, request, raw_snapshot, shifts)
    for binding in bindings.values():
        if binding.source_key.value != fx_segment.spot_rate_id:
            raise UnsupportedSensitivityError(
                "registered sensitivity node is not mapped to the selected cross-currency curve spot")
    curve_ccys = {key: spec.currency for key, spec in specs.items()}
    curve_ccys.update({key: _unique_text(node, "Currency", "configured yield curve").upper()
                       for key, node in nodes.items() if key in {curve_id, *specs.keys()}})
    dependency_curves, dependency_pillars = _build_dependencies(asof, specs, quote_values)
    day_counter_name = _unique_text(curve_node, "YieldCurveDayCounter", "selected cross-currency curve")
    extrapolate_text = _unique_text(curve_node, "Extrapolation", "selected cross-currency curve", required=False)
    extrapolate = True if not extrapolate_text else _source_flag(extrapolate_text, "Extrapolation")
    if _unique_text(curve_node, "InterpolationVariable", "selected cross-currency curve").casefold() != "discount":
        raise UnsupportedSensitivityError("selected cross-currency curve interpolation variable must be Discount")
    if _unique_text(curve_node, "InterpolationMethod", "selected cross-currency curve").casefold() != "loglinear":
        raise UnsupportedSensitivityError("selected cross-currency curve interpolation must be LogLinear")
    extrapolation_method = _unique_text(
        curve_node, "ExtrapolationMethod", "selected cross-currency curve", required=False)
    if extrapolation_method and extrapolation_method.casefold() != "continuousforward":
        raise UnsupportedSensitivityError(
            f"selected cross-currency curve extrapolation {extrapolation_method!r} is unsupported")
    fx_fields = _configured_convention(request.conventions_file, fx_segment.convention_id, "FX")
    basis_fields = _configured_convention(request.conventions_file, basis_segment.convention_id, "CrossCurrencyBasis")
    target_curve, fx_pillars, basis_pillars = build_cross_currency_curve(
        asof=asof, curve_id=curve_id, curve_currency=curve_currency,
        fx_segment=fx_segment, basis_segment=basis_segment, fx_fields=fx_fields,
        basis_fields=basis_fields, quote_values=quote_values,
        curve_currencies=curve_ccys, dependencies=dependency_curves, specs=specs,
        day_counter_name=day_counter_name, extrapolate=extrapolate,
    )

    role_currencies = {currency: curve_name for currency, curve_name in discounts.items()}
    trade_currencies = {ccy for trade in request.portfolio
                        for ccy in (trade.bought_currency, trade.sold_currency)}
    discount_curves = {}
    provenance = {}
    for currency in trade_currencies:
        selected_id = role_currencies.get(currency)
        if selected_id == curve_id:
            curve = target_curve
            quote_ids = tuple((*fx_segment.quote_ids, *basis_segment.quote_ids))
            recipe = "configured-fx-forward-resettable-basis"
        elif selected_id in dependency_curves:
            curve = dependency_curves[selected_id]
            quote_ids = tuple(item.quote_id for item in specs[selected_id].quote_specs
                              if item.quote_id in quote_values)
            recipe = "configured-helper-dependency"
        else:
            raise UnsupportedSensitivityError(
                f"selected FX trade currency {currency} has no built configured discount curve")
        discount_curves[currency] = curve
        provenance[f"discount:{currency}"] = {
            "curve_id": selected_id, "quote_ids": quote_ids,
            "market_role": role.role, "selected_configuration": role.selected_configuration,
            "recipe": recipe,
        }

    fx_asof = {}
    for pair in risk_snapshot.fx_spots:
        if pair[0] not in discount_curves or pair[1] not in discount_curves:
            raise UnsupportedSensitivityError("selected FX source lacks both configured discount curves")
        convention = risk_snapshot.fx_spot_conventions[pair]
        calendar = _source_calendar(convention.advance_calendar)
        if calendar is None:
            raise UnsupportedSensitivityError("selected FX spot has no configured settlement calendar")
        spot_date = calendar.advance(_date(asof), convention.spot_days, ql.Days, ql.Following)
        source_quote = quote_values.get(f"FX/RATE/{pair[0]}/{pair[1]}")
        if source_quote is None or not isfinite(source_quote) or source_quote <= 0:
            raise UnsupportedSensitivityError("selected FX source quote must remain positive and finite")
        fx_asof[pair] = (source_quote * discount_curves[pair[1]].discount(spot_date)
                         / discount_curves[pair[0]].discount(spot_date))

    index_overrides = {}
    for spec in specs.values():
        index_overrides.update(spec.index_overrides)
    market = BuiltMarket(
        asof, request.context.base_currency, discount_curves, {}, fx_asof,
        risk_snapshot.fixings, provenance, index_overrides,
    )
    quote_nodes = tuple(
        QuoteNodeProvenance(pillar.quote_key, "FX Forward", pillar.maturity,
                            pillar.quote, pillar.implied_quote, pillar.residual)
        for pillar in fx_pillars
    ) + tuple(
        QuoteNodeProvenance(pillar.key, "Cross Currency Basis Swap", pillar.maturity,
                            pillar.quote, pillar.implied_quote, pillar.residual)
        for pillar in basis_pillars
    )
    for dependency_id, rows in dependency_pillars.items():
        quote_nodes += tuple(QuoteNodeProvenance(
            row.quote_key, f"Dependency:{dependency_id}", row.maturity,
            row.quote, row.implied_quote, row.residual) for row in rows)
    evidence = CrossCurrencyMarketEvidence(
        curve_id, curve_currency, fx_segment.spot_rate_id,
        tuple(sorted(dependency_curves)), quote_nodes,
    )
    return BuiltRiskMarket(market, evidence, risk_snapshot, MappingProxyType(dict(bindings)))


__all__ = ["BuiltRiskMarket", "CrossCurrencyMarketEvidence", "QuoteNodeProvenance",
           "build_market_risk_cross_currency_market"]
