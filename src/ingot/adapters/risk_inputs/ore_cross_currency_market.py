"""Build selected ORE FX-basis discount curves for raw risk pricing."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency import build_ccs_cross_currency_curve
from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.ore_cross_currency_declarations import ConfiguredCrossCurrencySegment as _Segment
from ingot.adapters.risk_inputs.ore_cross_currency_curve import build_cross_currency_curve
from ingot.adapters.risk_inputs.ore_cross_currency_dependencies import build_dependencies, load_quote_values
from ingot.adapters.risk_inputs.ore_fx_risk_market import (
    SelectedFxRiskBindings, bind_fx_market_snapshot, load_fx_risk_market_snapshot,
)
from ingot.domain import FXForward, RunRequest, Swap
from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.market.ql_conventions import _date, _source_calendar, _day_counter
from ingot.market_types import BuiltMarket, MarketSnapshot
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
    curve_evidences: tuple[CrossCurrencyMarketEvidence, ...]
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


def _curve_nodes(root: ET.Element) -> dict[str, ET.Element]:
    result: dict[str, ET.Element] = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        identifier = (node.findtext("./CurveId") or "").strip()
        if not identifier:
            continue
        if identifier in result:
            raise UnsupportedSensitivityError(f"curve configuration duplicates {identifier!r}")
        result[identifier] = node
    return result


@dataclass(frozen=True, slots=True)
class _SelectedCrossCurrencyCurve:
    curve_id: str
    currency: str
    node: ET.Element
    fx: _Segment
    basis: _Segment


def _selected_curves(discounts: Mapping[str, str],
                     nodes: Mapping[str, ET.Element], *, allow_no_cross_currency: bool = False
                     ) -> tuple[_SelectedCrossCurrencyCurve, ...]:
    candidates = []
    for currency, curve_id in sorted(discounts.items()):
        curve = nodes.get(curve_id)
        if curve is None:
            raise UnsupportedSensitivityError("selected discount curve has no configured source")
        segments = _source_segments(curve)
        if not segments:
            continue
        configured = _unique_text(curve, "Currency", "selected cross-currency curve").upper()
        if configured != currency:
            raise UnsupportedSensitivityError("selected discount role differs from its curve currency")
        if (len(segments) != 2 or any(n.tag != "CrossCurrency" for n in curve.findall("./Segments/*"))
                or {item.kind for item in segments} != {"FX Forward", "Cross Currency Basis Swap"}):
            raise UnsupportedSensitivityError("selected cross-currency curve needs one FX-forward and one basis segment")
        fx = next(item for item in segments if item.kind == "FX Forward")
        basis = next(item for item in segments if item.kind == "Cross Currency Basis Swap")
        if fx.spot_rate_id != basis.spot_rate_id or fx.discount_curve_id != basis.discount_curve_id:
            raise UnsupportedSensitivityError("selected FX and basis segments do not share explicit discount and spot roles")
        candidates.append(_SelectedCrossCurrencyCurve(curve_id, currency, curve, fx, basis))
    if not candidates and not allow_no_cross_currency:
        raise UnsupportedSensitivityError("selected FX-forward scope requires a configured cross-currency discount curve")
    if len({item.curve_id for item in candidates}) != len(candidates):
        raise UnsupportedSensitivityError("selected currency roles duplicate a cross-currency discount curve")
    return tuple(candidates)


def _dependency_specs(request: RunRequest, segments: Sequence[_Segment],
                      additional_curve_ids: set[str] | None = None):
    needed = {segment.discount_curve_id for segment in segments} | (additional_curve_ids or set())
    for basis in (segment for segment in segments if segment.kind == "Cross Currency Basis Swap"):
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
            for segment in spec.helper_segments:
                if segment.segment_type == "Tenor Basis Swap":
                    needed.update(key for key in (segment.projection_curve_pay, segment.projection_curve_receive)
                                  if key and key != spec.curve_id)
    return specs


def _build_target_curve(target, request, quote_values, curve_ccys, dependency_curves,
                        specs, dependency_pillars):
    curve_id, currency, node = target.curve_id, target.currency, target.node
    dc = _unique_text(node, "YieldCurveDayCounter", "selected cross-currency curve")
    extrapolation = _unique_text(node, "Extrapolation", "selected cross-currency curve", required=False)
    extrapolate = True if not extrapolation else _source_flag(extrapolation, "Extrapolation")
    if (_unique_text(node, "InterpolationVariable", "selected cross-currency curve").casefold() != "discount"
            or _unique_text(node, "InterpolationMethod", "selected cross-currency curve").casefold() != "loglinear"):
        raise UnsupportedSensitivityError("selected cross-currency curve requires loglinear discount interpolation")
    method = _unique_text(node, "ExtrapolationMethod", "selected cross-currency curve", required=False)
    if method and method.casefold() != "continuousforward":
        raise UnsupportedSensitivityError("selected cross-currency curve extrapolation is unsupported")
    basis_fields = _configured_convention(request.conventions_file, target.basis.convention_id, "CrossCurrencyBasis")
    resettable = _source_flag(basis_fields.get("IsResettable", ""), "IsResettable")
    if resettable:
        fx_fields = _configured_convention(request.conventions_file, target.fx.convention_id, "FX")
        curve, fx, basis = build_cross_currency_curve(
            asof=request.context.asof, curve_id=curve_id, curve_currency=currency,
            fx_segment=target.fx, basis_segment=target.basis, fx_fields=fx_fields,
            basis_fields=basis_fields, quote_values=quote_values, curve_currencies=curve_ccys,
            dependencies=dependency_curves,
            index_overrides={key: spec.index_overrides for key, spec in specs.items()},
            day_counter_name=dc, extrapolate=extrapolate)
        quote_nodes = tuple(QuoteNodeProvenance(p.quote_key,"FX Forward",p.maturity,p.quote,p.implied_quote,p.residual) for p in fx)
        quote_nodes += tuple(QuoteNodeProvenance(p.key,"Cross Currency Basis Swap",p.maturity,p.quote,p.implied_quote,p.residual) for p in basis)
        recipe = "configured-fx-forward-resettable-basis"
    else:
        # The shared nonresettable source recipe already reproduces native
        # quote bootstrapping; no separate risk-specific basis solver.
        if any(spec.index_overrides for spec in specs.values()):
            raise UnsupportedSensitivityError("nonresettable cross-currency source index overrides are not represented")
        pair = target.fx.spot_rate_id.split("/")[2:]
        reference = "/".join(("FX", *pair))
        spot = CcsFxSpot(reference,"".join(pair),target.fx.spot_rate_id,quote_values[target.fx.spot_rate_id])
        available = {f"Yield/{curve_ccys[key]}/{key}":value for key,value in dependency_curves.items()}
        settings = ql.Settings.instance(); previous = settings.evaluationDate
        try:
            settings.evaluationDate = _date(request.context.asof)
            curve, pillars = build_ccs_cross_currency_curve(
                curve_node=node, conventions=ET.parse(request.conventions_file).getroot(),
                quote_values=quote_values,currency=currency,curve_id=curve_id,asof=request.context.asof,
                day_counter=_day_counter(dc),extrapolate=extrapolate,available_curves=available,
                selected_spots={reference:spot})
        finally:
            settings.evaluationDate = previous
        fx_keys = set(target.fx.quote_ids)
        quote_nodes = tuple(QuoteNodeProvenance(p.quote_key,"FX Forward" if p.quote_key in fx_keys else "Cross Currency Basis Swap",
                            p.maturity,p.quote,p.implied_quote,p.residual) for p in pillars)
        recipe = "configured-fx-forward-nonresettable-basis"
    for dependency_id, rows in dependency_pillars.items():
        quote_nodes += tuple(QuoteNodeProvenance(row.quote_key, f"Dependency:{dependency_id}", row.maturity,
                             row.quote, row.implied_quote, row.residual) for row in rows)
    return curve, CrossCurrencyMarketEvidence(curve_id,currency,target.fx.spot_rate_id,
                 tuple(sorted(dependency_curves)),quote_nodes), recipe


def build_market_risk_cross_currency_market(
    ore_xml: Path,
    request: RunRequest,
    shifts: Sequence[ResolvedShift],
    quote_values: Mapping[str, float] | None = None,
    market_role: str = "pricing",
    *, sources: InventorySources | None = None,
) -> BuiltRiskMarket:
    """Resolve and build the selected rates and FX market from each raw quote state."""
    if (not shifts or not any(shift.key.kind == "FX_SPOT" for shift in shifts)
            or any(shift.key.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE", "FX_SPOT"} for shift in shifts)):
        raise UnsupportedSensitivityError("cross-currency risk market requires explicit FX and supported rates nodes")
    return build_selected_rates_fx_market(
        request, tuple(shift.key for shift in shifts),
        {shift.key: shift.fx_spot_binding for shift in shifts if shift.fx_spot_binding is not None},
        quote_values=quote_values, market_role=market_role, sources=sources,
        sensitivity_source=(ore_xml, shifts),
    )


def build_selected_rates_fx_market(
    request: RunRequest, risk_keys: tuple[RiskFactorKey, ...],
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding], *,
    quote_values: Mapping[str, float] | None = None, market_role: str = "pricing",
    sources: InventorySources | None = None,
    sensitivity_source: tuple[Path, Sequence[ResolvedShift]] | None = None,
) -> BuiltRiskMarket:
    """Build selected term curves and oriented FX spots before applying shocks."""
    if any(not isinstance(trade, (FXForward, Swap)) for trade in request.portfolio):
        raise UnsupportedSensitivityError("cross-currency curve recipe supports only selected swaps and FX forwards")

    role, discounts, forwards, _ = _selected_mappings(
        request, risk_factor_keys=risk_keys, market_role=market_role)
    curve_config = (ET.parse(request.curve_config_file).getroot() if sources is None
                    else sources.xml(request.curve_config_file, "curve configuration"))
    nodes = _curve_nodes(curve_config)
    targets = _selected_curves(
        discounts, nodes, allow_no_cross_currency=sensitivity_source is None or market_role != "pricing")
    target_ids = {item.curve_id for item in targets}
    segments = tuple(segment for item in targets for segment in (item.fx,item.basis))
    asof = request.context.asof
    specs = _dependency_specs(request, segments,
                              set(forwards.values()) | (set(discounts.values()) - target_ids))
    if target_ids & specs.keys():
        raise UnsupportedSensitivityError("dependent cross-currency discount targets are outside this independent curve recipe")
    selected_quote_ids = {item.quote_id for spec in specs.values() for item in spec.quote_specs}
    selected_quote_ids.update(quote_id for segment in segments for quote_id in segment.quote_ids)
    selected_quote_ids.update(segment.spot_rate_id for segment in segments)
    # Explicit source binding includes independent reporting FX quotes even
    # when the corresponding domestic discount is not a cross-currency curve.
    selected_quote_ids.update(binding.source_key.value for binding in fx_bindings.values())
    raw_snapshot = load_quote_values(request, selected_quote_ids, discounts, role, specs, sources=sources)
    if forwards:
        raw_snapshot = replace(raw_snapshot, index_forward_curves=forwards,
                               fixings=read_selected_fixings(request).fixings)
    quote_values = (dict(raw_snapshot.quote_values) if quote_values is None
                    else dict(quote_values))
    if sensitivity_source is None:
        risk_snapshot, bindings = bind_fx_market_snapshot(
            request, raw_snapshot, SelectedFxRiskBindings(role, role, fx_bindings))
    else:
        ore_xml, shifts = sensitivity_source
        risk_snapshot, bindings = load_fx_risk_market_snapshot(ore_xml, request, raw_snapshot, shifts)
    bound_spots = {binding.source_key.value for binding in bindings.values()}
    if not {item.fx.spot_rate_id for item in targets} <= bound_spots:
        raise UnsupportedSensitivityError("selected cross-currency curve spot has no registered sensitivity node")
    curve_ccys = {key: spec.currency for key, spec in specs.items()}
    curve_ccys.update({item.curve_id:item.currency for item in targets})
    dependency_curves, dependency_pillars = build_dependencies(asof, specs, quote_values)
    target_curves, target_evidence, target_recipes = {}, [], {}
    for target in targets:
        curve, evidence, recipe = _build_target_curve(
            target, request, quote_values, curve_ccys, dependency_curves, specs, dependency_pillars)
        target_curves[target.curve_id] = curve
        target_evidence.append(evidence)
        target_recipes[target.curve_id] = recipe

    role_currencies = {currency: curve_name for currency, curve_name in discounts.items()}
    trade_currencies = set(discounts)
    discount_curves = {}
    provenance = {}
    for currency in trade_currencies:
        selected_id = role_currencies.get(currency)
        if selected_id in target_curves:
            curve = target_curves[selected_id]
            selected_target = next(item for item in targets if item.curve_id == selected_id)
            quote_ids = selected_target.fx.quote_ids + selected_target.basis.quote_ids
            recipe = target_recipes[selected_id]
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
    forwarding_curves = {index: dependency_curves[identifier]
                         for index, identifier in forwards.items()}
    provenance.update({f"forward:{index}": {"curve_id": identifier, "market_role": role.role,
                       "selected_configuration": role.selected_configuration}
                       for index, identifier in forwards.items()})
    market = BuiltMarket(
        asof, request.context.base_currency, discount_curves, forwarding_curves, fx_asof,
        risk_snapshot.fixings, provenance, index_overrides,
    )
    return BuiltRiskMarket(market, tuple(target_evidence), risk_snapshot, MappingProxyType(dict(bindings)))


__all__ = ["BuiltRiskMarket", "CrossCurrencyMarketEvidence", "QuoteNodeProvenance",
           "build_market_risk_cross_currency_market", "build_selected_rates_fx_market"]
