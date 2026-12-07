"""Explicit FX-forward valuation scope for the mixed ORE MarketRisk source."""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from ingot.adapters.ore_input import read_request
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.ore_market import RawPricingSensitivity
from ingot.adapters.risk_inputs.ore_cross_currency_market import CrossCurrencyMarketEvidence
from ingot.adapters.risk_inputs.ore_market_risk_pricing import reprice_market_risk_cross_currency_scope
from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket
from ingot.domain import FXForward, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.sensitivity import SensitivityDefinitions, parse_sensitivity_xml
from ingot.risk_factors import (OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
                                RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry)
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.adapters.risk_inputs.ore_sensitivity import ResolvedSensitivity, resolve_sensitivity


_PERIOD = re.compile(r"[1-9][0-9]*[DWMY]", re.IGNORECASE)
_SAFE_REPORT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.csv\Z")


@dataclass(frozen=True, slots=True)
class MarketRiskFxScope:
    """Typed selection and explicit coverage for one FX-forward source slice."""

    entrypoint: Path
    active_analytics: tuple[str, ...]
    selected_trade_ids: tuple[str, ...]
    excluded_trade_ids: tuple[str, ...]
    selected_risk_pairs: tuple[str, ...]
    configured_risk_families: tuple[str, ...]
    excluded_risk_factors: tuple[str, ...]
    deferred_controls: tuple[tuple[str, str], ...]
    configured_curve_analytics: tuple[tuple[str, str], ...]
    deferred_analytic_outputs: tuple[tuple[str, str], ...]
    sensitivity_market_file: Path
    sensitivity_source_sha256: str
    request: RunRequest
    registry: RiskFactorRegistry
    sensitivity: ResolvedSensitivity

    @property
    def scope_description(self) -> str:
        return "source-bound FX-spot sensitivity of selected FX-forward trades"

    @property
    def unfulfilled_ore_analytics(self) -> tuple[str, ...]:
        """Active source analytics are retained; this slice emits no ORE reports."""
        return self.active_analytics


@dataclass(frozen=True, slots=True)
class MarketRiskScopedValuation:
    scope: MarketRiskFxScope
    pricing: RawPricingSensitivity
    curve_evidence: CrossCurrencyMarketEvidence
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]
    sensitivity_market: ORESensitivityMarket


def _parameters(node: ET.Element, label: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for child in node.findall("./Parameter"):
        name = (child.get("name") or "").strip()
        if not name or name in values:
            raise UnsupportedInputError(f"empty or duplicate {label} parameter {name!r}")
        values[name] = (child.text or "").strip()
    return values


def _safe_input_file(input_dir: Path, value: str, label: str) -> Path:
    candidate = (input_dir / value).resolve()
    if not candidate.is_relative_to(input_dir):
        raise UnsupportedInputError(f"{label} must remain within the selected ORE input directory")
    if not candidate.is_file():
        raise UnsupportedInputError(f"{label} does not exist: {candidate.name}")
    return candidate


def _active_analytic_nodes(root: ET.Element) -> tuple[ET.Element, ...]:
    analytics = root.find("./Analytics")
    if analytics is None:
        raise UnsupportedInputError("original MarketRisk entrypoint lacks Analytics")
    active = []
    seen: set[str] = set()
    for node in analytics.findall("./Analytic"):
        values = _parameters(node, f"analytic {node.get('type', '')!r}")
        flag = values.get("active", "N").upper()
        if flag not in {"Y", "N"}:
            raise UnsupportedInputError("active analytic flag must be Y or N")
        if flag != "Y":
            continue
        kind = (node.get("type") or "").strip()
        if not kind or kind in seen:
            raise UnsupportedInputError(f"empty or duplicate active analytic {kind!r}")
        seen.add(kind)
        active.append(node)
    return tuple(active)


def _output_names(analytic: ET.Element) -> tuple[tuple[str, str], ...]:
    kind = (analytic.get("type") or "").strip()
    values = _parameters(analytic, f"analytic {kind!r}")
    outputs = tuple((name, value) for name, value in values.items()
                    if name == "outputFileName" or name.endswith("OutputFile"))
    for name, value in outputs:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise UnsupportedInputError(f"unsafe active analytic output {name}={value!r}")
    return tuple((kind, value) for _name, value in outputs)


def _validate_curves_analytic(node: ET.Element, market_config: Path) -> tuple[tuple[str, str], ...]:
    values = _parameters(node, "curves analytic")
    allowed = {"active", "configuration", "grid", "outputFileName"}
    if set(values).difference(allowed):
        raise UnsupportedInputError("active curves analytic has unrepresented parameters")
    configuration = values.get("configuration", "")
    grid = values.get("grid", "")
    if not configuration:
        raise UnsupportedInputError("active curves analytic needs an explicit market configuration")
    if not re.fullmatch(r"[1-9][0-9]*," + _PERIOD.pattern, grid, re.IGNORECASE):
        raise UnsupportedInputError("active curves analytic grid must be count,period")
    market_root = ET.parse(market_config).getroot()
    if market_root.tag != "TodaysMarket" or not any(
            candidate.get("id", "default") == configuration
            for candidate in market_root.findall("./Configuration")):
        raise UnsupportedInputError(
            f"active curves configuration {configuration!r} is absent from the selected market file")
    if not _SAFE_REPORT.fullmatch(values.get("outputFileName", "")):
        raise UnsupportedInputError("active curves analytic needs a safe CSV output name")
    return (("configuration", configuration), ("grid", grid))


def _fx_trade_ids(portfolio_file: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    root = ET.parse(portfolio_file).getroot()
    if root.tag != "Portfolio":
        raise UnsupportedInputError("selected ORE portfolio must have a Portfolio root")
    rows = tuple((trade.get("id", "").strip(),
                  (trade.findtext("./TradeType") or "").strip())
                 for trade in root.findall("./Trade"))
    ids = tuple(identifier for identifier, _kind in rows)
    if any(not identifier for identifier in ids) or len(set(ids)) != len(ids):
        raise UnsupportedInputError("selected ORE portfolio needs unique trade identifiers")
    selected = tuple(identifier for identifier, kind in rows if kind.casefold() == "fxforward")
    if not selected:
        raise UnsupportedSensitivityError("selected MarketRisk portfolio has no FX-forward trades")
    return selected, tuple(identifier for identifier in ids if identifier not in selected)


def _parse_scoped_sensitivity(path: Path) -> tuple[SensitivityDefinitions,
                                                   tuple[str, ...], tuple[str, ...]]:
    """Project only configured FX spots to the existing strict risk parser.

    All other source families remain in the coverage inventory. This adapter
    does not reinterpret them or edit the original ORE file.
    """
    source_root = ET.parse(path).getroot()
    if source_root.tag != "SensitivityAnalysis":
        raise UnsupportedSensitivityError("active sensitivity config must have SensitivityAnalysis root")
    families = tuple(child.tag for child in source_root
                     if child.tag not in {"ComputeGamma", "CrossGammaFilter",
                                          "UseSpreadedTermStructures", "ParConversionExcludes",
                                          "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"})
    inventory = []
    for family in source_root:
        if family.tag in {"ComputeGamma", "CrossGammaFilter", "UseSpreadedTermStructures",
                          "ParConversionExcludes", "ParSensiRemoveFixing",
                          "ParConversionMatrixRegularisation"}:
            continue
        for entry in family:
            identity = ",".join(f"{name}={value}" for name, value in sorted(entry.attrib.items()))
            inventory.append(f"{family.tag}/{identity or entry.tag}")
    scoped_root = ET.Element("SensitivityAnalysis")
    for control in ("ComputeGamma", "UseSpreadedTermStructures", "ParConversionExcludes",
                    "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"):
        for node in source_root.findall(f"./{control}"):
            scoped_root.append(deepcopy(node))
    fx_section = source_root.find("./FxSpots")
    if fx_section is None:
        raise UnsupportedSensitivityError("active sensitivity config has no FxSpots section")
    scoped_root.append(deepcopy(fx_section))
    definitions = parse_sensitivity_xml(ET.tostring(scoped_root, encoding="unicode"))
    return definitions, families, tuple(inventory)


def _scoped_sensitivity(definitions: SensitivityDefinitions, audit,
                        request: RunRequest, needed_pairs: set[frozenset[str]],
                        inventory: tuple[str, ...]) -> tuple[
                            RiskFactorRegistry, ResolvedSensitivity,
                            tuple[str, ...], tuple[str, ...]]:
    source_spots = {spot.risk_pair: spot for spot in audit.spots}
    eligible = [shift for shift in definitions.shifts if shift.family == "FxSpots"
                and frozenset((shift.qualifier[:3].upper(), shift.qualifier[3:].upper()))
                in needed_pairs]
    selected_by_pair: dict[frozenset[str], object] = {}
    for shift in eligible:
        pair = frozenset((shift.qualifier[:3].upper(), shift.qualifier[3:].upper()))
        if pair in selected_by_pair:
            raise UnsupportedSensitivityError("multiple configured FX risk nodes cover one trade dependency")
        selected_by_pair[pair] = shift
    missing = needed_pairs.difference(selected_by_pair)
    if missing:
        pair = sorted(next(iter(missing)))
        raise UnsupportedSensitivityError(
            f"active sensitivity config lacks an FX spot node for trade dependency {pair[0]}/{pair[1]}")
    if definitions.use_spreaded_term_structures or definitions.par_sensi_remove_fixing is not None:
        raise UnsupportedSensitivityError("global sensitivity controls alter the selected FX valuation context")
    if definitions.par_conversion_matrix_regularisation != "Silent":
        raise UnsupportedSensitivityError("non-default par conversion regularisation is outside this FX scope")

    definitions_for_scope = []
    registry_definitions = []
    layout_entries = []
    selected_pairs = []
    for source_shift in selected_by_pair.values():
        pair = source_shift.qualifier.upper()
        spot = source_spots.get(pair)
        if spot is None or spot.source_quote is None or spot.source_value is None:
            raise UnsupportedSensitivityError(f"configured FX risk node {pair} has no raw source quote")
        key = RiskFactorKey("FX_SPOT", f"{pair[:3]}/{pair[3:]}")
        definition = RiskFactorDefinition(key, "spot", "quote_per_base",
                                          request.context.base_currency, "fx",
                                          QuoteKey(spot.source_quote))
        registry_definitions.append(definition)
        layout_entries.append(ORELayoutEntry(OREFactorLabel("FXSpot", pair, 0), key))
        definitions_for_scope.append(source_shift)
        selected_pairs.append(pair)

    registry = RiskFactorRegistry(
        registry_definitions,
        (ORELayout("market-risk-fx-scope-v1", layout_entries),))
    scoped_definitions = replace(definitions, shifts=tuple(definitions_for_scope),
                                 cross_gamma_filter=())
    resolved = resolve_sensitivity(scoped_definitions, registry, "market-risk-fx-scope-v1")
    selected_labels = {f"FxSpots/ccypair={shift.qualifier}" for shift in definitions_for_scope}
    excluded = tuple(sorted(label for label in inventory if label not in selected_labels))
    return registry, resolved, tuple(selected_pairs), excluded


def build_market_risk_fx_scope(ore_xml: Path) -> MarketRiskFxScope:
    """Resolve active source config to a named, fail-closed FX-forward slice."""
    entrypoint = Path(ore_xml).resolve()
    audit = audit_market_risk_entrypoint(entrypoint)
    root = ET.parse(entrypoint).getroot()
    setup = root.find("./Setup")
    if root.tag != "ORE" or setup is None:
        raise UnsupportedInputError("scoped MarketRisk entrypoint requires ORE/Setup")
    setup_values = _parameters(setup, "Setup")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input" else entrypoint.parent
    input_dir = (case_root / setup_values.get("inputPath", "Input")).resolve()
    market_config = _safe_input_file(input_dir, setup_values.get("marketConfigFile", ""),
                                     "selected pricing market configuration")
    portfolio_file = _safe_input_file(input_dir, setup_values.get("portfolioFile", ""),
                                      "selected portfolio")
    active_nodes = _active_analytic_nodes(root)
    by_kind = {(node.get("type") or "").strip(): node for node in active_nodes}
    if "npv" not in by_kind or "sensitivity" not in by_kind:
        raise UnsupportedSensitivityError("scoped MarketRisk valuation requires active NPV and sensitivity analytics")
    if "curves" not in by_kind:
        raise UnsupportedSensitivityError("active curve analytics must be inventoried before an FX scope is accepted")
    curve_settings = _validate_curves_analytic(by_kind["curves"], market_config)
    sensitivity_values = _parameters(by_kind["sensitivity"], "sensitivity analytic")
    sensitivity_name = sensitivity_values.get("sensitivityConfigFile", "")
    sensitivity_file = _safe_input_file(input_dir, sensitivity_name, "active sensitivity configuration")
    sensitivity_market_name = sensitivity_values.get("marketConfigFile", "")
    sensitivity_market = _safe_input_file(input_dir, sensitivity_market_name,
                                          "active sensitivity market input")
    if ET.parse(sensitivity_market).getroot().tag != "Simulation":
        raise UnsupportedInputError("active sensitivity market input must be an ORE Simulation configuration")
    definitions, source_families, sensitivity_inventory = _parse_scoped_sensitivity(sensitivity_file)
    selected_ids, excluded_ids = _fx_trade_ids(portfolio_file)
    request = read_request(entrypoint, analytic_scope=frozenset({"npv"}), trade_ids=selected_ids)
    if any(not isinstance(trade, FXForward) for trade in request.portfolio):
        raise UnsupportedSensitivityError("selected trade scope contains a non-FX-forward product")
    needed_pairs = {frozenset((request.context.base_currency, currency))
                    for trade in request.portfolio
                    for currency in (trade.bought_currency, trade.sold_currency)
                    if currency != request.context.base_currency}
    if not needed_pairs:
        raise UnsupportedSensitivityError("selected FX forwards have no non-base currency dependency")
    registry, resolved, selected_pairs, excluded_risks = _scoped_sensitivity(
        definitions, audit, request, needed_pairs, sensitivity_inventory)
    deferred_controls = tuple(sorted(
        (name, value) for name, value in sensitivity_values.items()
        if name not in {"active", "sensitivityConfigFile", "marketConfigFile"}))
    deferred_outputs = tuple(output for node in active_nodes for output in _output_names(node))
    destinations = [name.casefold() for _kind, name in deferred_outputs]
    if len(destinations) != len(set(destinations)):
        raise UnsupportedInputError("active MarketRisk analytics share an output destination")
    return MarketRiskFxScope(
        entrypoint, tuple((node.get("type") or "").strip() for node in active_nodes),
        selected_ids, excluded_ids, selected_pairs, source_families, excluded_risks, deferred_controls,
        curve_settings, deferred_outputs, sensitivity_market,
        sha256(sensitivity_file.read_bytes()).hexdigest(),
        request, registry, resolved)


def reprice_market_risk_fx_scope(ore_xml: Path) -> MarketRiskScopedValuation:
    """Price the selected raw FX-forward states through configured curve kernels."""
    scope = build_market_risk_fx_scope(ore_xml)
    result = reprice_market_risk_cross_currency_scope(
        scope.entrypoint, scope.request, shifts=scope.sensitivity.shifts,
        registry=scope.registry, layout_version="market-risk-fx-scope-v1",
        compute_gamma=scope.sensitivity.compute_gamma,
        trade_ids=scope.selected_trade_ids,
        simulation_market_file=scope.sensitivity_market_file,
        cross_pairs=scope.sensitivity.cross_pairs)
    return MarketRiskScopedValuation(
        scope, result.pricing, result.curve_evidence, result.fx_bindings,
        result.sensitivity_market)


__all__ = ["MarketRiskFxScope", "MarketRiskScopedValuation", "build_market_risk_fx_scope",
           "reprice_market_risk_fx_scope"]
