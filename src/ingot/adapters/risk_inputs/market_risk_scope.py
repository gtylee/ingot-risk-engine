"""Explicit, source-bound valuation scopes for ORE MarketRisk inputs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_cross_gamma import cross_gamma_index_dependencies
from ingot.adapters.ore_input import read_request
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.ore_market import RawPricingSensitivity
from ingot.adapters.risk_inputs.ore_cross_currency_market import CrossCurrencyMarketEvidence
from ingot.adapters.risk_inputs.ore_market_risk_pricing import (
    reprice_market_risk_cross_currency_scope,
    reprice_market_risk_simulation_nodes,
)
from ingot.adapters.risk_inputs.ore_market_risk_rates import (
    MarketRiskRatesParResult, reprice_market_risk_rate_nodes,
)
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket
from ingot.domain import FXForward, RunRequest, Swap
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.adapters.risk_inputs.ore_sensitivity import ResolvedSensitivity


_PERIOD = re.compile(r"[1-9][0-9]*[DWMY]", re.IGNORECASE)
_SAFE_REPORT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.csv\Z")


@dataclass(frozen=True, slots=True)
class MarketRiskFxScope:
    """Typed selection and explicit coverage for a supported FX-forward risk slice."""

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
        return "source-bound discount and FX sensitivity of selected FX-forward trades"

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


@dataclass(frozen=True, slots=True)
class MarketRiskNodeValuation:
    scope: MarketRiskFxScope
    pricing: RawPricingSensitivity
    curve_evidence: CrossCurrencyMarketEvidence
    fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]
    sensitivity_market: ORESensitivityMarket


@dataclass(frozen=True, slots=True)
class MarketRiskRatesScope:
    """Source-configured rates trade slice for discount and projection risk."""

    entrypoint: Path
    selected_trade_ids: tuple[str, ...]
    selected_currencies: tuple[str, ...]
    selected_indices: tuple[str, ...]
    excluded_risk_factors: tuple[str, ...]
    sensitivity_market_file: Path
    request: RunRequest
    registry: RiskFactorRegistry
    sensitivity: ResolvedSensitivity
    sensitivity_file: Path
    align_pillars: bool
    par_sensitivity: bool


@dataclass(frozen=True, slots=True)
class MarketRiskRatesValuation:
    scope: MarketRiskRatesScope
    pricing: RawPricingSensitivity
    sensitivity_market: ORESensitivityMarket
    par: MarketRiskRatesParResult | None = None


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
    needed_currencies = {request.context.base_currency}
    for trade in request.portfolio:
        needed_currencies.update((trade.bought_currency, trade.sold_currency))
    selected_risk = resolve_market_risk_sensitivity_scope(
        sensitivity_file, audit, request, needed_pairs, needed_currencies)
    deferred_controls = tuple(sorted(
        (name, value) for name, value in sensitivity_values.items()
        if name not in {"active", "sensitivityConfigFile", "marketConfigFile"}))
    deferred_outputs = tuple(output for node in active_nodes for output in _output_names(node))
    destinations = [name.casefold() for _kind, name in deferred_outputs]
    if len(destinations) != len(set(destinations)):
        raise UnsupportedInputError("active MarketRisk analytics share an output destination")
    return MarketRiskFxScope(
        entrypoint, tuple((node.get("type") or "").strip() for node in active_nodes),
        selected_ids, excluded_ids, selected_risk.selected_pairs,
        selected_risk.configured_families, selected_risk.excluded_risk_factors, deferred_controls,
        curve_settings, deferred_outputs, sensitivity_market,
        sha256(sensitivity_file.read_bytes()).hexdigest(),
        request, selected_risk.registry, selected_risk.sensitivity)


def reprice_market_risk_fx_scope(ore_xml: Path) -> MarketRiskScopedValuation:
    """Price the selected raw FX-forward states through configured curve kernels."""
    scope = build_market_risk_fx_scope(ore_xml)
    fx_shifts = tuple(shift for shift in scope.sensitivity.shifts
                      if shift.key.kind == "FX_SPOT")
    result = reprice_market_risk_cross_currency_scope(
        scope.entrypoint, scope.request, shifts=fx_shifts,
        registry=scope.registry, layout_version="market-risk-configured-nodes-v1",
        compute_gamma=scope.sensitivity.compute_gamma,
        trade_ids=scope.selected_trade_ids,
        simulation_market_file=scope.sensitivity_market_file,
        cross_pairs=())
    return MarketRiskScopedValuation(
        scope, result.pricing, result.curve_evidence, result.fx_bindings,
        result.sensitivity_market)


def reprice_market_risk_node_scope(ore_xml: Path) -> MarketRiskNodeValuation:
    """Reprice selected source trades on configured ORE sensitivity nodes."""
    scope = build_market_risk_fx_scope(ore_xml)
    result = reprice_market_risk_simulation_nodes(
        scope.entrypoint, scope.request, shifts=scope.sensitivity.shifts,
        registry=scope.registry, layout_version="market-risk-configured-nodes-v1",
        compute_gamma=scope.sensitivity.compute_gamma,
        trade_ids=scope.selected_trade_ids,
        simulation_market_file=scope.sensitivity_market_file,
        cross_pairs=scope.sensitivity.cross_pairs)
    return MarketRiskNodeValuation(
        scope, result.pricing, result.curve_evidence, result.fx_bindings,
        result.sensitivity_market)


def build_market_risk_rates_scope(
    ore_xml: Path, *, trade_ids: tuple[str, ...], include_cross_dependencies: bool = False,
) -> MarketRiskRatesScope:
    """Resolve selected plain swaps and their configured rate nodes from ORE XML.

    This is a narrow source-driven rates slice, not an assumption that every
    Swap subtype or every IndexCurve configuration is supported.
    """
    # Resolve this rates slice directly from the source entrypoint. A rates
    # risk request must not depend on the presence of an FX-forward portfolio
    # slice merely because another MarketRisk adapter supports one.
    entrypoint = Path(ore_xml).resolve()
    audit = audit_market_risk_entrypoint(entrypoint)
    entry_root = ET.parse(entrypoint).getroot()
    setup = entry_root.find("./Setup")
    if entry_root.tag != "ORE" or setup is None:
        raise UnsupportedInputError("selected ORE entrypoint requires ORE/Setup")
    setup_values = _parameters(setup, "Setup")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input" else entrypoint.parent
    input_dir = (case_root / setup_values.get("inputPath", "Input")).resolve()

    active_nodes = _active_analytic_nodes(entry_root)
    by_kind = {(node.get("type") or "").strip(): node for node in active_nodes}
    if "npv" not in by_kind or "sensitivity" not in by_kind:
        raise UnsupportedSensitivityError(
            "selected MarketRisk rates slice requires active NPV and sensitivity analytics")
    sensitivity_values = _parameters(by_kind["sensitivity"], "sensitivity analytic")
    sensitivity_file = _safe_input_file(
        input_dir, sensitivity_values.get("sensitivityConfigFile", ""),
        "active sensitivity configuration")
    simulation_file = _safe_input_file(
        input_dir, sensitivity_values.get("marketConfigFile", ""),
        "active sensitivity simulation market")
    if ET.parse(simulation_file).getroot().tag != "Simulation":
        raise UnsupportedInputError("active sensitivity market is not an ORE Simulation configuration")

    selected_ids = tuple(trade_ids)
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise UnsupportedSensitivityError("selected MarketRisk rates trade IDs are empty or duplicated")
    portfolio_file = _safe_input_file(input_dir, setup_values.get("portfolioFile", ""),
                                      "selected rates portfolio")
    portfolio_root = ET.parse(portfolio_file).getroot()
    kinds = {node.get("id", "").strip(): (node.findtext("./TradeType") or "").strip()
             for node in portfolio_root.findall("./Trade")}
    missing = set(selected_ids).difference(kinds)
    if missing:
        raise UnsupportedInputError(f"selected rates trade {sorted(missing)[0]!r} is absent from the source portfolio")
    unsupported = [trade for trade in selected_ids if kinds[trade].casefold() != "swap"]
    if unsupported:
        raise UnsupportedSensitivityError(
            f"selected rates slice requires plain Swap trade types; unsupported {unsupported[0]!r}")
    request = read_request(entrypoint, analytic_scope=frozenset({"npv"}),
                           trade_ids=selected_ids)
    if any(not isinstance(trade, Swap) for trade in request.portfolio):
        raise UnsupportedSensitivityError("selected rates request contains a non-Swap domain trade")

    needed_currencies = {leg.currency.upper() for trade in request.portfolio for leg in trade.legs}
    needed_indices = {leg.index for trade in request.portfolio for leg in trade.legs
                      if leg.leg_type == "float" and leg.index}
    if include_cross_dependencies:
        needed_indices = cross_gamma_index_dependencies(sensitivity_file, needed_currencies, needed_indices)
    selected = resolve_market_risk_sensitivity_scope(
        sensitivity_file, audit, request, set(), needed_currencies, needed_indices)
    par, align = par_controls(sensitivity_values)
    converted_controls = ({
        f"DiscountCurves/ccy={currency}/control=ParConversion" for currency in needed_currencies
    } | {
        f"IndexCurves/index={index}/control=ParConversion" for index in needed_indices
    }) if par else set()
    excluded = tuple(item for item in selected.excluded_risk_factors if item not in converted_controls)
    return MarketRiskRatesScope(
        entrypoint, selected_ids, tuple(sorted(needed_currencies)),
        tuple(sorted(needed_indices)), excluded, simulation_file, request,
        selected.registry, selected.sensitivity, sensitivity_file, align, par)


def reprice_market_risk_rates_scope(
    ore_xml: Path,
    *, trade_ids: tuple[str, ...], include_cross_dependencies: bool = False,
) -> MarketRiskRatesValuation:
    """Reprice selected plain swaps on the original configured sensitivity grid."""
    scope = build_market_risk_rates_scope(ore_xml, trade_ids=trade_ids, include_cross_dependencies=include_cross_dependencies)
    result = reprice_market_risk_rate_nodes(
        scope.entrypoint, scope.request, shifts=scope.sensitivity.shifts,
        registry=scope.registry, layout_version="market-risk-configured-nodes-v1",
        compute_gamma=scope.sensitivity.compute_gamma,
        trade_ids=scope.selected_trade_ids,
        simulation_market_file=scope.sensitivity_market_file,
        cross_pairs=scope.sensitivity.cross_pairs,
        sensitivity_file=scope.sensitivity_file, align_pillars=scope.align_pillars,
        par_sensitivity=scope.par_sensitivity,
    )
    return MarketRiskRatesValuation(scope, result.pricing, result.sensitivity_market, result.par)


__all__ = ["MarketRiskFxScope", "MarketRiskNodeValuation", "MarketRiskRatesScope",
           "MarketRiskRatesValuation", "MarketRiskScopedValuation",
           "build_market_risk_fx_scope", "reprice_market_risk_fx_scope",
           "reprice_market_risk_node_scope", "build_market_risk_rates_scope",
           "reprice_market_risk_rates_scope"]
