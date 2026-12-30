"""Assemble the selected ORE sensitivity FX market view for raw repricing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from types import MappingProxyType
import xml.etree.ElementTree as ET

from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap
from ingot.errors import MarketSelectionError, UnsupportedInputError
from ingot.market_types import MarketSnapshot, ResolvedMarketRole
from ingot.risk_factors import QuoteKey, RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class SelectedFxRiskBindings:
    pricing_role: ResolvedMarketRole
    sensitivity_role: ResolvedMarketRole
    bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]


def _fx_references(role: ResolvedMarketRole) -> dict[tuple[str, str], str]:
    references: dict[tuple[str, str], str] = {}
    for raw_pair, reference in role.objects["FxSpots"].values.items():
        pair = raw_pair.upper()
        parts = reference.split("/")
        if (len(pair) != 6 or not pair.isascii() or not pair.isalpha()
                or pair[:3] == pair[3:] or len(parts) != 3 or parts[0] != "FX"
                or parts[1] != pair[:3] or parts[2] != pair[3:]):
            raise UnsupportedSensitivityError(
                f"selected sensitivity FX mapping is invalid for {raw_pair!r}")
        references[pair[:3], pair[3:]] = reference
    return references


def _binding(node_pair: tuple[str, str], references: dict[tuple[str, str], str],
             quote_values) -> FxSpotNodeBinding:
    inverse_pair = node_pair[::-1]
    selected_pair = node_pair if node_pair in references else inverse_pair if inverse_pair in references else None
    if selected_pair is None:
        raise UnsupportedSensitivityError(
            f"selected sensitivity market has no FX source for {node_pair[0]}/{node_pair[1]}")
    quote_id = f"FX/RATE/{selected_pair[0]}/{selected_pair[1]}"
    value = quote_values.get(quote_id)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value <= 0):
        raise UnsupportedSensitivityError(
            f"selected sensitivity FX quote {quote_id!r} is missing or non-positive")
    try:
        return FxSpotNodeBinding.from_source_quote(node_pair, QuoteKey(quote_id))
    except ValueError as exc:
        raise UnsupportedSensitivityError("selected sensitivity FX quote has invalid pair orientation") from exc


def _conversion_currencies(request: RunRequest) -> set[str]:
    """Exact local-to-reporting FX dependencies of the typed ordinary portfolio."""
    currencies: set[str] = set()
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            currencies.update((trade.bought_currency, trade.sold_currency))
        elif isinstance(trade, Swap):
            currencies.update(leg.currency for leg in trade.legs)
        elif isinstance(trade, CapFloorTrade):
            currencies.add(trade.currency)
    return currencies - {request.context.base_currency}


def resolve_selected_fx_risk_bindings(
    ore_xml: Path,
    market_config_file: Path,
    shifts: Sequence[ResolvedShift],
    quote_values: Mapping[str, float],
    *,
    expected_pricing_configuration: str | None = None,
) -> SelectedFxRiskBindings:
    """Resolve FX nodes against selected ORE roles without needing a trade request.

    This is the source-bound market selection boundary: it verifies the risk
    quote and orientation against the selected sensitivity role, and ensures
    all non-FX objects remain consistent with pricing.
    """
    try:
        root = ET.parse(Path(ore_xml)).getroot()
        roles = resolve_market_roles(root, Path(market_config_file))
    except (OSError, ET.ParseError, MarketSelectionError) as exc:
        raise UnsupportedSensitivityError(f"cannot resolve selected ORE sensitivity market: {exc}") from exc
    pricing_role = roles["pricing"]
    sensitivity_role = roles.get("sensitivity", pricing_role)
    if (expected_pricing_configuration is not None
            and pricing_role.requested_configuration != expected_pricing_configuration):
        raise UnsupportedSensitivityError("typed pricing selector differs from the raw ORE market role")
    for name in pricing_role.objects:
        if (name != "FxSpots"
                and pricing_role.objects[name].values != sensitivity_role.objects[name].values):
            raise UnsupportedSensitivityError(
                f"sensitivity and pricing market roles differ for {name}; shared market integration is required")

    references = _fx_references(sensitivity_role)
    bindings: dict[RiskFactorKey, FxSpotNodeBinding] = {}
    source_keys: set[str] = set()
    for shift in shifts:
        if shift.key.kind != "FX_SPOT":
            continue
        if shift.fx_spot_binding is None:
            raise UnsupportedSensitivityError("FX shift lacks an explicit node/source binding")
        binding = _binding(shift.fx_spot_binding.node_pair, references, quote_values)
        if binding != shift.fx_spot_binding:
            raise UnsupportedSensitivityError(
                "registered FX node/source binding differs from the selected sensitivity market")
        if binding.source_key.value in source_keys:
            raise UnsupportedSensitivityError("multiple FX risk nodes resolve to one selected source quote")
        source_keys.add(binding.source_key.value)
        bindings[shift.key] = binding
    if not bindings:
        raise UnsupportedSensitivityError("selected FX risk binding requires at least one FX spot shift")
    return SelectedFxRiskBindings(pricing_role, sensitivity_role, MappingProxyType(bindings))


def load_fx_risk_market_snapshot(
    ore_xml: Path,
    request: RunRequest,
    pricing_snapshot: MarketSnapshot,
    shifts: Sequence[ResolvedShift],
) -> tuple[MarketSnapshot, MappingProxyType]:
    """Bind FX risk nodes from ORE's sensitivity role and enrich the raw view.

    Non-FX market objects must match the pricing role so this adapter does not
    combine sensitivities from different curve selections. The returned
    snapshot uses the selected sensitivity FX references and includes both
    explicitly shifted nodes and every local-to-reporting conversion needed
    by the ordinary portfolio, including direct traded crosses independent
    of the shifted FX node and reporting currency.
    """
    selected = resolve_selected_fx_risk_bindings(
        ore_xml, request.market_config_file, shifts, pricing_snapshot.quote_values,
        expected_pricing_configuration=request.market_configuration)
    return bind_fx_market_snapshot(request, pricing_snapshot, selected)


def bind_fx_market_snapshot(
    request: RunRequest, pricing_snapshot: MarketSnapshot, selected: SelectedFxRiskBindings,
) -> tuple[MarketSnapshot, MappingProxyType]:
    """Use the declared spot edges for trade and reporting conversions."""
    sensitivity_role = selected.sensitivity_role
    references = _fx_references(sensitivity_role)
    bindings = selected.bindings
    for binding in bindings.values():
        if _binding(binding.node_pair, references, pricing_snapshot.quote_values) != binding:
            raise UnsupportedSensitivityError("FX binding differs from the selected market source")

    currencies = _conversion_currencies(request)
    selected_pairs: set[tuple[str, str]] = set()
    for currency in currencies:
        node_currencies = frozenset((request.context.base_currency, currency))
        matching_sources = {binding.source_pair for binding in bindings.values()
                            if frozenset(binding.node_pair) == node_currencies}
        if len(matching_sources) > 1:
            raise UnsupportedSensitivityError(
                f"multiple selected FX sources represent the conversion pair {currency}/"
                f"{request.context.base_currency}")
        if matching_sources:
            selected_pair = next(iter(matching_sources))
        elif (request.context.base_currency, currency) in references:
            selected_pair = request.context.base_currency, currency
        elif (currency, request.context.base_currency) in references:
            selected_pair = currency, request.context.base_currency
        else:
            raise UnsupportedSensitivityError(
                f"selected sensitivity market lacks an FX conversion spot for {currency}")
        selected_pairs.add(selected_pair)
    selected_pairs.update(binding.source_pair for binding in bindings.values())
    # Preserve the traded direct pair even when neither currency is the
    # reporting currency. A configured independent cross quote must not be
    # replaced by a reporting-currency triangulation after another FX bump.
    for trade in request.portfolio:
        if not isinstance(trade, FXForward):
            continue
        pair = (trade.bought_currency, trade.sold_currency)
        if pair in selected_pairs or pair[::-1] in selected_pairs:
            continue
        if pair in references:
            selected_pairs.add(pair)
        elif pair[::-1] in references:
            selected_pairs.add(pair[::-1])

    fx_spots: dict[tuple[str, str], float] = {}
    fx_conventions = {}
    for pair in selected_pairs:
        if any(currency not in pricing_snapshot.currency_discount_curves for currency in pair):
            raise UnsupportedSensitivityError(
                f"selected sensitivity FX spot {pair[0]}/{pair[1]} lacks configured discount curves")
        quote_id = f"FX/RATE/{pair[0]}/{pair[1]}"
        value = pricing_snapshot.quote_values.get(quote_id)
        if value is None or value <= 0:
            raise UnsupportedSensitivityError(
                f"selected sensitivity FX quote {quote_id!r} is missing or non-positive")
        fx_spots[pair] = value
        try:
            fx_conventions[pair] = resolve_fx_spot_convention(request.conventions_file, pair)
        except UnsupportedInputError as exc:
            raise UnsupportedSensitivityError(
                f"selected sensitivity FX spot {pair[0]}/{pair[1]} lacks a source convention") from exc

    selected_references = {pair: references[pair] for pair in selected_pairs}
    risk_snapshot = replace(
        pricing_snapshot,
        fx_spots=fx_spots,
        selected_market_role=sensitivity_role,
        fx_spot_references=selected_references,
        fx_spot_conventions=fx_conventions,
    )
    return risk_snapshot, selected.bindings
