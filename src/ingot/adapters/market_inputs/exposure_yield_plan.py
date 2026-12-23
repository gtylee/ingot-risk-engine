"""Select source-bound yield and spot dependencies for Exposure market builds."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
    selected_fx_forward_known_currencies, selected_native_discount_references,
)
from ingot.adapters.market_inputs.exposure_fx_dependencies import selected_fx_smile_curve_references
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements
from ingot.market_types import ResolvedMarketRole


class ExposureYieldSelection(Enum):
    """Yield root scope. Reports and recipe prerequisites remain explicit."""

    CONFIGURED = "configured"
    PORTFOLIO = "portfolio"


@dataclass(frozen=True, slots=True)
class ExposureYieldPlan:
    references: tuple[str, ...]
    cross_currency_references: frozenset[str]
    spot_pairs: frozenset[str]
    native_discount_references: Mapping[str, str]


def configured_yields(config: ET.Element) -> dict[str, list[ET.Element]]:
    by_id: dict[str, list[ET.Element]] = defaultdict(list)
    for node in config.findall("./YieldCurves/YieldCurve"):
        by_id[(node.findtext("CurveId") or "").strip()].append(node)
    return dict(by_id)


def validated_yield_roots(
    by_id: Mapping[str, list[ET.Element]], roles: Mapping[str, ResolvedMarketRole],
    currencies: frozenset[str] = frozenset(), indices: frozenset[str] = frozenset(),
    *, restricted_roles: frozenset[str] = frozenset(), validate_unselected_aliases: bool = True,
) -> tuple[str, ...]:
    """Select role bindings, verifying the source reference and binding currencies."""
    references: set[str] = set()
    currencies_by_reference: dict[str, list[tuple[str, str]]] = {}
    for role_name, role in roles.items():
        if role.role != role_name:
            raise ExposureCcsMarketError("selected market role key and role name differ")
        for section, required_keys in (("DiscountingCurves", currencies),
                                       ("IndexForwardingCurves", indices)):
            binding = role.objects.get(section)
            if binding is None:
                raise ExposureCcsMarketError(f"selected market role {role_name!r} lacks yield mappings")
            for key, reference in binding.values.items():
                if role_name not in restricted_roles or key in required_keys:
                    references.add(reference)
                elif not validate_unselected_aliases:
                    continue
                currency = key.strip().upper()
                if section == "IndexForwardingCurves":
                    currency = currency.partition("-")[0]
                    if len(currency) != 3 or not currency.isalpha():
                        raise ExposureCcsMarketError(
                            f"selected forwarding index {key!r} has no source currency qualifier")
                currencies_by_reference.setdefault(reference, []).append((role_name, currency))

    for reference in sorted(references):
        parts = reference.split("/")
        if (len(parts) != 3 or parts[0] != "Yield" or len(parts[1]) != 3
                or not parts[1].isalpha()):
            raise ExposureCcsMarketError(f"invalid selected Yield reference {reference!r}")
        reference_currency, curve_id = parts[1].upper(), parts[2]
        selected = by_id.get(curve_id, ())
        if len(selected) != 1:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has missing or duplicate curve configuration")
        configured_currency = (selected[0].findtext("./Currency") or "").strip().upper()
        if not configured_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has no configured curve currency")
        if configured_currency != reference_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from configured curve "
                f"currency {configured_currency!r}")
        bindings = currencies_by_reference.get(reference, ())
        if not bindings or any(currency != configured_currency for _, currency in bindings):
            roles_text = sorted({role_name for role_name, _ in bindings})
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from its role binding "
                f"in {roles_text}")

    return tuple(sorted(references))


def _capfloor_references(config, portfolio, pricing):
    from ingot.adapters.ore_capfloor_vol import capfloor_stripping_discount_reference

    for trade in ET.parse(portfolio).getroot().findall("./Trade"):
        if trade.findtext("TradeType") != "CapFloor":
            continue
        leg = trade.find("./CapFloorData/LegData")
        currency = (leg.findtext("Currency") or "").strip()
        index = (leg.findtext("./FloatingLegData/Index") or "").strip()
        ref = pricing.objects["CapFloorVolatilities"].values.get(currency, "")
        nodes = [node for node in config.findall("./CapFloorVolatilities/CapFloorVolatility")
                 if node.findtext("CurveId") == ref.rsplit("/", 1)[-1]]
        if len(nodes) != 1 or nodes[0].findtext("IborIndex") != index:
            raise ExposureMarketAssemblyError("selected cap/floor volatility/stripping dependency differs")
        yield capfloor_stripping_discount_reference(config, nodes[0], currency)


def plan_exposure_yields(
    config: ET.Element, paths: Mapping[str, Path], roles: Mapping[str, ResolvedMarketRole],
    requirements: ExposurePortfolioRequirements, report_columns: tuple[tuple[str, str, str], ...],
    *, selection: ExposureYieldSelection, include_simulation_index_curves: bool,
) -> ExposureYieldPlan:
    """Use the same declared prerequisites for configured and portfolio roots."""
    if not isinstance(selection, ExposureYieldSelection):
        raise TypeError("explicit ExposureYieldSelection required")
    if selection is ExposureYieldSelection.PORTFOLIO:
        if (requirements.cross_currency_swap or include_simulation_index_curves
                or requirements.kinds - {"FxForward", "Swap", "ForwardRateAgreement"}):
            raise ExposureMarketAssemblyError(
                "portfolio yield selection supports only ordinary FX forwards and single-currency rates")
        restricted_roles = frozenset(roles)
    elif include_simulation_index_curves or requirements.cross_currency_swap:
        restricted_roles = frozenset()
    else:
        restricted_roles = frozenset({"simulation"})
    by_id = configured_yields(config)
    refs = set(validated_yield_roots(
        by_id, roles, requirements.currencies, requirements.indexes,
        restricted_roles=restricted_roles,
        validate_unselected_aliases=selection is ExposureYieldSelection.CONFIGURED,
    ))
    if "CapFloor" in requirements.kinds:
        refs.update(_capfloor_references(config, paths["portfolioFile"], roles["pricing"]))

    definitions = {curve_id: f"Yield/{(nodes[0].findtext('Currency') or '').strip()}/{curve_id}"
                   for curve_id, nodes in by_id.items() if len(nodes) == 1 and nodes[0].findtext("Currency")}
    for role, _, reference in report_columns:
        if role in {"discount", "index"}:
            if definitions.get(reference.rsplit("/", 1)[-1]) != reference:
                raise ExposureMarketAssemblyError(f"invalid selected report curve reference {reference!r}")
            refs.add(reference)
    if "FxOption" in requirements.kinds and "pricing" in roles:
        refs.update(selected_fx_smile_curve_references(config, roles["pricing"], requirements.option_pairs))

    pending = sorted(refs)
    cross_currency_refs = set()
    pairs = set(requirements.pairs)
    native_discounts: dict[str, str] = {}
    while pending:
        while pending:
            reference = pending.pop()
            curve_id = reference.rsplit("/", 1)[-1]
            nodes = by_id.get(curve_id, ())
            if len(nodes) != 1:
                continue
            node = nodes[0]
            dependency_ids = {(node.findtext("DiscountCurve") or "").strip()}
            dependencies = set()
            for segment in node.findall("./Segments/CrossCurrency"):
                cross_currency_refs.add(reference)
                dependency_ids.update((segment.findtext(name) or "").strip() for name in (
                    "DiscountCurve", "ProjectionCurveDomestic", "ProjectionCurveForeign"))
                quote = (segment.findtext("SpotRate") or "").strip().split("/")
                if len(quote) == 4 and quote[:2] == ["FX", "RATE"]:
                    pairs.add("".join(quote[2:]))
            for segment in node.findall("./Segments/*"):
                if segment.findtext("Type") in {"Tenor Basis Swap", "Tenor Basis Two Swaps"}:
                    dependency_ids.update((segment.findtext(name) or "").strip() for name in (
                        "ProjectionCurvePay", "ProjectionCurveReceive"))
            for segment in node.findall("./Segments/IborFallback"):
                dependency = (segment.findtext("RfrCurve") or "").strip()
                parts = dependency.split("/")
                if len(parts) == 3 and parts[0] == "Yield" and parts[2] != curve_id:
                    dependencies.add(dependency)
            dependencies.update(definitions[key] for key in dependency_ids - {"", curve_id}
                                if key in definitions)
            pending.extend(sorted(dependencies - refs))
            refs.update(dependencies)

        if "pricing" in roles:
            missing = selected_fx_forward_known_currencies(config, sorted(refs)) - native_discounts.keys()
            native_discounts.update(selected_native_discount_references(
                roles, paths["marketConfigFile"], set(missing), config_root=config))
            pending.extend(sorted(set(native_discounts.values()) - refs))
            refs.update(pending)
    return ExposureYieldPlan(tuple(sorted(refs)), frozenset(cross_currency_refs),
                             frozenset(pairs), MappingProxyType(native_discounts))
