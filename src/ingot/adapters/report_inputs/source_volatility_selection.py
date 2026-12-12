"""Demand-only volatility selections for the scoped source calibration report."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.calibration_requests import resolve_calibration_requests
from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationRequestSet, MarketObjectReference,
)
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.ore_exposure_requirements import selected_pair_key
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole

_FAMILIES = {
    "SwaptionVolatilities": ("SwaptionVolatility", "IRSwaptionVolatilities"),
    "CapFloorVolatilities": ("CapFloorVolatility", "IRCapFloorVolatilities"),
    "FxVolatilities": ("FXVolatility", "FXVolatilities"),
}
_GRID_FLAGS = frozenset({
    "ReportOnDeltaGrid", "ReportOnMoneynessGrid", "ReportOnStrikeGrid", "ReportOnStrikeSpreadGrid",
})
_GRID_AXES = frozenset({
    "Moneyness", "Deltas", "Strikes", "StrikeSpreads", "Expiries", "UnderlyingTenors",
    "PillarDates", "ContinuationExpiry",
})
_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


@dataclass(frozen=True, slots=True)
class VolatilityDemand:
    """An exact named market lookup, including per-key fallback information."""

    consumer: str
    selection: MarketObjectReference


def _node(root: ET.Element, tag: str) -> ET.Element | None:
    children = root.findall(tag)
    if len(children) > 1:
        raise UnsupportedInputError(f"ambiguous volatility source setting {tag}")
    return children[0] if children else None


def _selector(role: ResolvedMarketRole, section: str, key: str) -> MarketObjectReference:
    mapping = role.objects[section]
    if not key or key not in mapping.values:
        raise UnsupportedInputError(f"{role.role} {section} selector {key!r} is absent")
    return MarketObjectReference(
        role=role.role, requested_configuration=role.requested_configuration,
        selected_configuration=role.selected_configuration, object_type=section,
        selected_section_id=mapping.selected_id, source_section_id=mapping.source_ids[key],
        object_key=key, object_reference=mapping.values[key],
    )


def select_simulation_volatilities(
    market: ET.Element, role: ResolvedMarketRole,
) -> tuple[tuple[VolatilityDemand, ...], tuple[tuple[str, str], ...]]:
    """Named lists are demanded even if Simulate is false (the wrapper is still built)."""
    demands, blockers = [], []
    for section, container, child in (
        ("CapFloorVolatilities", "Currencies", "Currency"),
        ("SwaptionVolatilities", "Currencies", "Currency"),
        ("FxVolatilities", "CurrencyPairs", "CurrencyPair"),
    ):
        group = _node(market, section)
        if group is None:
            continue
        keys = _node(group, container)
        if keys is None or keys.attrib:
            blockers.append((section, "simulation volatility requires an explicit named source list"))
            continue
        seen = set()
        for node in keys:
            key = (node.text or "").strip()
            if node.tag != child or node.attrib or len(node) or not key or key in seen:
                blockers.append((section, f"unsupported or duplicate simulation volatility key {key!r}"))
                continue
            seen.add(key)
            try:
                if section == "FxVolatilities":
                    if len(key) != 6 or key != key.upper() or not key.isalpha():
                        raise UnsupportedInputError(f"unsupported FX volatility pair {key!r}")
                    selected = selected_pair_key(role.objects[section].values, key)
                    if selected is None:
                        raise UnsupportedInputError(f"no configured direct or inverse FX surface for {key!r}")
                else:
                    selected = key
                demands.append(VolatilityDemand(
                    f"simulation:{key}", _selector(role, section, selected)))
            except UnsupportedInputError as exc:
                blockers.append((section, str(exc)))
    return tuple(demands), tuple(blockers)


def select_model_volatilities(
    raw: bytes, *, asof: date, roles: Mapping[str, ResolvedMarketRole],
    requests: CalibrationRequestSet | None = None,
) -> tuple[VolatilityDemand, ...]:
    """Reuse source-bound consumers or resolve them without fitting a model."""
    if requests is None:
        model = resolve_rates_fx_marginal(raw).model
        requests = resolve_calibration_requests(model, asof=asof, market_roles=roles)
    return tuple(VolatilityDemand(f"calibration:{request.factor}", request.surface)
                 for request in requests.requests)


def selected_volatility_config(config: ET.Element, section: str, reference: str) -> ET.Element:
    kind, report_kind = _FAMILIES[section]
    parts = reference.split("/")
    if (len(parts) != (4 if section == "FxVolatilities" else 3)
            or parts[0] != kind or not all(parts)):
        raise UnsupportedInputError(f"invalid selected volatility reference {reference!r}")
    objects = _node(config, "FXVolatilities" if section == "FxVolatilities" else section)
    rows = [] if objects is None else [
        node for node in objects.findall(kind) if node.findtext("CurveId") == parts[-1]
    ]
    if len(rows) != 1:
        raise UnsupportedInputError(f"missing or duplicated volatility configuration {reference!r}")
    reports = _node(config, "ReportConfiguration")
    global_policy = _node(reports, report_kind) if reports is not None else None
    effective = {}
    for report in (_node(global_policy, "Report") if global_policy is not None else None,
                   _node(rows[0], "Report")):
        if report is None:
            continue
        seen = set()
        if report.attrib:
            raise UnsupportedInputError("unrecognized volatility report attributes")
        for setting in report:
            tag = setting.tag
            if (tag not in _GRID_FLAGS | _GRID_AXES or tag in seen
                    or bool(setting.attrib) or bool(len(setting))):
                raise UnsupportedInputError(f"unrecognized or duplicate volatility report setting {tag!r}")
            seen.add(tag)
            effective[tag] = (setting.text or "").strip()
    for tag, value in effective.items():
        if tag in _GRID_FLAGS:
            if value.lower() not in _TRUE | _FALSE:
                raise UnsupportedInputError(f"invalid volatility grid flag {tag}={value!r}")
            active = value.lower() in _TRUE
        else:
            active = bool(value)
        if active:
            raise UnsupportedInputError(f"nonempty effective volatility report setting {tag}={value!r}")
    return rows[0]
