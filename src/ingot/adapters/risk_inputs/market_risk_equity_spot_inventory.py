"""Source-built configured equity spot nodes for combined MarketRisk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import _selected_config, _shift
from ingot.adapters.risk_inputs.ore_equity_risk_source import build_equity_risk_source
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import QuoteKey, RiskFactorKey, OREFactorLabel
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredEquitySpot:
    shift: ResolvedShift
    base_value: float
    shift_size: float

    def __post_init__(self) -> None:
        if not isfinite(self.base_value) or self.base_value <= 0 or not isfinite(self.shift_size) or self.shift_size <= 0:
            raise ValueError("configured equity spot must be positive with a finite positive shift")


@dataclass(frozen=True, slots=True)
class ConfiguredEquitySpotInventory:
    entries: tuple[ConfiguredEquitySpot, ...]
    omitted_factors: tuple[str, ...] = ()
    unresolved_selected_factors: tuple[str, ...] = ()


def build_configured_equity_spot_inventory(
    ore_xml: Path, *, sources: InventorySources | None = None,
) -> ConfiguredEquitySpotInventory:
    """Resolve spot bases from selected physical equity curves and raw quotes."""
    bind = bind_source_file if sources is None else sources.bind
    read_quotes = read_ore_market_quotes if sources is None else sources.market_quotes
    source = build_equity_risk_source(ore_xml, require_terms=False, require_par_reporting=False)
    root = ET.parse(source.entrypoint).getroot()
    roles = resolve_market_roles(root, source.request.market_config_file)
    sensitivity = ET.parse(source.sensitivity_file).getroot()
    simulation = ET.parse(source.simulation_file).getroot()
    config_source = bind(source.request.curve_config_file, "equity curve configuration")
    curve_config = ET.fromstring(config_source.contents)
    sim_equities = simulation.find("./Market/Equities")
    sim_names = ({(node.text or "").strip() for node in sim_equities.findall("./Names/Name")}
                 if sim_equities is not None else set())
    price_role, sim_role = roles["pricing"], roles.get("simulation", roles["pricing"])
    sensitivity_role = roles.get("sensitivity", price_role)
    market_data = bind(source.request.market_data_file, "market data")
    asof = source.request.context.asof
    entries, omitted, unresolved_selected = [], [], []

    def omit_selected(factor: str) -> None:
        omitted.append(factor)
        unresolved_selected.append(factor)

    configured = sensitivity.findall("./EquitySpots/EquitySpot")
    names = tuple((node.get("equity") or "").strip() for node in configured)
    if not all(names) or len(set(names)) != len(names):
        raise UnsupportedInputError("equity spot factors must have unique source names")
    for node in configured:
        name = (node.get("equity") or "").strip()
        if not name or not any((candidate.get("equity") or "").strip() == name
                               for candidate in sensitivity.findall("./EquitySpots/EquitySpot")):
            raise UnsupportedInputError("invalid configured equity spot identity")
        factor = f"EquitySpot/{name}"
        if name not in sim_names:
            omitted.append(factor)
            continue
        refs = [role.objects["EquityCurves"].values.get(name, "")
                for role in (price_role, sim_role, sensitivity_role)]
        if not any(refs):
            # A configured factor with no role binding is not selected by
            # this market. Native omits such dormant axes from its report.
            omitted.append(factor)
            continue
        if not refs[0] or len(set(refs)) != 1:
            omit_selected(factor)
            continue
        parts = refs[0].split("/")
        if len(parts) != 3 or parts[0] != "Equity":
            omit_selected(factor)
            continue
        _, currency, equity_id = parts
        try:
            selected = _selected_config(curve_config, "EquityCurves", "EquityCurve", equity_id)
        except (UnsupportedInputError, UnsupportedSensitivityError):
            omit_selected(factor)
            continue
        spot_id = (selected.findtext("SpotQuote") or "").strip()
        spot_parts = spot_id.split("/")
        if (len(spot_parts) != 4 or spot_parts[:2] != ["EQUITY", "PRICE"]
                or spot_parts[3] != currency):
            omit_selected(factor)
            continue
        quotes, duplicates = read_quotes(market_data.path, asof, {spot_id})
        if duplicates or spot_id not in quotes or not isfinite(quotes[spot_id]) or quotes[spot_id] <= 0:
            omit_selected(factor)
            continue
        size, kind, scheme = _shift(node)
        if kind not in {"absolute", "relative"}:
            omit_selected(factor)
            continue
        base = quotes[spot_id]
        effective_shift = base * size if kind == "relative" else size
        key = RiskFactorKey("EQUITY_SPOT", name)
        entries.append(ConfiguredEquitySpot(ResolvedShift(
            key, OREFactorLabel("EquitySpot", name, 0), QuoteKey(spot_id),
            "EquityCurves", "spot", "currency_per_unit", currency, "equity",
            size, kind, scheme), base, effective_shift))
    source.require_current()
    config_digest = bind_source_file(config_source.path, "equity curve configuration").sha256
    if config_digest != config_source.sha256:
        raise UnsupportedInputError("equity curve configuration changed during inventory construction")
    return ConfiguredEquitySpotInventory(
        tuple(entries), tuple(sorted(omitted)), tuple(sorted(unresolved_selected)))
