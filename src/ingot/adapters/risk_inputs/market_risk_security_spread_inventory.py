"""Source-built configured security-spread factors for MarketRisk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.source_binding import bind_source_file
from ingot.risk_factors import OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredSecuritySpread:
    shift: ResolvedShift
    base_value: float
    shift_size: float


@dataclass(frozen=True, slots=True)
class ConfiguredSecuritySpreadInventory:
    entries: tuple[ConfiguredSecuritySpread, ...]
    omitted_factors: tuple[str, ...] = ()


def _unique(parent: ET.Element, path: str, description: str) -> ET.Element | None:
    rows = parent.findall(path)
    if len(rows) > 1:
        raise UnsupportedSensitivityError(f"duplicate {description}")
    return rows[0] if rows else None


def _security_mapping(market_root: ET.Element, configuration: str, name: str) -> str | None:
    config = _unique(market_root, f"./Configuration[@id='{configuration}']", "market configuration")
    config_fields = config.findall("SecuritiesId") if config is not None else []
    if len(config_fields) > 1:
        raise UnsupportedSensitivityError("selected market configuration has duplicate SecuritiesId")
    selected_section = (config_fields[0].text or "") if config_fields else None
    if selected_section is not None and not selected_section.strip():
        raise UnsupportedSensitivityError("selected SecuritiesId is empty")
    default_config = _unique(market_root, "./Configuration[@id='default']", "default market configuration")
    default_fields = default_config.findall("SecuritiesId") if default_config is not None else []
    if len(default_fields) > 1:
        raise UnsupportedSensitivityError("default market configuration has duplicate SecuritiesId")
    default_section = (default_fields[0].text or "") if default_fields else None
    selected_section = selected_section or default_section or "default"

    def section(identifier: str) -> dict[str, str]:
        node = _unique(market_root, f"./Securities[@id='{identifier}']", "security mapping section")
        result: dict[str, str] = {}
        if node is None:
            return result
        for child in node:
            key = (child.get("name") or "").strip()
            value = (child.text or "").strip()
            if child.tag != "Security" or set(child.attrib) != {"name"} or not key or not value or key in result:
                raise UnsupportedSensitivityError("selected security mapping contains an invalid or duplicate entry")
            result[key] = value
        return result

    defaults = section(default_section or "default")
    chosen = section(selected_section)
    return chosen.get(name, defaults.get(name))


def _shift(node: ET.Element) -> tuple[float, str, str]:
    if any(child.get("key") for child in node):
        raise UnsupportedSensitivityError("keyed security spread shifts are unsupported")
    try:
        size = float(node.findtext("ShiftSize") or "nan")
    except (TypeError, ValueError) as exc:
        raise UnsupportedSensitivityError("invalid security spread shift size") from exc
    kind = (node.findtext("ShiftType") or "").strip().casefold()
    scheme = (node.findtext("ShiftScheme") or "Forward").strip().casefold()
    if not isfinite(size) or size <= 0 or kind not in {"absolute", "relative"} or scheme not in {"forward", "central", "backward"}:
        raise UnsupportedSensitivityError("unsupported security spread shift")
    return size, kind, scheme


def build_configured_security_spread_inventory(
    ore_xml: Path, *, trade_ids: tuple[str, ...], market_only_par: bool = False,
    sources: InventorySources | None = None,
) -> ConfiguredSecuritySpreadInventory:
    """Resolve simulated security spreads through selected market aliases and curve quotes."""
    bind = bind_source_file if sources is None else sources.bind
    read_quotes = read_ore_market_quotes if sources is None else sources.market_quotes
    scope = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                             market_only_par=market_only_par)
    sensitivity = ET.parse(scope.sensitivity_file).getroot()
    simulation = ET.parse(scope.simulation_file).getroot()
    market_source = bind(scope.request.market_config_file, "market configuration")
    market = ET.fromstring(market_source.contents)
    curve_source = bind(scope.request.curve_config_file, "curve configuration")
    curve_config = ET.fromstring(curve_source.contents)
    simulation_section = simulation.find("./Market/Securities")
    configured = sensitivity.findall("./SecuritySpreads/SecuritySpread")
    names = tuple((node.get("security") or "").strip() for node in configured)
    if any(not name for name in names) or len(set(names)) != len(names):
        raise UnsupportedSensitivityError("security spread factors must have unique source names")
    if simulation_section is None or (simulation_section.findtext("Simulate") or "").strip().casefold() not in {"true", "y", "1"}:
        return ConfiguredSecuritySpreadInventory((), tuple(sorted(f"SecuritySpread/{name}" for name in names)))
    simulated = {(node.text or "").strip() for node in simulation_section.findall("./Names/Name")}
    if "" in simulated or len(simulated) != len(simulation_section.findall("./Names/Name")):
        raise UnsupportedSensitivityError("simulation security names are empty or duplicated")
    role = scope.request.market_config_file
    entry_root = ET.parse(scope.entrypoint).getroot()
    from ingot.adapters.ore_market_selection import resolve_market_roles
    selected_role = resolve_market_roles(entry_root, role)["sensitivity"]
    entries: list[ConfiguredSecuritySpread] = []
    omitted: list[str] = []
    quote_ids: dict[str, str] = {}
    metadata: list[tuple[str, ET.Element, float, str, str, str]] = []
    for node in configured:
        name = (node.get("security") or "").strip()
        if name not in simulated:
            omitted.append(f"SecuritySpread/{name}")
            continue
        reference = _security_mapping(market, selected_role.selected_configuration, name)
        parts = reference.split("/") if reference else ()
        if len(parts) != 2 or parts[0] != "Security":
            omitted.append(f"SecuritySpread/{name}")
            continue
        curve_id = parts[1]
        curves = [row for row in curve_config.findall("./Securities/Security")
                  if (row.findtext("CurveId") or "").strip() == curve_id]
        if len(curves) != 1:
            omitted.append(f"SecuritySpread/{name}")
            continue
        quote_id = (curves[0].findtext("SpreadQuote") or "").strip()
        if not quote_id:
            omitted.append(f"SecuritySpread/{name}")
            continue
        size, kind, scheme = _shift(node)
        if kind != "absolute" or scheme != "forward":
            raise UnsupportedSensitivityError("security spread inventory requires absolute-forward shifts")
        quote_ids[name] = quote_id
        metadata.append((name, node, size, kind, scheme, quote_id))
    quotes, _duplicates = read_quotes(
        scope.request.market_data_file, scope.request.context.asof, set(quote_ids.values()), require_all=False)
    for name, _node, size, kind, scheme, quote_id in metadata:
        base = quotes.get(quote_id)
        # ORE's CSV loader keeps the first source/date/name observation; the
        # shared reader returns that value and separately reports later rows.
        if base is None or not isfinite(base):
            omitted.append(f"SecuritySpread/{name}")
            continue
        applied = base * size if kind == "relative" else size
        if not isfinite(applied) or applied <= 0:
            omitted.append(f"SecuritySpread/{name}")
            continue
        key = RiskFactorKey("SECURITY_SPREAD", name, {"pillar": "spread"})
        shift = ResolvedShift(key, OREFactorLabel("SecuritySpread", name, 0), QuoteKey(quote_id),
                              "Securities", "spread", "decimal", None, "security", size, kind, scheme)
        entries.append(ConfiguredSecuritySpread(shift, base, applied))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedSensitivityError("configured security spread inventory contains duplicate keys")
    if bind_source_file(market_source.path, "market configuration").sha256 != market_source.sha256:
        raise UnsupportedSensitivityError("market configuration changed during security inventory construction")
    if bind_source_file(curve_source.path, "curve configuration").sha256 != curve_source.sha256:
        raise UnsupportedSensitivityError("curve configuration changed during security inventory construction")
    return ConfiguredSecuritySpreadInventory(tuple(entries), tuple(sorted(set(omitted))))
