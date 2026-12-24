"""Source-only configured equity-volatility simulation states."""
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
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredEquityVolatility:
    shift: ResolvedShift
    base_value: float
    shift_size: float


def build_configured_equity_volatility_inventory(
    ore_xml: Path, *, sources: InventorySources | None = None,
) -> tuple[ConfiguredEquityVolatility, ...]:
    """Read selected equity ATM sources and configured simulated expiry nodes.

    This is a market inventory, not trade repricing. It requires the selected
    pricing, simulation and sensitivity roles to resolve the same physical
    equity-volatility surface and requires the configured source surface to be
    a single ATM quote, matching the supported ORE flat-source construction.
    """
    bind = bind_source_file if sources is None else sources.bind
    read_quotes = read_ore_market_quotes if sources is None else sources.market_quotes
    source = build_equity_risk_source(Path(ore_xml).resolve(), require_terms=False,
                                      require_par_reporting=False)
    entry = ET.parse(source.entrypoint).getroot()
    roles = resolve_market_roles(entry, source.request.market_config_file)
    pricing = roles["pricing"]
    simulation_role = roles.get("simulation", pricing)
    sensitivity_role = roles.get("sensitivity", pricing)
    sim_root = ET.parse(source.simulation_file).getroot()
    simulation = sim_root.find("./Market/EquityVolatilities")
    if simulation is None:
        return ()
    flag = (simulation.findtext("Simulate") or "false").strip().casefold()
    if flag not in {"true", "y", "1"}:
        return ()
    if (simulation.findtext("SimulateATMOnly") or "false").strip().casefold() not in {"true", "y", "1"}:
        raise UnsupportedSensitivityError("equity-vol inventory requires ATM-only simulated states")
    names = tuple((node.text or "").strip() for node in simulation.findall("./Names/Name"))
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise UnsupportedSensitivityError("simulated equity-vol names must be nonempty and unique")
    simulation_expiries = tuple(x.strip() for x in (simulation.findtext("Expiries") or "").split(","))
    if not simulation_expiries or any(not x for x in simulation_expiries) or len(set(simulation_expiries)) != len(simulation_expiries):
        raise UnsupportedSensitivityError("simulated equity-vol expiry grid is missing or repeated")

    sensitivity = ET.parse(source.sensitivity_file).getroot()
    configured = sensitivity.findall("./EquityVolatilities/EquityVolatility")
    by_name = {(node.get("equity") or "").strip(): node for node in configured}
    if len(by_name) != len(configured) or any(not key for key in by_name):
        raise UnsupportedSensitivityError("equity-vol sensitivity names must be unique")
    config_source = bind(source.request.curve_config_file, "equity volatility configuration")
    curve_config = ET.fromstring(config_source.contents)
    market_data = bind(source.request.market_data_file, "market data")
    entries: list[ConfiguredEquityVolatility] = []
    for name in names:
        node = by_name.get(name)
        if node is None:
            raise UnsupportedSensitivityError(f"equity-vol shift source for {name} is missing")
        refs = tuple(role.objects["EquityVolatilities"].values.get(name, "")
                     for role in (pricing, simulation_role, sensitivity_role))
        if not refs[0] or len(set(refs)) != 1:
            raise UnsupportedSensitivityError(f"equity-vol selected market roles differ for {name}")
        parts = refs[0].split("/")
        if len(parts) != 3 or parts[:2] != ["EquityVolatility", parts[1]] or not parts[1] or not parts[2]:
            raise UnsupportedSensitivityError(f"invalid selected equity-volatility reference for {name}")
        _, currency, curve_id = parts
        row = _selected_config(curve_config, "EquityVolatilities", "EquityVolatility", curve_id)
        if row.findtext("Currency") != currency or row.findtext("Dimension") != "ATM":
            raise UnsupportedSensitivityError(f"selected equity-volatility curve for {name} is not ATM in {currency}")
        source_expiries = tuple(x.strip() for x in (row.findtext("Expiries") or "").split(","))
        if len(source_expiries) != 1 or not source_expiries[0]:
            raise UnsupportedSensitivityError("equity-vol inventory requires one explicit source ATM expiry")
        quote = f"EQUITY_OPTION/RATE_LNVOL/{curve_id}/{currency}/{source_expiries[0]}/ATMF"
        quotes, duplicates = read_quotes(market_data.path, source.request.context.asof, {quote})
        if duplicates or quote not in quotes or not isfinite(quotes[quote]) or quotes[quote] <= 0:
            raise UnsupportedInputError(f"selected equity ATM quote {quote!r} is missing, duplicated, or invalid")
        shift_expiries = tuple(x.strip() for x in (node.findtext("ShiftExpiries") or "").split(","))
        if shift_expiries != simulation_expiries:
            raise UnsupportedSensitivityError(f"equity-vol risk and simulation grids differ for {name}")
        if (node.findtext("ShiftStrikes") or "").strip():
            raise UnsupportedSensitivityError("equity-vol inventory supports ATM-only shift grids")
        size, kind, scheme = _shift(node)
        for index, expiry in enumerate(simulation_expiries):
            key = RiskFactorKey("EQUITY_VOLATILITY", name, {"expiry": expiry, "strike": "ATM"})
            shift = ResolvedShift(
                key, OREFactorLabel("EquityVolatility", name, index),
                BuiltNodeKey(f"equity-volatility/{curve_id}/{expiry}/ATM"),
                "EquityVolatilities", "lognormal_volatility", "decimal", currency,
                "equity", size, kind, scheme)
            base = float(quotes[quote])
            entries.append(ConfiguredEquityVolatility(
                shift, base, base * size if kind == "relative" else size))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedSensitivityError("configured equity-vol inventory contains duplicate keys")
    source.require_current()
    if bind_source_file(config_source.path, "equity volatility configuration").sha256 != config_source.sha256:
        raise UnsupportedInputError("equity volatility configuration changed during inventory construction")
    return tuple(entries)
