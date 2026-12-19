"""Source-built configured FX-volatility factor inventory for MarketRisk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_fx_volatility import build_market_risk_fx_volatility
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredFxVolNode:
    shift: ResolvedShift
    base_value: float
    actual_shift: float
    reported_base: float
    reported_shift: float

    def __post_init__(self) -> None:
        if (any(not isfinite(value) for value in
                (self.base_value, self.actual_shift, self.reported_base, self.reported_shift))
                or self.actual_shift <= 0 or self.reported_shift < 0):
            raise ValueError("configured FX volatility node state is invalid")


@dataclass(frozen=True, slots=True)
class ConfiguredFxVolInventory:
    entries: tuple[ConfiguredFxVolNode, ...]
    omitted_factors: tuple[str, ...] = ()


def build_configured_fx_vol_inventory(
    ore_xml: Path, *, trade_ids: tuple[str, ...], market_only_par: bool = False,
) -> ConfiguredFxVolInventory:
    """Build only pairs with a selected source, simulation and shift definition."""
    scope = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                             market_only_par=market_only_par)
    simulation = ET.parse(scope.simulation_file).getroot()
    sensitivity = ET.parse(scope.sensitivity_file).getroot()
    simulated = tuple(dict.fromkeys(
        (node.text or "").strip() for node in
        simulation.findall("./Market/FxVolatilities/CurrencyPairs/CurrencyPair")
        if (node.text or "").strip()))
    shifted = {node.get("ccypair", "").strip() for node in
               sensitivity.findall("./FxVolatilities/FxVolatility")}
    if "" in shifted:
        raise UnsupportedSensitivityError("FX volatility shift pair is empty")
    entries: list[ConfiguredFxVolNode] = []
    omitted: list[str] = []
    for pair in sorted(set(simulated) & shifted):
        try:
            surface = build_market_risk_fx_volatility(scope, pair)
        except UnsupportedSensitivityError:
            omitted.append(f"FXVolatility/{pair}")
            continue
        for shift in surface.shifts:
            value = surface.base_nodes[shift.key]
            applied = value * shift.size if shift.kind == "relative" else shift.size
            if not isfinite(value) or value <= 0 or not isfinite(applied) or applied <= 0:
                omitted.append(f"FXVolatility/{pair}")
                break
            available = surface.native_shift_size_available
            entries.append(ConfiguredFxVolNode(
                shift, value, applied, value if available else 0.0,
                applied if available else 0.0,
            ))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedSensitivityError("configured FX volatility inventory contains duplicate keys")
    return ConfiguredFxVolInventory(tuple(entries), tuple(sorted(set(omitted))))
