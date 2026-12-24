"""Source-built optionlet simulation states, independent of option trades."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_capfloor_volatility import (
    build_market_risk_optionlet_surface,
)
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_equity_risk_source import build_equity_risk_source
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.adapters.risk_inputs.market_risk_scope import _parameters
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredOptionletNode:
    shift: ResolvedShift
    base_value: float
    shift_size: float
    reported_base: float | None = None
    reported_shift: float | None = None

    def __post_init__(self) -> None:
        if (not isfinite(self.base_value) or not isfinite(self.shift_size)
                or self.base_value <= 0 or self.shift_size <= 0
                or self.reported_base is not None and (not isfinite(self.reported_base) or self.reported_base < 0)
                or self.reported_shift is not None and (not isfinite(self.reported_shift) or self.reported_shift < 0)):
            raise ValueError("configured optionlet node values must be finite and positive")


def _source_only_surfaces(ore_xml: Path, sources: InventorySources | None):
    """Construct selected stripped surfaces without using a trade valuation.

    The existing curve/surface builders own interpolation, stripping and
    configured shift-grid semantics. A source-only empty request supplies no
    trade dependencies; the full selected rates/FX role universe is resolved
    from the configured risk axes and then passed to those builders.
    """
    entrypoint = Path(ore_xml).resolve()
    source = build_equity_risk_source(entrypoint, require_terms=False,
                                      require_par_reporting=False)
    sim_root = ET.parse(source.simulation_file).getroot()
    simulation = sim_root.find("./Market/CapFloorVolatilities")
    if simulation is None:
        return source, ()
    flag = (simulation.findtext("Simulate") or "false").strip().casefold()
    if flag not in {"true", "y", "1"}:
        return source, ()
    currencies = tuple((node.text or "").strip() for node in simulation.findall("./Currencies/Currency"))
    if not currencies or any(not name for name in currencies) or len(set(currencies)) != len(currencies):
        raise UnsupportedSensitivityError("simulated optionlet currencies must be unique and explicit")
    sensitivity = ET.parse(source.sensitivity_file).getroot()
    currencies_needed = {node.get("ccy", "").strip()
                         for node in sensitivity.findall("./DiscountCurves/DiscountCurve")}
    indices_needed = {node.get("index", "").strip()
                      for node in sensitivity.findall("./IndexCurves/IndexCurve")}
    pair_names = tuple(node.get("ccypair", "").strip()
                       for node in sensitivity.findall("./FxSpots/FxSpot"))
    if (not currencies_needed or "" in currencies_needed or not indices_needed or "" in indices_needed
            or not pair_names or any(len(pair) != 6 for pair in pair_names)):
        raise UnsupportedSensitivityError("optionlet source market needs explicit rate and FX risk axes")
    pairs = {frozenset((pair[:3], pair[3:])) for pair in pair_names}
    audit = audit_market_risk_entrypoint(entrypoint)
    selected = resolve_market_risk_sensitivity_scope(
        source.sensitivity_file, audit, source.request, pairs, currencies_needed, indices_needed)
    _npv, align = par_controls(_parameters(
        ET.parse(entrypoint).getroot().find("./Analytics/Analytic[@type='sensitivity']"),
        "sensitivity analytic"))
    raw = build_market_risk_cross_currency_market(
        entrypoint, source.request, selected.sensitivity.shifts, sources=sources)
    scope = SimpleNamespace(entrypoint=entrypoint, request=source.request,
                            sensitivity_file=source.sensitivity_file,
                            simulation_file=source.simulation_file, align_pillars=align)
    risk = ET.parse(source.sensitivity_file).getroot()
    surfaces = []
    for currency in currencies:
        shifts = [node for node in risk.findall("./CapFloorVolatilities/CapFloorVolatility")
                  if node.get("ccy") == currency]
        if len(shifts) != 1 or not (shifts[0].findtext("Index") or "").strip():
            raise UnsupportedSensitivityError(f"optionlet source index for {currency} is missing or ambiguous")
        surfaces.append(build_market_risk_optionlet_surface(
            scope, raw, currency, shifts[0].findtext("Index").strip()))
    source.require_current()
    return source, tuple(surfaces)


def build_configured_optionlet_inventory(
    ore_xml: Path, *, sources: InventorySources | None = None,
) -> tuple[ConfiguredOptionletNode, ...]:
    """Build all semantic and unlabeled native simulation optionlet states."""
    _source, surfaces = _source_only_surfaces(Path(ore_xml).resolve(), sources)
    entries: list[ConfiguredOptionletNode] = []
    for surface in surfaces:
        for shift in surface.shifts:
            entries.append(ConfiguredOptionletNode(
                shift, surface.base_nodes[shift.key], shift.size,
                surface.reported_base_overrides.get(shift.key, surface.base_nodes[shift.key]),
                surface.reported_shift_overrides.get(shift.key, shift.size)))

        factor_indices = {shift.label.index for shift in surface.shifts}
        if not all(isinstance(index, int) for index in factor_indices):
            raise UnsupportedSensitivityError("optionlet shift labels must use integer sensitivity indices")
        for expiry_index, expiry_time in enumerate(surface.unadjusted_sim_times):
            if expiry_time not in surface.shift_times:
                continue
            shift_expiry_index = surface.shift_times.index(expiry_time)
            shift_expiry = surface.shifts[
                shift_expiry_index * len(surface.shift_strikes)
            ].key.coordinate_value("expiry")
            for strike_index, strike in enumerate(surface.simulation_strikes):
                if strike not in surface.shift_strikes:
                    continue
                native_index = expiry_index * len(surface.simulation_strikes) + strike_index
                if native_index in factor_indices:
                    continue
                value = surface.simulation_vols[expiry_index][strike_index]
                if not isfinite(value) or value <= 0:
                    raise UnsupportedSensitivityError("selected optionlet simulation node is not positive and finite")
                key = RiskFactorKey("OPTIONLET_VOLATILITY", surface.currency,
                                    {"expiry": shift_expiry, "strike": strike,
                                     "simulation_node": native_index})
                shift = ResolvedShift(
                    key, OREFactorLabel("OptionletVolatility", surface.currency, native_index),
                    BuiltNodeKey(f"CapFloorVolatilities/{surface.source_reference}/{native_index}"),
                    "CapFloorVolatilities", "normal_volatility", "decimal", surface.currency,
                    "interest_rate", surface.shifts[0].size, surface.shifts[0].kind,
                    surface.shifts[0].scheme)
                entries.append(ConfiguredOptionletNode(shift, value, surface.shifts[0].size))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedSensitivityError("configured optionlet inventory contains duplicate semantic nodes")
    return tuple(entries)
