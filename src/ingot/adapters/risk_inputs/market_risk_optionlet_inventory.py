"""Source-built unlabelled optionlet nodes in native sensitivity configuration."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from ingot.adapters.risk_inputs.market_risk_capfloor import reprice_market_risk_capfloor
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class ConfiguredOptionletNode:
    shift: ResolvedShift
    base_value: float
    shift_size: float

    def __post_init__(self) -> None:
        if (not isfinite(self.base_value) or not isfinite(self.shift_size)
                or self.shift_size <= 0):
            raise ValueError("configured optionlet node values must be finite with a positive shift")


def build_configured_optionlet_inventory(ore_xml: Path) -> tuple[ConfiguredOptionletNode, ...]:
    """Build native ``Factor=na`` entries for shifted simulation nodes.

    ORE reports both semantic sensitivity factors and actual flattened
    simulation-market nodes.  The latter have no factor label, but are still
    in the native shift-size map when their configured expiry and strike
    exactly match the shift grid.  Their values must therefore come from the
    selected source-built cap/floor surface, independently of trade P&L.
    """
    valuation = reprice_market_risk_capfloor(Path(ore_xml).resolve())
    entries: list[ConfiguredOptionletNode] = []
    for surface in valuation.surfaces:
        factor_indices = {shift.label.index for shift in surface.shifts}
        if not all(isinstance(index, int) for index in factor_indices):
            raise ValueError("optionlet shift labels must use integer sensitivity indices")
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
                    raise ValueError("selected optionlet simulation node is not positive and finite")
                key = RiskFactorKey("OPTIONLET_VOLATILITY", surface.currency,
                                    {"expiry": shift_expiry, "strike": strike,
                                     "simulation_node": native_index})
                shift = ResolvedShift(
                    key, OREFactorLabel("OptionletVolatility", surface.currency, native_index),
                    BuiltNodeKey(f"CapFloorVolatilities/{surface.source_reference}/{native_index}"),
                    "CapFloorVolatilities", "normal_volatility", "decimal", surface.currency,
                    "interest_rate", surface.shifts[0].size, surface.shifts[0].kind,
                    surface.shifts[0].scheme,
                )
                entries.append(ConfiguredOptionletNode(shift, value, surface.shifts[0].size))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise ValueError("configured optionlet inventory contains duplicate semantic nodes")
    return tuple(entries)
