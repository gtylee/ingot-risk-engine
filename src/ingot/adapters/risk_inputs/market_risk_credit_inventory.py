"""Source-built configured survival-probability nodes for combined MarketRisk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.ore_credit_risk_nodes import credit_grid, shifts_for
from ingot.adapters.risk_inputs.ore_credit_risk_source import build_source_hazard, read_credit_risk_source
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class ConfiguredCreditNode:
    shift: ResolvedShift
    base_value: float
    shift_size: float

    def __post_init__(self) -> None:
        if not isfinite(self.base_value) or not isfinite(self.shift_size) or self.shift_size <= 0:
            raise ValueError("configured credit node values must be finite with a positive shift")


@dataclass(frozen=True, slots=True)
class ConfiguredCreditInventory:
    entries: tuple[ConfiguredCreditNode, ...]
    omitted_factors: tuple[str, ...] = ()


def build_configured_credit_inventory(
    ore_xml: Path, *, allow_separate_sensitivity_engine: bool = False,
) -> ConfiguredCreditInventory:
    """Sample source HazardRate curves on ORE's aligned configured grid."""
    source = read_credit_risk_source(
        ore_xml, require_contracts=False,
        allow_separate_sensitivity_engine=allow_separate_sensitivity_engine)
    sensitivity = ET.parse(source.paths["sensitivityFile"]).getroot()
    simulation = ET.parse(source.paths["simulationFile"]).getroot()
    _, align = par_controls(source.sensitivity_parameters)
    sim_section = simulation.find("./Market/DefaultCurves")
    names = tuple(dict.fromkeys(
        (node.text or "").strip() for node in sim_section.findall("./Names/Name")
        if (node.text or "").strip())) if sim_section is not None else ()
    entries, omitted = [], []
    for name in names:
        node = next((candidate for candidate in sensitivity.findall("./CreditCurves/CreditCurve")
                     if candidate.get("name") == name), None)
        if node is None:
            continue  # The source does not request a sensitivity factor for this market name.
        try:
            curve, recovery = build_source_hazard(source, name)
            shifts = shifts_for(node, family="SURVIVAL_PROBABILITY", name=name,
                                currency=(node.findtext("Currency") or "").strip(), template="")
            grid = credit_grid(source, name, curve, recovery, simulation=simulation,
                               config=node, align=align)
        except (UnsupportedInputError, ValueError, RuntimeError):
            omitted.append(f"SurvivalProbability/{name}")
            continue
        if len(shifts) != len(grid.averages) or tuple(
                shift.key.coordinate_value("pillar") for shift in shifts) != grid.tenors:
            omitted.append(f"SurvivalProbability/{name}")
            continue
        for index, (shift, value) in enumerate(zip(shifts, grid.averages, strict=True)):
            resolved = ResolvedShift(
                shift.key,
                OREFactorLabel("SurvivalProbability", name, index),
                BuiltNodeKey(f"DefaultCurves/{name}/{shift.key.coordinate_value('pillar')}"),
                "DefaultCurves", "average_hazard", "decimal",
                (node.findtext("Currency") or "").strip(), "credit",
                shift.size, shift.kind, shift.scheme,
            )
            # QL expresses zero hazard as -0.0 through -log(1); native report
            # formatting canonicalizes this to positive zero.
            entries.append(ConfiguredCreditNode(resolved, 0.0 if value == 0.0 else value, shift.size))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedInputError("configured credit inventory contains duplicate factor keys")
    source.assert_unchanged()
    return ConfiguredCreditInventory(tuple(entries), tuple(sorted(omitted)))
