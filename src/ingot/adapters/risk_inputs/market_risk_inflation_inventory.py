"""Source-built configured inflation scenario nodes for combined MarketRisk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_inflation_sensitivity import build_source_inflation_risk_market
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import ORESensitivityCurveSelection
from ingot.adapters.risk_inputs.ore_inflation_risk_config import (
    _aligned_inflation_dates, _resolve_shift, _shift_node,
)
from ingot.market_builders.inflation_scenarios import sample_inflation_risk_grid
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredInflationNode:
    shift: ResolvedShift
    base_value: float
    shift_size: float

    def __post_init__(self) -> None:
        if not isfinite(self.base_value) or not isfinite(self.shift_size) or self.shift_size <= 0:
            raise ValueError("configured inflation node values must be finite with a positive shift")


@dataclass(frozen=True, slots=True)
class ConfiguredInflationInventory:
    entries: tuple[ConfiguredInflationNode, ...]
    omitted_factors: tuple[str, ...] = ()


def build_configured_inflation_inventory(
    ore_xml: Path, *, curve_selection: ORESensitivityCurveSelection | None = None,
) -> ConfiguredInflationInventory:
    """Build configured ZC/YY nodes from selected source curves, not trade risk rows.

    The existing inflation market builder resolves the selected market role,
    nominal closure, quote recipes, fixings, and calibrates all selected curves.
    This adapter samples only configured simulation names and uses the same
    helper-aligned tenor dates as the established inflation sensitivity path.
    """
    state = build_source_inflation_risk_market(
        ore_xml, require_trades=False, curve_selection=curve_selection)
    simulation = ET.parse(state.source_paths["simulation_file"]).getroot()
    sensitivity = ET.parse(state.source_paths["sensitivity_file"]).getroot()
    conventions = ET.parse(state.source_paths["conventions_file"]).getroot()
    engines_path = state.source_paths.get(
        "sensitivity_pricing_engines_file", state.source_paths["pricing_engines_file"])
    engines = ET.parse(engines_path).getroot()
    swap_engines = [node for node in engines.findall("Product") if node.get("type") == "Swap"]
    if len(swap_engines) != 1:
        raise UnsupportedSensitivityError("inflation inventory needs one selected swap risk engine")
    template = (swap_engines[0].findtext("./EngineParameters/Parameter[@name='SensitivityTemplate']") or "").strip()

    curves = {}
    for calibration in state.portfolio.curves.values():
        curve = calibration.curve
        key = (curve.kind, curve.index_name)
        if key in curves:
            raise UnsupportedSensitivityError("selected inflation curve identity is ambiguous")
        curves[key] = curve

    families = (
        ("ZC", "ZeroInflationCurve", "ZeroInflationIndexCurves", "ZeroInflationIndexCurve",
         "zero_rate", "ZeroInflationIndexCurves"),
        ("YY", "YoYInflationCurve", "YYInflationIndexCurves", "YYInflationIndexCurve",
         "yoy_rate", "YYInflationIndexCurves"),
    )
    entries, omitted = [], []
    for kind, family, sim_section, sim_tag, value_type, role in families:
        sim = simulation.find(f"./Market/{sim_section}")
        names = tuple(dict.fromkeys(
            (node.text or "").strip() for node in sim.findall("./Names/Name") if (node.text or "").strip()
        )) if sim is not None else ()
        for name in names:
            factor_id = f"{family}/{name}"
            curve = curves.get((kind, name))
            if curve is None:
                omitted.append(factor_id)
                continue
            node = _shift_node(sensitivity, family, name)
            shift = _resolve_shift(sensitivity, family, name, template)
            if shift.kind != "absolute" or shift.scheme != "forward":
                raise UnsupportedSensitivityError("inflation inventory requires absolute-forward shifts")
            if state.aligned_pillars:
                dates = _aligned_inflation_dates(curve, node, conventions, shift.tenors)
            else:
                dates = tuple((ql.Date.from_date(curve.asof) + ql.Period(tenor)).to_date()
                              for tenor in shift.tenors)
            grid = sample_inflation_risk_grid(curve, shift.tenors, dates,
                                              aligned=state.aligned_pillars)
            curve_id = curve.curve_id.rsplit("/", 1)[-1]
            for index, (tenor, value) in enumerate(zip(shift.tenors, grid.rates, strict=True)):
                key = RiskFactorKey("ZERO_INFLATION_CURVE" if kind == "ZC" else "YOY_INFLATION_CURVE",
                                    name, {"tenor": tenor})
                resolved = ResolvedShift(
                    key, OREFactorLabel(family, name, index),
                    BuiltNodeKey(f"{'zero' if kind == 'ZC' else 'yoy'}-inflation-curve/{curve_id}/{name}/{tenor}"),
                    role, value_type, "decimal", curve.currency, "inflation",
                    shift.size, shift.kind, shift.scheme,
                )
                entries.append(ConfiguredInflationNode(resolved, value, shift.size))
    if len({entry.shift.key for entry in entries}) != len(entries):
        raise UnsupportedSensitivityError("configured inflation inventory contains duplicate factor keys")
    return ConfiguredInflationInventory(tuple(entries), tuple(sorted(omitted)))
