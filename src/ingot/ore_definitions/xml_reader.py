"""Internal simulation XML reader helpers."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import xml.etree.ElementTree as ET
from ingot.ore_definitions.types import SimulationXmlDefinitions
from ingot.ore_definitions._xml_common import SimulationXmlError, parse_period, _children, _one, _check_children
from ingot.ore_definitions._parameters import _parse_parameters
from ingot.ore_definitions._model import _parse_cross_asset_model
from ingot.ore_definitions._market import _parse_market
from ingot.ore_definitions._capability import _execution_capability


def _root_simulation(source: str | Path | ET.Element) -> ET.Element:
    try:
        if isinstance(source, ET.Element):
            root = source
        elif isinstance(source, Path):
            root = ET.parse(source).getroot()
        elif source.lstrip().startswith("<"):
            root = ET.fromstring(source)
        else:
            root = ET.parse(Path(source)).getroot()
    except (ET.ParseError, OSError, ValueError) as exc:
        raise SimulationXmlError(f"could not read simulation XML: {exc}") from exc
    if root.tag == "Simulation":
        return root
    candidates = _children(root, "Simulation")
    if len(candidates) != 1:
        raise SimulationXmlError("XML must contain exactly one Simulation root or child")
    return candidates[0]


def parse_simulation_xml(source: str | Path | ET.Element, *,
                         valuation_date: date | None = None) -> SimulationXmlDefinitions:
    """Parse simulation.xml without calibrating a model or starting a scenario engine.

    valuation_date is the explicit clock reference used to resolve grid
    tenors into dates and model times. Market-only files parse without one and
    remain available to deterministic-risk callers.
    """
    simulation = _root_simulation(source)
    _check_children(simulation, {"Parameters", "CrossAssetModel", "Market"})
    parameters_node = _one(simulation, "Parameters")
    model_node = _one(simulation, "CrossAssetModel")
    market_node = _one(simulation, "Market")
    warnings: list[str] = []

    parameters = (
        _parse_parameters(parameters_node, valuation_date)
        if parameters_node is not None else None
    )
    model = (
        _parse_cross_asset_model(
            model_node,
            parameters.discretization if parameters is not None else None,
            warnings,
        )
        if model_node is not None else None
    )
    market = _parse_market(market_node) if market_node is not None else None
    return SimulationXmlDefinitions(
        parameters=parameters,
        cross_asset_model=model,
        market=market,
        execution_capability=_execution_capability(parameters, model, market),
        warnings=tuple(warnings),
    )
