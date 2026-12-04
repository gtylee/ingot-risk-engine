"""Definitions reader for ORE simulation XML inputs."""

from ingot.ore_definitions.types import (
    CloseOutGrid,
    CorrelationSpec,
    CrossAssetModel,
    ExecutionCapability,
    GridInput,
    LgmModelSpec,
    LgmParameterSpec,
    MarketDefinition,
    MarketNodeTenors,
    ModelResolution,
    Parameters,
    PeriodSpec,
    ResolvedDateGrid,
    SimulationXmlDefinitions,
    XmlElementRecord,
    YieldCurveConfiguration,
)
from ingot.ore_definitions.xml_reader import SimulationXmlError, parse_period, parse_simulation_xml

__all__ = [
    "CloseOutGrid",
    "CorrelationSpec",
    "CrossAssetModel",
    "ExecutionCapability",
    "GridInput",
    "LgmModelSpec",
    "LgmParameterSpec",
    "MarketDefinition",
    "MarketNodeTenors",
    "ModelResolution",
    "Parameters",
    "PeriodSpec",
    "ResolvedDateGrid",
    "SimulationXmlDefinitions",
    "SimulationXmlError",
    "XmlElementRecord",
    "YieldCurveConfiguration",
    "parse_period",
    "parse_simulation_xml",
]
