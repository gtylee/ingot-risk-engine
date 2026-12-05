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
from ingot.ore_definitions.sensitivity import (
    RiskDefinitionError, SensitivityDefinitions, SourceShift, parse_sensitivity_xml,
)
from ingot.ore_definitions.stress import StressCase, StressDefinitions, StressShift, parse_stress_xml
from ingot.ore_definitions.curves import CurvesRequest, UnsupportedCurvesReport

__all__ = [
    "CloseOutGrid",
    "CorrelationSpec",
    "CrossAssetModel",
    "CurvesRequest",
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
    "RiskDefinitionError",
    "SensitivityDefinitions",
    "SourceShift",
    "StressCase",
    "StressDefinitions",
    "StressShift",
    "UnsupportedCurvesReport",
    "parse_sensitivity_xml",
    "parse_stress_xml",
]
