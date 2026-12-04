"""Internal simulation XML reader helpers."""
from __future__ import annotations

from math import isfinite
import re
import xml.etree.ElementTree as ET
from ingot.ore_definitions.types import PeriodSpec


class SimulationXmlError(ValueError):
    """Malformed, unknown, or unsupported simulation XML input."""


_PERIOD_RE = re.compile(r"\s*(\d+)\s*([DWMY])\s*", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"[A-Z]{3}\Z")
_KNOWN_SEQUENCES = {
    "sobolbrowniangenerator": "SobolBrownianGenerator",
    "sobolbrownianbridge": "SobolBrownianBridge",
    "burley2020sobolbrownianbridge": "Burley2020SobolBrownianBridge",
    "sobol": "Sobol",
    "mersennetwister": "MersenneTwister",
    "mersennetwisterantithetic": "MersenneTwisterAntithetic",
}
_PARAMETER_FIELDS = {
    "Calendar", "DayCounter", "Grid", "Sequence", "Seed", "Samples",
    "Ordering", "DirectionIntegers", "CloseOutLag", "MporMode",
    "TimeStepsPerYear", "Discretization",
}
_MODEL_FIELDS = {
    "Discretization", "SalvagingAlgorithm", "IntegrationPolicy",
    "PiecewiseIntegration", "DomesticCcy", "Currencies", "Equities",
    "InflationIndices", "CreditNames", "Commodities", "BootstrapTolerance",
    "Measure", "InterestRateModels", "ForeignExchangeModels", "EquityModels",
    "InflationIndexModels", "CreditModels", "CommodityModels",
    "CreditStates", "InstantaneousCorrelations",
}
_MARKET_FIELDS = {
    "BaseCurrency", "Currencies", "BenchmarkCurves", "YieldCurves", "Indices",
    "SwapIndices", "FxRates", "SwaptionVolatilities", "YieldVolatilities",
    "Correlations", "CapFloorVolatilities", "YYCapFloorVolatilities",
    "CPICapFloorVolatilities", "DefaultCurves", "Equities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "ZeroInflationIndexCurves",
    "YYInflationIndexCurves", "AggregationScenarioDataIndices",
    "AggregationScenarioDataCurrencies", "Securities", "CPRs",
    "BaseCorrelations", "Commodities", "CommodityVolatilities", "CreditStates",
    "AggregationScenarioDataCreditStates", "AggregationScenarioDataSurvivalWeights",
    "CurveAlgebra",
}
_VOLATILITY_SECTIONS = {
    "SwaptionVolatilities", "YieldVolatilities", "CapFloorVolatilities",
    "YYCapFloorVolatilities", "CPICapFloorVolatilities", "CDSVolatilities",
    "FxVolatilities", "EquityVolatilities", "CommodityVolatilities",
}


def parse_period(value: str, *, allow_zero: bool = False) -> PeriodSpec:
    match = _PERIOD_RE.fullmatch(value)
    if not match:
        raise SimulationXmlError(
            f"invalid period {value!r}; expected an integer followed by D, W, M, or Y"
        )
    amount = int(match.group(1))
    if amount == 0 and not allow_zero:
        raise SimulationXmlError(f"period {value!r} must be positive")
    return PeriodSpec(amount, match.group(2).upper(), value.strip().upper())

def _children(node: ET.Element, name: str | None = None) -> list[ET.Element]:
    children = list(node)
    return children if name is None else [child for child in children if child.tag == name]


def _one(node: ET.Element, name: str, *, required: bool = False) -> ET.Element | None:
    found = _children(node, name)
    if len(found) > 1:
        raise SimulationXmlError(f"{node.tag} contains duplicate {name} elements")
    if required and not found:
        raise SimulationXmlError(f"{node.tag} is missing required {name}")
    return found[0] if found else None


def _text(node: ET.Element, name: str, *, required: bool = False,
          default: str | None = None) -> str | None:
    child = _one(node, name, required=required)
    if child is None:
        return default
    value = (child.text or "").strip()
    if required and not value:
        raise SimulationXmlError(f"{node.tag}/{name} must not be empty")
    return value


def _check_children(node: ET.Element, allowed: set[str], *,
                    repeatable: frozenset[str] = frozenset()) -> None:
    seen: set[str] = set()
    for child in _children(node):
        if child.tag not in allowed:
            raise SimulationXmlError(f"unknown {node.tag} field {child.tag!r}")
        if child.tag in seen and child.tag not in repeatable:
            raise SimulationXmlError(f"{node.tag} contains duplicate {child.tag} elements")
        seen.add(child.tag)


def _check_attributes(node: ET.Element, allowed: set[str]) -> None:
    unknown = set(node.attrib) - allowed
    if unknown:
        raise SimulationXmlError(
            f"unknown {node.tag} attribute(s): {', '.join(sorted(unknown))}"
        )


def _parse_list_text(node: ET.Element, name: str, *, required: bool = False) -> tuple[str, ...]:
    values: list[str] = []
    for child in _children(node, name):
        values.extend(item.strip() for item in (child.text or "").split(",") if item.strip())
    if required and not values:
        raise SimulationXmlError(f"{node.tag}/{name} must contain at least one value")
    return tuple(values)


def _parse_float_list(node: ET.Element, name: str, *, required: bool = False) -> tuple[float, ...]:
    raw = _parse_list_text(node, name, required=required)
    try:
        values = tuple(float(value) for value in raw)
    except ValueError as exc:
        raise SimulationXmlError(f"{node.tag}/{name} must contain numeric values") from exc
    if any(not isfinite(value) for value in values):
        raise SimulationXmlError(f"{node.tag}/{name} values must be finite")
    return values


def _parse_bool(value: str, label: str) -> bool:
    key = value.strip().casefold()
    if key in {"true", "1", "yes"}:
        return True
    if key in {"false", "0", "no"}:
        return False
    raise SimulationXmlError(f"{label} must be true or false, got {value!r}")
