"""Source guards for the narrow public par-stress conversion route."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_scope import _safe_input_file
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.xml_reader import SimulationXmlError, parse_simulation_xml


_NATIVE_DEFAULT_ACCURACY = 1e-8
_PROVEN_SOLVER_ACCURACY = 1e-9


def simulation_curve_source(input_dir: Path, filename: str, *, currency: str,
                             index: str, supported_tenors: tuple[str, ...]):
    """Bind the exact selected ORE simulation-market curve configuration.

    The public pilot implements only the pinned native default curve
    configuration: one EUR currency, one selected named index, and the
    LogLinear/FlatZero curve policy used by the spreaded evaluator.
    """
    path = _safe_input_file(input_dir, filename, "parStressConversion simulation market")
    try:
        root = ET.parse(path).getroot()
        if root.tag != "Simulation":
            raise UnsupportedInputError("parStressConversion marketConfigFile must have a Simulation root")
        if tuple(child.tag for child in root) != ("Market",):
            raise UnsupportedInputError(
                "parStressConversion supports only a standalone Simulation Market block")
        market_node = root.find("./Market")
        if market_node is None:
            raise UnsupportedInputError("parStressConversion simulation source has no Market")
        allowed_market_nodes = {
            "BaseCurrency", "Currencies", "YieldCurves", "Indices", "BenchmarkCurves", "CurveAlgebra",
        }
        if any(child.tag not in allowed_market_nodes for child in market_node):
            raise UnsupportedInputError("parStressConversion simulation Market contains an unrepresented subblock")
        curve_nodes = market_node.findall("./YieldCurves/Configuration")
        if len(curve_nodes) != 1 or curve_nodes[0].get("curve") not in (None, ""):
            raise UnsupportedInputError(
                "parStressConversion supports only the implicit default YieldCurves configuration")
        algebra_nodes = market_node.findall("./CurveAlgebra")
        if any(node.attrib or list(node) or (node.text or "").strip() for node in algebra_nodes):
            raise UnsupportedInputError("parStressConversion does not represent populated CurveAlgebra rules")
        benchmark_nodes = market_node.findall("./BenchmarkCurves")
        if any(node.attrib or list(node) or (node.text or "").strip() for node in benchmark_nodes):
            raise UnsupportedInputError("parStressConversion does not represent populated BenchmarkCurves")
        definitions = parse_simulation_xml(root)
    except (OSError, ET.ParseError, SimulationXmlError) as exc:
        raise UnsupportedInputError(f"parStressConversion simulation source is invalid: {exc}") from exc
    market = definitions.market
    if market is None:
        raise UnsupportedInputError("parStressConversion simulation source has no Market")
    if market.base_currency != currency or market.currencies != (currency,) or market.indices != (index,):
        raise UnsupportedInputError(
            "parStressConversion simulation market roles do not exactly match its EUR discount and named index axes")
    if len(market.yield_curve_configurations) != 1:
        raise UnsupportedInputError("parStressConversion supports one default simulation YieldCurves configuration")
    curve = market.yield_curve_configurations[0]
    if curve.curve != "default" or not curve.tenors:
        raise UnsupportedInputError("parStressConversion needs an explicit default simulation curve tenor grid")
    simulation_tenors = tuple(item.source.upper() for item in curve.tenors)
    if len(set(simulation_tenors)) != len(simulation_tenors):
        raise UnsupportedInputError("parStressConversion simulation curve tenors must be unique")
    if not set(simulation_tenors) <= set(supported_tenors):
        raise UnsupportedInputError(
            "parStressConversion simulation curve tenors must be represented by the selected sensitivity axes")
    if curve.interpolation != "LogLinear" or curve.extrapolation != "FlatZero":
        raise UnsupportedInputError(
            "parStressConversion supports only the source-selected LogLinear/FlatZero simulation curve")
    return path, curve.interpolation, curve.extrapolation


def solver_accuracy(analytic: ET.Element) -> float:
    """Read accuracy without discarding a caller's valid but unsupported value.

    Pinned ORE defaults its Brent x-accuracy to 1e-8. The candidate retains
    the stricter 1e-9 setting used by the checked 74-row numerical control;
    that tighter setting is intentionally kept for omitted accuracy. An
    explicit accuracy is accepted only when it is exactly represented by the
    current solver path.
    """
    for unsupported in ("lowerBound", "upperBound"):
        if analytic.findall(f"./Parameter[@name='{unsupported}']"):
            raise UnsupportedInputError(f"parStressConversion does not represent the {unsupported} parameter")
    nodes = analytic.findall("./Parameter[@name='accuracy']")
    if len(nodes) > 1:
        raise UnsupportedInputError("parStressConversion accuracy parameter is duplicated")
    if not nodes:
        return _PROVEN_SOLVER_ACCURACY
    node = nodes[0]
    if set(node.attrib) != {"name"} or len(node):
        raise UnsupportedInputError("parStressConversion accuracy parameter is malformed")
    try:
        value = float((node.text or "").strip())
    except (ValueError, OverflowError) as exc:
        raise UnsupportedInputError("parStressConversion accuracy must be finite and positive") from exc
    if not isfinite(value) or value <= 0.0:
        raise UnsupportedInputError("parStressConversion accuracy must be finite and positive")
    if value != _PROVEN_SOLVER_ACCURACY:
        raise UnsupportedInputError(
            "parStressConversion explicit accuracy differs from the proven 1e-9 solver setting")
    return _PROVEN_SOLVER_ACCURACY


__all__ = ["simulation_curve_source", "solver_accuracy", "_NATIVE_DEFAULT_ACCURACY"]
