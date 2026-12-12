"""Resolve a fixed ORE Black–Scholes equity on an exact rates/FX factor prefix."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from xml.etree import ElementTree as ET

from .rates_fx_marginal import RatesFxMarginal, _project_rates_fx


# Exact false literals accepted by pinned ORE parseBool.
_FALSE = frozenset({"N", "NO", "FALSE", "False", "false", "0"})


@dataclass(frozen=True, slots=True)
class FixedEquityExtension:
    """One named equity coefficient and the original full correlation order.

    ``projection`` retains the raw source SHA-256 on its typed model and a
    separate hash of the IR/FX projection. The full matrix is never replaced
    by, or inferred from, the projected matrix.
    """

    projection: RatesFxMarginal
    name: str
    currency: str
    sigma: float
    correlation: tuple[tuple[float, ...], ...]

    @property
    def factor_order(self) -> tuple[str, ...]:
        return self.projection.full_factor_order


def _fields(
    node: ET.Element, required: set[str], *, optional: frozenset[str] = frozenset(),
) -> dict[str, ET.Element]:
    children = {child.tag: child for child in node}
    if ((node.text or "").strip() or len(children) != len(node)
            or not required <= children.keys() <= required | optional):
        raise ValueError(f"fixed equity extension has invalid {node.tag} fields")
    return children


def _leaf(node: ET.Element) -> str:
    if len(node) or node.attrib:
        raise ValueError(f"fixed equity extension requires a scalar {node.tag}")
    return (node.text or "").strip()


def _fixed_equity(model: ET.Element) -> tuple[str, str, float]:
    groups = {child.tag: child for child in model}
    if len(groups) != len(model):
        raise ValueError("fixed equity extension repeats a CrossAssetModel group")
    for group in ("CreditNames", "CreditModels", "CreditStates", "InflationIndices",
                  "InflationIndexModels", "Commodities", "CommodityModels"):
        node = groups.get(group)
        if node is not None and (len(node) or node.attrib or (node.text or "").strip()):
            raise ValueError(f"fixed equity extension does not support other factors or templates: {group}")

    equities = groups.get("Equities")
    configs = groups.get("EquityModels")
    if (equities is None or len(equities) != 1 or equities.attrib
            or configs is None or len(configs) != 1 or configs.attrib):
        raise ValueError("fixed equity extension requires exactly one named equity and model")
    name = _leaf(_fields(equities, {"Equity"})["Equity"])
    model_node = _fields(configs, {"CrossAssetLGM"})["CrossAssetLGM"]
    if not name or name == "default" or ":" in name or model_node.attrib != {"name": name}:
        raise ValueError("fixed equity extension requires an explicit matching equity model name")

    fields = _fields(model_node, {"Currency", "CalibrationType", "Sigma", "CalibrationOptions"})
    currency = _leaf(fields["Currency"])
    sigma_fields = _fields(fields["Sigma"], {"Calibrate", "ParamType", "TimeGrid", "InitialValue"})
    options = _fields(fields["CalibrationOptions"], {"Expiries"}, optional=frozenset({"Strikes"}))
    if (_leaf(fields["CalibrationType"]).casefold() != "none"
            or _leaf(sigma_fields["Calibrate"]) not in _FALSE
            or any(_leaf(node) for node in options.values())):
        raise ValueError("fixed equity extension requires no equity calibration or calibration basket")
    if (_leaf(sigma_fields["ParamType"]).casefold() != "constant"
            or _leaf(sigma_fields["TimeGrid"])):
        raise ValueError("fixed equity extension requires constant sigma and an empty time grid")
    source_sigma = _leaf(sigma_fields["InitialValue"])
    try:
        sigma = float(source_sigma)
    except ValueError as exc:
        raise ValueError("fixed equity sigma must be a single finite positive value") from exc
    if not isfinite(sigma) or sigma <= 0 or "_" in source_sigma or not source_sigma.isascii():
        raise ValueError("fixed equity sigma must be a single finite positive value")
    return name, currency, sigma


def _require_fixed_ir_fx(projection: RatesFxMarginal) -> None:
    model = projection.model.cross_asset
    for components, flags in (
        (model.rate_models, ("Volatility/Calibrate", "Reversion/Calibrate")),
        (model.fx_models, ("Sigma/Calibrate",)),
    ):
        for component in components:
            if (component.value("CalibrationType").casefold() != "none"
                    or any(component.value(flag) not in _FALSE for flag in flags)):
                raise ValueError("fixed equity extension requires inactive IR and FX calibration")


def resolve_fixed_equity_extension(raw: bytes) -> FixedEquityExtension:
    """Read one explicit constant-sigma EQ component; reject other model scopes.

    Missing native correlation pairs are zero, but any explicitly named pair
    must be unique and already in native IR/FX/EQ orientation. The full source
    matrix is validated as unsalvaged before the rates/FX model is projected.
    Market references, RNG stream and trade eligibility are separate bindings.
    """
    root = ET.fromstring(raw)
    models = root.findall("./CrossAssetModel")
    parameters = root.findall("./Parameters")
    if root.tag != "Simulation" or len(models) != 1 or len(parameters) != 1:
        raise ValueError("fixed equity extension requires one Simulation Parameters and CrossAssetModel")
    if len({child.tag for child in parameters[0]}) != len(parameters[0]):
        raise ValueError("fixed equity extension repeats a simulation parameter")
    name, currency, sigma = _fixed_equity(models[0])
    projection, correlation = _project_rates_fx(
        root, sha256(raw).hexdigest(), fixed_equity_name=name)
    if (projection.model.process.discretization != "Exact"
            or projection.model.process.scenario != "Simple"):
        raise ValueError("fixed equity extension requires Exact Simple scenarios")
    if currency not in projection.model.cross_asset.currencies:
        raise ValueError("fixed equity currency must be explicitly modelled")
    _require_fixed_ir_fx(projection)
    assert correlation is not None  # always supplied for the named fixed EQ axis
    return FixedEquityExtension(projection, name, currency, sigma, correlation)


__all__ = ["FixedEquityExtension", "resolve_fixed_equity_extension"]
