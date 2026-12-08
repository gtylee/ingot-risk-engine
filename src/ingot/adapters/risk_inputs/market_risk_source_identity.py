"""Byte-level identity of the resolved ORE MarketRisk source dependency set."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.sensitivity.types import UnsupportedSensitivityError


def market_risk_source_paths(scope):
    """Resolve actual files selected by the entrypoint and typed risk scope."""
    request = scope.request
    root = ET.parse(scope.entrypoint).getroot()
    setup = _parameters(root.find("./Setup"), "Setup")
    paths = {
        "ore_xml": scope.entrypoint,
        "portfolio_file": _safe_input_file(request.input_dir, setup.get("portfolioFile", ""), "portfolio"),
        "pricing_engines_file": _safe_input_file(request.input_dir, setup.get("pricingEnginesFile", ""), "pricing engines"),
        "sensitivity_file": scope.sensitivity_file,
        "simulation_file": scope.simulation_file,
        "curve_config_file": request.curve_config_file,
        "conventions_file": request.conventions_file,
        "market_config_file": request.market_config_file,
        "market_data_file": request.market_data_file,
    }
    controls = dict(scope.sensitivity_controls)
    if controls.get("pricingEnginesFile"):
        sensitivity_engine = _safe_input_file(request.input_dir, controls["pricingEnginesFile"], "sensitivity pricing engines")
        if sensitivity_engine != paths["pricing_engines_file"]:
            paths["sensitivity_pricing_engines_file"] = sensitivity_engine
    if request.fixing_data_file is not None:
        paths["fixing_data_file"] = request.fixing_data_file
    return MappingProxyType(paths)


def market_risk_source_sha256(scope):
    """Hash the resolved input dependency set."""
    return MappingProxyType({name: sha256(path.read_bytes()).hexdigest()
                             for name, path in market_risk_source_paths(scope).items()})


def assert_market_risk_source_subset(valuation, hashes):
    """Reject a lane's path digest receipt unless it binds to common source paths.

    Identical bytes in an unrelated file do not establish the selected source.
    """
    canonical = {path.resolve(): valuation.source_sha256[name]
                 for name, path in market_risk_source_paths(valuation.scope).items()}
    if not hashes:
        raise UnsupportedSensitivityError("MarketRisk extension lacks a source receipt")
    for raw_path, digest in hashes:
        path = Path(raw_path).resolve()
        if canonical.get(path) != digest or sha256(path.read_bytes()).hexdigest() != digest:
            raise UnsupportedSensitivityError("MarketRisk extension source differs from common rate axes")


def assert_market_risk_sources_unchanged(valuation):
    """Reject mixing a cached rate state with modified source files."""
    if dict(valuation.source_sha256) != dict(market_risk_source_sha256(valuation.scope)):
        raise UnsupportedSensitivityError("aligned MarketRisk source identity changed after assembly")
