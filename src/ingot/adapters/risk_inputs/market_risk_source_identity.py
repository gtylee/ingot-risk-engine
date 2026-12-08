"""Byte-level identity of the resolved ORE MarketRisk source dependency set."""
from __future__ import annotations

from hashlib import sha256
from types import MappingProxyType
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.sensitivity.types import UnsupportedSensitivityError


def market_risk_source_sha256(scope):
    """Hash actual files selected by the entrypoint and the typed risk scope."""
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
    return MappingProxyType({name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()})


def assert_market_risk_sources_unchanged(valuation):
    """Reject mixing a cached rate state with modified source files."""
    if dict(valuation.source_sha256) != dict(market_risk_source_sha256(valuation.scope)):
        raise UnsupportedSensitivityError("aligned MarketRisk source identity changed after assembly")
