"""Byte-level identity of the resolved ORE MarketRisk source dependency set."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.sensitivity.types import UnsupportedSensitivityError


def _engine_file(scope, value: str, label: str) -> Path:
    request = scope.request
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = request.input_dir / candidate
    candidate = candidate.resolve()
    selected = request.source_files.get("pricingEnginesFile")
    case_root = (scope.entrypoint.parent.parent if scope.entrypoint.parent.name.casefold() == "input"
                 else scope.entrypoint.parent)
    external_root = case_root.parent if case_root.name.casefold() == "marketrisk" else case_root
    if candidate.is_relative_to(request.input_dir) and candidate.is_file():
        return candidate
    # The option-only ORE examples intentionally reference shared engine XML
    # in the parent Examples/Input directory. Trust only the path that the
    # explicit empty-portfolio request resolver bound from this entrypoint.
    if (not scope.par_sensitivity and selected is not None
            and candidate.is_relative_to(external_root.resolve()) and candidate.is_file()):
        return candidate
    raise UnsupportedSensitivityError(f"{label} is outside the selected ORE input directory")


def market_risk_engine_files(scope):
    """Resolve pricing and sensitivity engine XML paths from their ORE controls."""
    root = ET.parse(scope.entrypoint).getroot()
    setup = _parameters(root.find("./Setup"), "Setup")
    controls = dict(scope.sensitivity_controls)
    pricing = _engine_file(scope, setup.get("pricingEnginesFile", ""), "pricing engines")
    sensitivity = _engine_file(scope, controls.get("pricingEnginesFile", setup.get("pricingEnginesFile", "")),
                               "sensitivity pricing engines")
    return pricing, sensitivity


def market_risk_source_paths(scope):
    """Resolve actual files selected by the entrypoint and typed risk scope."""
    request = scope.request
    root = ET.parse(scope.entrypoint).getroot()
    setup = _parameters(root.find("./Setup"), "Setup")
    pricing_engines, sensitivity_engines = market_risk_engine_files(scope)
    paths = {
        "ore_xml": scope.entrypoint,
        "portfolio_file": _safe_input_file(request.input_dir, setup.get("portfolioFile", ""), "portfolio"),
        "pricing_engines_file": pricing_engines,
        "sensitivity_file": scope.sensitivity_file,
        "simulation_file": scope.simulation_file,
        "curve_config_file": request.curve_config_file,
        "conventions_file": request.conventions_file,
        "market_config_file": request.market_config_file,
        "market_data_file": request.market_data_file,
    }
    if sensitivity_engines != pricing_engines:
        paths["sensitivity_pricing_engines_file"] = sensitivity_engines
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
