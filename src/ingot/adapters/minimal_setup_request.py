"""Resolve the bounded MinimalSetup request from ORE's active XML contract.

This adapter uses file digests for provenance elsewhere; dispatch is based on
the active analytics, referenced files, selectors, and engine configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.minimal_setup_netting import (
    UnsupportedNettingRequest, validate_supported_inactive_csa,
)
from ingot.adapters.minimal_setup_profile import MINIMAL_SETUP_MARKET_ROLES
from ingot.adapters.ore_market_selection import resolve_market_roles


_SETUP_FILES = {
    "curveconfig.xml": "curveConfigFile",
    "conventions.xml": "conventionsFile",
    "todaysmarket.xml": "marketConfigFile",
    "market_20160205_flat.txt": "marketDataFile",
    "fixings_20160205.txt": "fixingDataFile",
    "portfolio_swap.xml": "portfolioFile",
    "pricingengine.xml": "pricingEnginesFile",
}
_DETERMINISTIC = ("npv", "cashflow", "curves")


class UnsupportedMinimalSetupRequest(ValueError):
    """The request is valid ORE XML but outside this bounded implementation."""


def _parameters(root: ET.Element, path: str, label: str) -> dict[str, str]:
    nodes = root.findall(path)
    values: dict[str, str] = {}
    for node in nodes:
        name = (node.get("name") or "").strip()
        if (not name or name in values or list(node)
                or node.attrib != {"name": name}):
            raise UnsupportedMinimalSetupRequest(
                f"{label} contains an empty, duplicate, or nested Parameter")
        values[name] = (node.text or "").strip()
    return values


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedMinimalSetupRequest(f"{label} must resolve to a regular file")
    return path.resolve(strict=True)


def _referenced_file(root: Path, value: str, label: str) -> Path:
    if not value:
        raise UnsupportedMinimalSetupRequest(f"{label} is required")
    ref = Path(value)
    if ref.is_absolute():
        path = ref
    else:
        path = root / ref
    return _regular(path, label)


def _engine_contract(path: Path, label: str) -> str:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise UnsupportedMinimalSetupRequest(f"{label} is not readable PricingEngines XML") from exc
    if root.tag != "PricingEngines":
        raise UnsupportedMinimalSetupRequest(f"{label} must have PricingEngines root")
    swaps = root.findall("./Product[@type='Swap']")
    if len(swaps) != 1:
        raise UnsupportedMinimalSetupRequest(f"{label} must select one Swap engine")
    product = swaps[0]
    values = {}
    for child in product:
        if child.tag not in {"Model", "ModelParameters", "Engine", "EngineParameters"}:
            raise UnsupportedMinimalSetupRequest(f"unsupported Swap engine field in {label}")
        if child.tag in values:
            raise UnsupportedMinimalSetupRequest(f"duplicate Swap engine field in {label}")
        values[child.tag] = (child.text or "").strip()
        if list(child):
            raise UnsupportedMinimalSetupRequest(f"nested Swap engine fields are unsupported in {label}")
    if (values != {"Model": "DiscountedCashflows", "ModelParameters": "",
                   "Engine": "DiscountingSwapEngine", "EngineParameters": ""}):
        raise UnsupportedMinimalSetupRequest(
            f"unsupported Swap pricing engine in {label}; requires DiscountingSwapEngine")
    return sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class MinimalSetupRequest:
    ore_file: Path
    input_root: Path
    output_root: Path
    setup: Mapping[str, str]
    analytics: Mapping[str, Mapping[str, str]]
    files: Mapping[str, Path]
    selected_markets: Mapping[str, str]
    resolved_market_signature: tuple[tuple[str, tuple[tuple[str, tuple[tuple[str, str], ...]], ...]], ...]
    source_sha256: Mapping[str, str]
    simulation_active: bool
    xva_active: bool
    simulation_samples: int | None
    simulation_seed: int | None
    simulation_engine_sha256: str | None
    output_todays_market_calibration: bool

    @property
    def requested_analytics(self) -> tuple[str, ...]:
        return tuple(self.analytics)


def resolve_minimal_setup_request(
    ore_xml: Path, *, working_directory: Path | None = None,
) -> MinimalSetupRequest:
    """Parse and validate the supported active MinimalSetup request profile."""
    ore = _regular(Path(ore_xml), "ORE entrypoint")
    base = Path.cwd() if working_directory is None else Path(working_directory)
    try:
        root = ET.parse(ore).getroot()
    except (ET.ParseError, OSError) as exc:
        raise UnsupportedMinimalSetupRequest("ORE entrypoint is not readable XML") from exc
    if root.tag != "ORE" or len(root.findall("./Setup")) != 1:
        raise UnsupportedMinimalSetupRequest("one ORE root and Setup block are required")
    setup = _parameters(root, "./Setup/Parameter", "Setup")
    allowed_setup = {
        "asofDate", "inputPath", "outputPath", "logFile", "logMask",
        *_SETUP_FILES.values(), "implyTodaysFixings", "observationModel",
    }
    if set(setup) - allowed_setup:
        raise UnsupportedMinimalSetupRequest(
            f"unsupported MinimalSetup Setup parameters: {sorted(set(setup)-allowed_setup)}")
    for key, expected in (("asofDate", "2016-02-05"),
                          ("implyTodaysFixings", "Y"),
                          ("observationModel", "Disable")):
        if setup.get(key) != expected:
            raise UnsupportedMinimalSetupRequest(f"MinimalSetup Setup {key} must be {expected}")
    analytics_options = _parameters(root, "./Analytics/Parameter", "Analytics")
    if analytics_options:
        raise UnsupportedMinimalSetupRequest(
            f"unsupported top-level Analytics parameters: {sorted(analytics_options)}")
    input_value = setup.get("inputPath", "")
    if not input_value:
        raise UnsupportedMinimalSetupRequest("Setup inputPath is required")
    input_path = Path(input_value)
    input_candidate = input_path if input_path.is_absolute() else base / input_path
    if input_candidate.is_symlink():
        raise UnsupportedMinimalSetupRequest("Setup inputPath must not be a symlink")
    input_root = input_candidate.resolve()
    if not input_root.is_dir():
        raise UnsupportedMinimalSetupRequest("Setup inputPath must resolve to a regular directory")
    output_value = setup.get("outputPath", "")
    if not output_value:
        raise UnsupportedMinimalSetupRequest("Setup outputPath is required")
    output_path = Path(output_value)
    output_candidate = output_path if output_path.is_absolute() else base / output_path
    if output_candidate.is_symlink():
        raise UnsupportedMinimalSetupRequest("Setup outputPath must not be a symlink")
    output_root = output_candidate.resolve()
    if output_root == input_root or output_root.is_relative_to(input_root):
        raise UnsupportedMinimalSetupRequest("Setup outputPath must be separate from inputPath")

    analytics_nodes = root.findall("./Analytics/Analytic")
    active: dict[str, Mapping[str, str]] = {}
    all_analytic_parameters: dict[str, dict[str, str]] = {}
    seen: set[str] = set()
    for node in analytics_nodes:
        kind = (node.get("type") or "").strip()
        if not kind or kind in seen:
            raise UnsupportedMinimalSetupRequest("empty or duplicate Analytics type")
        seen.add(kind)
        params = _parameters(node, "./Parameter", f"Analytics/{kind}")
        all_analytic_parameters[kind] = params
        active_flag = params.get("active", "N").upper()
        if active_flag not in {"Y", "N"}:
            raise UnsupportedMinimalSetupRequest(f"Analytics/{kind} active must be Y or N")
        if active_flag == "Y":
            active[kind] = MappingProxyType(params)
    if any(kind not in {*_DETERMINISTIC, "simulation", "xva"} for kind in active):
        raise UnsupportedMinimalSetupRequest(
            f"unsupported active analytics: {sorted(set(active)-{*_DETERMINISTIC, 'simulation', 'xva'})}")
    if not set(_DETERMINISTIC).issubset(active):
        raise UnsupportedMinimalSetupRequest("npv, cashflow, and curves analytics must be active")
    calibration_flag = all_analytic_parameters["curves"].get(
        "outputTodaysMarketCalibration", "Y").strip().upper()
    if calibration_flag not in {"Y", "YES", "TRUE", "1", "N", "NO", "FALSE", "0"}:
        raise UnsupportedMinimalSetupRequest(
            "curves outputTodaysMarketCalibration must be a native ORE boolean")
    output_todays_market_calibration = calibration_flag in {"Y", "YES", "TRUE", "1"}
    simulation_active = "simulation" in active
    xva_active = "xva" in active
    if simulation_active != xva_active:
        raise UnsupportedMinimalSetupRequest(
            "simulation and xva must both be active, or both be disabled")

    files: dict[str, Path] = {}
    for canonical, parameter in _SETUP_FILES.items():
        files[canonical] = _referenced_file(
            input_root, setup.get(parameter, ""), f"Setup/{parameter}")
    if not simulation_active and output_todays_market_calibration:
        inactive_simulation = all_analytic_parameters.get("simulation", {})
        simulation_config = inactive_simulation.get("simulationConfigFile", "")
        if not simulation_config:
            raise UnsupportedMinimalSetupRequest(
                "market calibration requires the configured simulationConfigFile")
        files["simulation.xml"] = _referenced_file(
            input_root, simulation_config, "simulationConfigFile")
    for kind, params in (("npv", active["npv"]), ("cashflow", active["cashflow"]),
                         ("curves", active["curves"])):
        expected_keys = {"active", "outputFileName"}
        if kind == "npv":
            expected_keys.add("baseCurrency")
        if kind == "curves":
            expected_keys.update(("configuration", "grid"))
            if "outputTodaysMarketCalibration" in params:
                expected_keys.add("outputTodaysMarketCalibration")
        if set(params) != expected_keys:
            raise UnsupportedMinimalSetupRequest(f"unsupported {kind} analytic parameters")
        if kind == "npv" and params.get("baseCurrency") != "EUR":
            raise UnsupportedMinimalSetupRequest("MinimalSetup NPV baseCurrency must be EUR")
        if kind == "curves" and (params.get("configuration") != "default"
                                  or params.get("grid") != "240,1M"):
            raise UnsupportedMinimalSetupRequest("unsupported MinimalSetup curves request")
        output_name = params.get("outputFileName", "")
        if not output_name or Path(output_name).name != output_name:
            raise UnsupportedMinimalSetupRequest(f"{kind} outputFileName must be a plain filename")
    output_names=[active[kind]["outputFileName"] for kind in _DETERMINISTIC]

    selected_markets: dict[str, str] = {}
    for node in root.findall("./Markets/Parameter"):
        name = (node.get("name") or "").strip()
        value = (node.text or "").strip()
        if not name or not value or name in selected_markets:
            raise UnsupportedMinimalSetupRequest("invalid or duplicate Markets selector")
        selected_markets[name] = value
    if set(selected_markets) != set(MINIMAL_SETUP_MARKET_ROLES):
        raise UnsupportedMinimalSetupRequest("all four MinimalSetup market roles must be selected")
    try:
        roles = resolve_market_roles(root, files["todaysmarket.xml"])
    except Exception as exc:
        raise UnsupportedMinimalSetupRequest(f"cannot resolve selected ORE market roles: {exc}") from exc
    def role_signature(role):
        return tuple(sorted(
            (section, tuple(sorted(mapping.values.items())))
            for section, mapping in role.objects.items()))
    signature = tuple(sorted((name, role_signature(role)) for name, role in roles.items()))
    role_signatures = {role_signature(role) for role in roles.values()}
    if len(role_signatures) != 1:
        raise UnsupportedMinimalSetupRequest(
            "MinimalSetup model and pricing selectors must resolve to one equivalent market")
    for normalized_selector in ("libor", "default"):
        normalized_root = ET.fromstring(ET.tostring(root, encoding="utf-8"))
        for node in normalized_root.findall("./Markets/Parameter"):
            node.text = normalized_selector
        try:
            normalized_roles = resolve_market_roles(normalized_root, files["todaysmarket.xml"])
        except Exception as exc:
            raise UnsupportedMinimalSetupRequest(
                f"cannot resolve normalized {normalized_selector!r} market roles: {exc}") from exc
        normalized_signature = tuple(sorted(
            (name, role_signature(role)) for name, role in normalized_roles.items()))
        if normalized_signature != signature:
            raise UnsupportedMinimalSetupRequest(
                "selected market objects cannot be normalized to the supported libor/default views")

    simulation_samples = simulation_seed = None
    simulation_engine_sha = None
    if simulation_active:
        params = active["simulation"]
        if set(params) != {"active", "simulationConfigFile", "pricingEnginesFile",
                           "baseCurrency", "cubeFile", "aggregationScenarioDataFileName"}:
            raise UnsupportedMinimalSetupRequest("unsupported simulation analytic parameters")
        if params["baseCurrency"] != "EUR":
            raise UnsupportedMinimalSetupRequest("simulation baseCurrency must be EUR")
        files["simulation.xml"] = _referenced_file(
            input_root, params["simulationConfigFile"], "simulationConfigFile")
        files["simulation_pricingengine.xml"] = _referenced_file(
            input_root, params["pricingEnginesFile"], "simulation pricingEnginesFile")
        simulation_engine_sha = _engine_contract(
            files["simulation_pricingengine.xml"], "simulation pricingEnginesFile")
        sim_root = ET.parse(files["simulation.xml"]).getroot()
        simulation_samples = int((sim_root.findtext("./Parameters/Samples") or "").strip())
        simulation_seed = int((sim_root.findtext("./Parameters/Seed") or "").strip())
        if simulation_samples != 1000:
            raise UnsupportedMinimalSetupRequest(
                f"configured simulation Samples={simulation_samples}; only 1000 paths are supported")
        if (simulation_seed != 42
                or (sim_root.findtext("./Parameters/Grid") or "").strip() != "81,6M"
                or (sim_root.findtext("./Parameters/Calendar") or "").strip() != "EUR,GBP"
                or (sim_root.findtext("./Parameters/Sequence") or "").strip() != "SobolBrownianBridge"
                or (sim_root.findtext("./Parameters/Scenario") or "").strip() != "Simple"
                or (sim_root.findtext("./CrossAssetModel/DomesticCcy") or "").strip() != "EUR"):
            raise UnsupportedMinimalSetupRequest("unsupported MinimalSetup simulation model configuration")
        for name in ("cubeFile", "aggregationScenarioDataFileName"):
            value = params[name]
            if not value or Path(value).name != value:
                raise UnsupportedMinimalSetupRequest(f"simulation {name} must be a plain filename")

        xva = active["xva"]
        xva_fields = {
            "active", "csaFile", "cubeFile", "scenarioFile", "baseCurrency",
            "exposureProfiles", "exposureProfilesByTrade", "cva", "dva", "dvaName",
            "fva", "fvaBorrowingCurve", "fvaLendingCurve", "colva", "collateralFloor",
            "quantile", "calculationType", "allocationMethod", "marginalAllocationLimit",
            "exerciseNextBreak", "rawCubeOutputFile", "netCubeOutputFile",
        }
        if set(xva) != xva_fields or xva["baseCurrency"] != params["baseCurrency"]:
            raise UnsupportedMinimalSetupRequest("unsupported MinimalSetup xva parameters")
        if (xva["cubeFile"] != params["cubeFile"]
                or xva["scenarioFile"] != params["aggregationScenarioDataFileName"]
                or any(xva[key] != value for key, value in {
                    "exposureProfiles":"Y", "exposureProfilesByTrade":"Y", "cva":"Y",
                    "dva":"N", "dvaName":"BANK", "fva":"N",
                    "fvaBorrowingCurve":"BANK_EUR_BORROW", "fvaLendingCurve":"BANK_EUR_LEND",
                    "colva":"N", "collateralFloor":"N", "quantile":"0.95",
                    "calculationType":"Symmetric", "allocationMethod":"None",
                    "marginalAllocationLimit":"1.0", "exerciseNextBreak":"N",
                }.items())):
            raise UnsupportedMinimalSetupRequest("unsupported MinimalSetup XVA request")
        files["netting.xml"] = _referenced_file(input_root, xva["csaFile"], "xva csaFile")
        try:
            validate_supported_inactive_csa(files["netting.xml"])
        except UnsupportedNettingRequest as exc:
            raise UnsupportedMinimalSetupRequest(str(exc)) from exc
        for name in ("rawCubeOutputFile", "netCubeOutputFile"):
            if not xva[name] or Path(xva[name]).name != xva[name]:
                raise UnsupportedMinimalSetupRequest(f"xva {name} must be a plain filename")
        output_names.extend((params["cubeFile"],params["aggregationScenarioDataFileName"],
                             xva["rawCubeOutputFile"],xva["netCubeOutputFile"]))
    if len(output_names)!=len(set(output_names)):
        raise UnsupportedMinimalSetupRequest("active analytics output filenames must be unique")

    # The entrypoint engine is the engine used for ordinary trade NPV. The
    # simulation analytic can point at a separate engine configuration.
    _engine_contract(files["pricingengine.xml"], "Setup pricingEnginesFile")
    hashes = {name: sha256(path.read_bytes()).hexdigest()
              for name, path in files.items()}
    hashes["ore.xml"] = sha256(ore.read_bytes()).hexdigest()
    return MinimalSetupRequest(
        ore, input_root, output_root, MappingProxyType(setup),
        MappingProxyType(active), MappingProxyType(files),
        MappingProxyType(selected_markets), signature, MappingProxyType(hashes),
        simulation_active, xva_active, simulation_samples, simulation_seed,
        simulation_engine_sha, output_todays_market_calibration)


def resolve_minimal_setup_request_from_input_root(input_root: Path) -> MinimalSetupRequest:
    """Resolve an ORE request when the caller holds its resolved input folder."""
    source = Path(input_root)
    if source.is_symlink() or not source.is_dir():
        raise UnsupportedMinimalSetupRequest("MinimalSetup input root must be a regular directory")
    entrypoint = source / "ore.xml"
    try:
        root = ET.parse(entrypoint).getroot()
    except (ET.ParseError, OSError) as exc:
        raise UnsupportedMinimalSetupRequest("MinimalSetup ORE entrypoint is not readable") from exc
    input_value = root.findtext("./Setup/Parameter[@name='inputPath']")
    if input_value is None or not input_value.strip():
        raise UnsupportedMinimalSetupRequest("Setup inputPath is required")
    relative = Path(input_value.strip())
    if relative.is_absolute():
        working_directory = source
    else:
        working_directory = next((candidate for candidate in (source, *source.parents)
            if (candidate / relative).resolve() == source.resolve()), None)
        if working_directory is None:
            raise UnsupportedMinimalSetupRequest(
                "Setup inputPath does not resolve to the supplied source folder")
    return resolve_minimal_setup_request(
        entrypoint, working_directory=working_directory)


__all__ = ["MinimalSetupRequest", "UnsupportedMinimalSetupRequest",
           "resolve_minimal_setup_request", "resolve_minimal_setup_request_from_input_root"]
