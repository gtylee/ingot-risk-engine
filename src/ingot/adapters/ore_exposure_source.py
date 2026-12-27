"""Resolve immutable raw source identities shared by Exposure market adapters."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.reports.ore_request import OreReportRequest, OreReportRequestError


class ExposureSourceError(ValueError):
    """The raw Exposure source cannot be represented by its typed contract."""


@dataclass(frozen=True, slots=True)
class ExposureSimulationSource:
    """Source recipe and explicit model-scope blockers from one simulation XML."""

    path: Path
    source_sha256: str
    factor_order: tuple[str, ...]
    unsupported_factor_families: tuple[str, ...]
    active_calibrations: tuple[str, ...]
    unresolved_correlations: tuple[str, ...]
    curve_tenors: tuple[str, ...]
    curve_interpolation: str
    curve_extrapolation: str
    fx_volatility_decay: str | None

    def __post_init__(self) -> None:
        if (len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)
                or not self.factor_order or len(self.factor_order) != len(set(self.factor_order))
                or not self.curve_tenors or len(self.curve_tenors) != len(set(self.curve_tenors))
                or not self.curve_interpolation or not self.curve_extrapolation):
            raise ValueError("Exposure simulation source identity is incomplete")
        for name in ("factor_order", "unsupported_factor_families", "active_calibrations",
                     "unresolved_correlations", "curve_tenors"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @property
    def path_model_blockers(self) -> tuple[str, ...]:
        blockers = [f"unsupported factors: {', '.join(self.unsupported_factor_families)}"] \
            if self.unsupported_factor_families else []
        if self.active_calibrations:
            blockers.append(f"active calibration: {', '.join(self.active_calibrations)}")
        if self.unresolved_correlations:
            blockers.append(f"unresolved correlations: {', '.join(self.unresolved_correlations)}")
        return tuple(blockers)

    def require_supported_rates_fx_path_model(self) -> None:
        if self.path_model_blockers:
            raise ExposureSourceError(
                "Exposure path model is outside the supported rates/FX scope: "
                + "; ".join(self.path_model_blockers))

    def assert_unchanged(self) -> None:
        try:
            current = sha256(self.path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureSourceError("selected Exposure simulation source is unavailable") from exc
        if current != self.source_sha256:
            raise ExposureSourceError("selected Exposure simulation source changed after resolution")


def _parameter(parent: ET.Element, name: str, *, default: str | None = None) -> str:
    found = parent.findall(f"./Parameter[@name='{name}']")
    if not found and default is not None:
        return default
    if len(found) != 1 or not (found[0].text or "").strip():
        raise ExposureSourceError(f"ORE Setup {name} is missing or ambiguous")
    return (found[0].text or "").strip()


def _configured_file(input_dir: Path, value: str, label: str) -> Path:
    candidate = Path(value)
    result = candidate if candidate.is_absolute() else input_dir / candidate
    if result.is_symlink() or not result.is_file():
        raise ExposureSourceError(f"ORE Exposure {label} is missing or not a regular file")
    return result.resolve()


def resolve_common_source_files(
    entrypoint: Path, run_root: ET.Element,
) -> tuple[date, Path, Mapping[str, Path]]:
    """Resolve the raw source files shared by ordinary pricing and Exposure."""
    setup = run_root.find("./Setup")
    if setup is None:
        raise ExposureSourceError("ORE Setup is required")
    try:
        asof = date.fromisoformat(_parameter(setup, "asofDate"))
    except ValueError as exc:
        raise ExposureSourceError("ORE asofDate must be an ISO calendar date") from exc
    input_value = _parameter(setup, "inputPath", default="Input")
    case_root = entrypoint.parent.parent if entrypoint.parent.name == "Input" else entrypoint.parent
    configured_input = Path(input_value)
    input_dir = (configured_input if configured_input.is_absolute()
                 else case_root / configured_input).resolve()
    names = (
        "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
        "portfolioFile", "fixingDataFile", "pricingEnginesFile",
    )
    paths = {name: _configured_file(input_dir, _parameter(setup, name), name)
             for name in names}
    calendar_adjustment = _parameter(setup, "calendarAdjustment", default="")
    if calendar_adjustment:
        paths["calendarAdjustment"] = _configured_file(
            input_dir, calendar_adjustment, "calendarAdjustment")
    return asof, input_dir, MappingProxyType(paths)


def resolve_currency_configuration_path(entrypoint: Path, run_root: ET.Element) -> Path | None:
    """Resolve the optional external currency registry file without mutating it."""
    setup = run_root.find("./Setup")
    if setup is None:
        raise ExposureSourceError("ORE Setup is required")
    value = _parameter(setup, "currencyConfiguration", default="")
    if not value:
        return None
    input_value = _parameter(setup, "inputPath", default="Input")
    case_root = entrypoint.parent.parent if entrypoint.parent.name == "Input" else entrypoint.parent
    configured_input = Path(input_value)
    input_dir = (configured_input if configured_input.is_absolute()
                 else case_root / configured_input).resolve()
    return _configured_file(input_dir, value, "currencyConfiguration")


def resolve_exposure_source_files(
    entrypoint: Path, run_root: ET.Element, report_request: OreReportRequest,
    *, saved_cube_consumer: bool = False,
) -> tuple[date, Mapping[str, Path], ExposureSimulationSource]:
    """Resolve source files from one previously selected analytic contract."""
    if not isinstance(report_request, OreReportRequest):
        raise TypeError("resolved ORE analytics are required for Exposure source selection")
    setup = run_root.find("./Setup")
    if setup is None:
        raise ExposureSourceError("ORE Setup is required")
    asof, input_dir, common_paths = resolve_common_source_files(entrypoint, run_root)
    paths = dict(common_paths)
    analytic = report_request.by_name.get("simulation")
    if analytic is None:
        raise ExposureSourceError("exactly one active simulation analytic is required")
    try:
        is_active = analytic.active
    except OreReportRequestError as exc:
        raise ExposureSourceError("simulation analytic must have one valid active flag") from exc
    if saved_cube_consumer:
        if is_active or set(report_request.active_by_name) != {"xva"}:
            raise ExposureSourceError("saved-cube XVA requires inactive simulation and only active XVA")
    elif not is_active:
        raise ExposureSourceError("exactly one active simulation analytic is required")
    # Native uses the Setup pricing engine if no simulation override is
    # specified. The current market/conditional adapters share that engine
    # contract; a distinct override must never be silently ignored.
    simulation_engines = analytic.parameter("pricingEnginesFile")
    if simulation_engines:
        selected_engines = _configured_file(
            input_dir, simulation_engines, "simulation pricingEnginesFile")
        if selected_engines != paths["pricingEnginesFile"]:
            raise ExposureSourceError(
                "distinct simulation pricingEnginesFile is unsupported by the shared pricing/valuation source contract")
    simulation_value = analytic.parameter("simulationConfigFile")
    if not simulation_value:
        raise ExposureSourceError("active simulation analytic needs one simulationConfigFile")
    simulation_file = _configured_file(input_dir, simulation_value, "simulationConfigFile")
    if not simulation_file.is_relative_to(input_dir):
        raise ExposureSourceError("simulationConfigFile resolves outside the ORE input directory")
    paths["simulationFile"] = simulation_file
    sensitivity_request = report_request.active_by_name.get("xvaSensitivity")
    if sensitivity_request is not None:
        for parameter, key in (
            ("marketConfigFile", "xvaSensitivityMarketConfigFile"),
            ("sensitivityConfigFile", "xvaSensitivityConfigFile"),
        ):
            value = sensitivity_request.parameter(parameter)
            if not value:
                raise ExposureSourceError(f"active xvaSensitivity requires {parameter}")
            selected = _configured_file(input_dir, value, f"xvaSensitivity {parameter}")
            if not selected.is_relative_to(input_dir):
                raise ExposureSourceError(f"xvaSensitivity {parameter} resolves outside the input directory")
            paths[key] = selected
    simulation = inspect_exposure_simulation_source(simulation_file)
    return asof, MappingProxyType(paths), simulation


def _active(value: str | None, label: str) -> bool:
    normalized = (value or "").strip().casefold()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0"}:
        return False
    raise ExposureSourceError(f"unknown ORE calibration flag for {label}: {value!r}")


def _active_calibrations(root: ET.Element) -> tuple[str, ...]:
    model = root.find("./CrossAssetModel")
    if model is None:
        raise ExposureSourceError("Simulation/CrossAssetModel is required")
    groups = (
        ("InterestRateModels", "IR", "ccy"),
        ("ForeignExchangeModels", "FX", "foreignCcy"),
        ("EquityModels", "EQ", "name"),
        ("InflationIndexModels", "INF", "name"),
        ("CreditModels", "CR", "name"),
        ("CommodityModels", "COM", "name"),
    )
    result = []
    for section, factor_type, identity_attribute in groups:
        group = model.find(f"./{section}")
        if group is None:
            continue
        for component in group:
            identity = (component.get(identity_attribute) or "default").strip()
            for branch in component:
                for flag in branch.findall(".//Calibrate"):
                    label = f"{factor_type}:{identity}/{component.tag}/{branch.tag}"
                    if _active(flag.text, label):
                        result.append(label)
    return tuple(dict.fromkeys(result))


def classify_unsupported_factor_families(simulation_xml: bytes) -> tuple[str, ...]:
    root = ET.fromstring(simulation_xml)
    model = root.find("./CrossAssetModel")
    if model is None:
        raise ExposureSourceError("Simulation/CrossAssetModel is required")
    supported = {
        "DomesticCcy", "Currencies", "BootstrapTolerance", "Measure",
        "InterestRateModels", "ForeignExchangeModels", "InstantaneousCorrelations",
        "Equities", "InflationIndices", "CreditNames", "Commodities",
        "EquityModels", "InflationIndexModels", "CreditModels", "CommodityModels", "CreditStates",
    }
    result = [f"CrossAssetModel:{child.tag}" for child in model if child.tag not in supported]
    declarations = (
        ("Equities", "EQ"), ("InflationIndices", "INF"),
        ("CreditNames", "CR"), ("Commodities", "COM"),
    )
    for section, factor_type in declarations:
        node = model.find(f"./{section}")
        if node is not None:
            names = tuple(dict.fromkeys(
                (child.text or "").strip() for child in node.iter() if child is not node
                and (child.text or "").strip()))
            if names:
                result.append(f"{factor_type}:{','.join(names)}")
    for section, factor_type in (
        ("EquityModels", "EQ"), ("InflationIndexModels", "INF"),
        ("CreditModels", "CR"), ("CommodityModels", "COM"), ("CreditStates", "CR"),
    ):
        node = model.find(f"./{section}")
        if node is not None and len(node):
            result.append(f"{factor_type}:{section}")
    for section, factor_type, expected_tag in (
        ("InterestRateModels", "IR", "LGM"),
        ("ForeignExchangeModels", "FX", "CrossCcyLGM"),
    ):
        node = model.find(f"./{section}")
        if node is not None:
            result.extend(f"{factor_type}:{child.tag}" for child in node if child.tag != expected_tag)
    return tuple(dict.fromkeys(result))


def _rates_fx_factor_order(root: ET.Element) -> tuple[tuple[str, ...], tuple[str, ...]]:
    model = root.find("./CrossAssetModel")
    if model is None:
        raise ExposureSourceError("Simulation/CrossAssetModel is required")
    domestic = (model.findtext("./DomesticCcy") or "").strip().upper()
    currencies = tuple((node.text or "").strip().upper()
                       for node in model.findall("./Currencies/Currency"))
    if (len(domestic) != 3 or not currencies or len(currencies) != len(set(currencies))
            or domestic not in currencies or any(len(currency) != 3 for currency in currencies)):
        raise ExposureSourceError("CrossAssetModel currency order is missing, repeated or invalid")
    market = root.find("./Market")
    if market is None:
        raise ExposureSourceError("Simulation/Market is required")
    base = (market.findtext("./BaseCurrency") or "").strip().upper()
    market_currency_groups = market.findall("./Currencies")
    market_currencies = tuple((node.text or "").strip().upper()
                              for node in market.findall("./Currencies/Currency"))
    if (base != domestic or len(market_currency_groups) != 1
            or market_currencies != currencies):
        raise ExposureSourceError(
            "Simulation/Market base currency and order must match CrossAssetModel")
    ir_models = model.find("./InterestRateModels")
    ir_sequence = [(node.get("ccy") or "default").strip().upper()
                   for node in (() if ir_models is None else ir_models) if node.tag == "LGM"]
    if len(ir_sequence) != len(set(ir_sequence)):
        raise ExposureSourceError("CrossAssetModel repeats an LGM currency identity")
    ir_ids = set(ir_sequence)
    if not ir_ids or ("DEFAULT" not in ir_ids and any(currency not in ir_ids for currency in currencies)):
        raise ExposureSourceError("CrossAssetModel lacks an LGM model for every ordered currency")
    fx_models = model.find("./ForeignExchangeModels")
    fx_sequence = [(node.get("foreignCcy") or "default").strip().upper()
                   for node in (() if fx_models is None else fx_models)
                   if node.tag == "CrossCcyLGM"]
    if len(fx_sequence) != len(set(fx_sequence)):
        raise ExposureSourceError("CrossAssetModel repeats a CrossCcyLGM currency identity")
    fx_ids = set(fx_sequence)
    foreign = tuple(currency for currency in currencies if currency != domestic)
    if not fx_ids or ("DEFAULT" not in fx_ids and any(currency not in fx_ids for currency in foreign)):
        raise ExposureSourceError("CrossAssetModel lacks an FX model for every foreign currency")
    return (tuple(f"IR:{currency}" for currency in currencies),
            tuple(f"FX:{currency}{domestic}" for currency in foreign))


def require_static_simulation_volatility(
    market: ET.Element, family: str,
) -> ET.Element | None:
    """Resolve one volatility group, rejecting unsupported simulated surfaces.

    ORE ScenarioSimMarketParameters::fromXML sets both FX and optionlet
    volatility simulation to false before reading an optional Simulate child.
    A missing child (or absent family) therefore means deterministic rolling;
    true selects a different scenario market and cannot be silently treated
    as ConstantVariance source-volatility decay.
    """
    if market.tag != "Market" or family not in {"FxVolatilities", "CapFloorVolatilities"}:
        raise ExposureSourceError("an FX or cap/floor Simulation/Market volatility group is required")
    groups = market.findall(f"./{family}")
    if len(groups) > 1:
        raise ExposureSourceError(f"simulation XML has multiple {family} groups")
    if not groups:
        return None
    group = groups[0]
    flags = group.findall("./Simulate")
    if len(flags) > 1 or (flags and len(flags[0])):
        raise ExposureSourceError(f"simulation {family}/Simulate is ambiguous or malformed")
    if flags:
        value = (flags[0].text or "").strip()
        # Spellings from OREData's parseBool, not arbitrary truthiness.
        if value in {"Y", "YES", "TRUE", "True", "true", "1"}:
            raise ExposureSourceError(
                f"simulation {family}/Simulate=true is unsupported: "
                "stochastic volatility surfaces are not implemented")
        if value not in {"N", "NO", "FALSE", "False", "false", "0"}:
            raise ExposureSourceError(f"invalid simulation {family}/Simulate flag: {value!r}")
    return group


def inspect_exposure_simulation_source(path: Path) -> ExposureSimulationSource:
    try:
        raw = path.read_bytes()
        root = ET.fromstring(raw)
    except (OSError, ET.ParseError) as exc:
        raise ExposureSourceError("selected Exposure simulation XML is missing or invalid") from exc
    if root.tag != "Simulation":
        raise ExposureSourceError("selected simulation configuration must use a Simulation root")
    order = _rates_fx_factor_order(root)
    configuration = root.findall("./Market/YieldCurves/Configuration")
    if len(configuration) != 1:
        raise ExposureSourceError("simulation XML requires one selected YieldCurves configuration")
    tenors = tuple(item.strip() for item in
                   (configuration[0].findtext("Tenors") or "").split(",") if item.strip())
    interpolation = (configuration[0].findtext("Interpolation") or "").strip()
    extrapolation = (configuration[0].findtext("Extrapolation") or "").strip()
    if not tenors or len(tenors) != len(set(tenors)) or not interpolation or not extrapolation:
        raise ExposureSourceError("simulation YieldCurves recipe is incomplete or ambiguous")
    market = root.find("./Market")
    assert market is not None  # _rates_fx_factor_order validated the market.
    fx_group = require_static_simulation_volatility(market, "FxVolatilities")
    require_static_simulation_volatility(market, "CapFloorVolatilities")
    fx_vol_decay = None
    if fx_group is not None:
        decay = fx_group.findall("./ReactionToTimeDecay")
        if len(decay) != 1 or not (decay[0].text or "").strip():
            raise ExposureSourceError("simulation FX volatility decay is missing or ambiguous")
        fx_vol_decay = (decay[0].text or "").strip()
    model = root.find("./CrossAssetModel")
    if model is None:
        raise ExposureSourceError("Simulation/CrossAssetModel is required")
    order_set = set(order[0] + order[1])
    unresolved = []
    for correlation in model.findall("./InstantaneousCorrelations/Correlation"):
        first, second = correlation.get("factor1", ""), correlation.get("factor2", "")
        for factor in (first, second):
            if factor not in order_set:
                unresolved.append(f"{factor or '<missing>'} in {first or '<missing>'}/{second or '<missing>'}")
    unsupported = classify_unsupported_factor_families(raw)
    if not unsupported and not unresolved:
        try:
            parsed = parse_ore_simulation_model(raw)
        except ValueError as exc:
            raise ExposureSourceError("supported rates/FX model input could not be resolved") from exc
        if parsed.cross_asset.factor_order != order[0] + order[1]:
            raise ExposureSourceError("source rates/FX factor order differs from the shared ORE model parser")
    return ExposureSimulationSource(
        path.resolve(), sha256(raw).hexdigest(), order[0] + order[1],
        unsupported, _active_calibrations(root), tuple(dict.fromkeys(unresolved)),
        tenors, interpolation, extrapolation,
        fx_vol_decay,
    )


__all__ = [
    "ExposureSimulationSource", "ExposureSourceError", "inspect_exposure_simulation_source",
    "resolve_exposure_source_files", "classify_unsupported_factor_families",
    "require_static_simulation_volatility",
]
