"""Resolve a bounded ORE Exposure LGM input into typed model and path inputs.

The adapter accepts fixed one-factor LGM rates and one-factor domestic FX
models. Calibration baskets are retained as inactive source descriptors;
active ORE calibration fails closed until quote construction is available.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.cross_asset import (
    OreSimulationModelInput, parse_ore_simulation_model,
)
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions._grid import _day_counter, _resolve_grid
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.sobol_bridge import SobolBridgeStream
from .ore_exposure_calendar import (
    parse_source_date, read_calendar_adjustments, resolve_process_calendar,
)
from .ore_exposure_model_config import (
    CalibrationInputDescriptor, fixed_fx_parameters, fixed_lgm_parameters,
)


@dataclass(frozen=True, slots=True)
class FxSpotBinding:
    model_pair: str
    source_pair: str
    source_reference: str
    invert_source_quote: bool


@dataclass(frozen=True, slots=True)
class OreExposureModelSource:
    """Source-bound model, market-role, calendar and Sobol identity."""

    ore_xml: Path
    asof: date
    model: OreSimulationModelInput
    grid: SimulationGrid
    stream: SobolBridgeStream
    rate_params: tuple[tuple[str, LGMParams], ...]
    fx_factors: tuple[FxLgmFactor, ...]
    calibration_inputs: tuple[CalibrationInputDescriptor, ...]
    market_roles: Mapping[str, ResolvedMarketRole]
    model_discount_references: tuple[tuple[str, str], ...]
    scenario_discount_references: tuple[tuple[str, str], ...]
    forward_references: tuple[tuple[str, str], ...]
    fx_spot_bindings: tuple[FxSpotBinding, ...]
    source_sha256: tuple[tuple[str, str], ...]
    calendar_adjustments: tuple[tuple[str, tuple[date, ...], tuple[date, ...]], ...]

    def __post_init__(self) -> None:
        if (self.asof != self.grid.calendar_dates[0]
                or self.stream.model_times != self.grid.model_times
                or self.stream.factor_order != self.model.cross_asset.factor_order
                or tuple(code for code, _ in self.rate_params) != self.model.cross_asset.currencies
                or tuple(f"FX:{factor.pair}" for factor in self.fx_factors)
                != self.model.cross_asset.factor_order[len(self.rate_params):]):
            raise ValueError("resolved Exposure model, grid and stream identities differ")
        hashes = tuple(self.source_sha256)
        if (not hashes or len({name for name, _ in hashes}) != len(hashes)
                or any(not name for name, _ in hashes)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for _, value in hashes)):
            raise ValueError("resolved Exposure source requires unique SHA-256 identities")
        object.__setattr__(self, "market_roles", MappingProxyType(dict(self.market_roles)))
        object.__setattr__(self, "source_sha256", hashes)


def _text(node: ET.Element, path: str, label: str, *, default: str | None = None) -> str:
    found = node.findall(path)
    if not found and default is not None:
        return default
    if len(found) != 1:
        raise UnsupportedInputError(f"ORE Exposure input requires exactly one {label}")
    value = (found[0].text or "").strip()
    if not value and default is None:
        raise UnsupportedInputError(f"ORE Exposure input requires nonempty {label}")
    return value


def _parameter(parent: ET.Element, name: str, *, default: str | None = None) -> str:
    return _text(parent, f"./Parameter[@name='{name}']", f"Setup/{name}", default=default)


def _configured_path(input_dir: Path, value: str) -> Path:
    path = Path(value)
    result = path if path.is_absolute() else input_dir / path
    if result.is_symlink() or not result.is_file():
        raise UnsupportedInputError(f"ORE Exposure source file is missing or not regular: {result}")
    return result.resolve()


def _active_simulation_file(root: ET.Element, input_dir: Path) -> Path:
    analytics = root.findall("./Analytics/Analytic[@type='simulation']")
    active = []
    for analytic in analytics:
        values = {}
        for node in analytic.findall("./Parameter"):
            name = (node.get("name") or "").strip()
            value = (node.text or "").strip()
            if not name or name in values:
                raise UnsupportedInputError("simulation analytic has empty or duplicate parameters")
            values[name] = value
        flag = values.get("active", "N").upper()
        if flag not in {"Y", "N"}:
            raise UnsupportedInputError("simulation analytic active flag must be Y or N")
        if flag == "Y":
            active.append(values)
    if len(active) != 1 or not active[0].get("simulationConfigFile"):
        raise UnsupportedInputError("exactly one active simulation analytic with simulationConfigFile is required")
    return _configured_path(input_dir, active[0]["simulationConfigFile"])


def _unsupported_factor_declarations(simulation_xml: bytes) -> tuple[str, ...]:
    root = ET.fromstring(simulation_xml)
    model = root.find("./CrossAssetModel")
    if model is None:
        raise UnsupportedInputError("Simulation/CrossAssetModel is required")
    supported = {
        "DomesticCcy", "Currencies", "BootstrapTolerance", "Measure",
        "InterestRateModels", "ForeignExchangeModels", "InstantaneousCorrelations",
    }
    unsupported: list[str] = []
    unsupported.extend(f"CrossAssetModel:{child.tag}" for child in model if child.tag not in supported)
    declarations = (
        ("Equities", "EQ"), ("InflationIndices", "INF"),
        ("CreditNames", "CR"), ("Commodities", "COM"),
    )
    for section, factor_type in declarations:
        node = model.find(f"./{section}")
        if node is not None:
            names = tuple((child.text or "").strip() for child in node if (child.text or "").strip())
            if names:
                unsupported.append(f"{factor_type}:{','.join(names)}")
    for section, factor_type in (
        ("EquityModels", "EQ"), ("InflationIndexModels", "INF"),
        ("CreditModels", "CR"), ("CommodityModels", "COM"),
        ("CreditStates", "CrState"),
    ):
        node = model.find(f"./{section}")
        if node is not None and len(node):
            unsupported.append(f"{factor_type}:{section}")
    ir = model.find("./InterestRateModels")
    if ir is not None and any(child.tag != "LGM" for child in ir):
        unsupported.extend(f"IR:{child.tag}" for child in ir if child.tag != "LGM")
    fx = model.find("./ForeignExchangeModels")
    if fx is not None and any(child.tag != "CrossCcyLGM" for child in fx):
        unsupported.extend(f"FX:{child.tag}" for child in fx if child.tag != "CrossCcyLGM")
    if unsupported:
        return tuple(dict.fromkeys(unsupported))
    return ()


def _yield_reference(value: str, label: str, currency: str | None = None) -> str:
    pieces = value.split("/") if isinstance(value, str) else ()
    if (len(pieces) != 3 or pieces[0] != "Yield" or not pieces[1]
            or not pieces[2] or any(piece != piece.strip() for piece in pieces)):
        raise UnsupportedInputError(f"{label} must resolve to Yield/CURRENCY/CurveId")
    result_currency = pieces[1].upper()
    if currency is not None and result_currency != currency.upper():
        raise UnsupportedInputError(f"{label} currency differs from selected source role")
    return value


def _resolve_refs(model, roles):
    currencies = model.cross_asset.currencies
    ir_role = roles.get("lgmcalibration")
    simulation_role = roles.get("simulation")
    if ir_role is None or simulation_role is None or roles.get("fxcalibration") is None:
        raise UnsupportedInputError("ORE must select lgmcalibration, fxcalibration and simulation markets")
    model_discounts = []
    scenario_discounts = []
    for currency in currencies:
        ir_ref = ir_role.objects["DiscountingCurves"].values.get(currency)
        sim_ref = simulation_role.objects["DiscountingCurves"].values.get(currency)
        if ir_ref is None or sim_ref is None:
            raise UnsupportedInputError(f"selected ORE roles lack discounting for {currency}")
        model_discounts.append((currency, _yield_reference(ir_ref, "LGM calibration discount", currency)))
        scenario_discounts.append((currency, _yield_reference(sim_ref, "simulation discount", currency)))

    # Index identities are declared by Simulation/Market/Indices. Their role
    # and full Yield reference are retained for downstream product lanes.
    return tuple(model_discounts), tuple(scenario_discounts)


def load_ore_exposure_model(ore_xml: str | Path) -> OreExposureModelSource:
    """Resolve the active ORE simulation input and its fixed LGM/FX parameters."""
    candidate = Path(ore_xml)
    if candidate.is_symlink() or not candidate.is_file():
        raise UnsupportedInputError("ORE Exposure entrypoint must be a regular file")
    entrypoint = candidate.resolve()
    raw_ore = entrypoint.read_bytes()
    root = ET.fromstring(raw_ore)
    if root.tag != "ORE":
        raise UnsupportedInputError("ORE Exposure entrypoint root must be ORE")
    setup = root.find("./Setup")
    if setup is None:
        raise UnsupportedInputError("ORE Exposure entrypoint requires Setup")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input" else entrypoint.parent
    input_value = _parameter(setup, "inputPath", default="Input")
    input_path = Path(input_value)
    input_dir = (input_path if input_path.is_absolute() else case_root / input_path).resolve()
    simulation_path = _active_simulation_file(root, input_dir)
    market_path = _configured_path(input_dir, _parameter(setup, "marketConfigFile"))
    calendar_value = _parameter(setup, "calendarAdjustment", default="")
    calendar_path = _configured_path(input_dir, calendar_value) if calendar_value else None
    asof = parse_source_date(_parameter(setup, "asofDate"), "asof")
    raw_simulation = simulation_path.read_bytes()
    unsupported = _unsupported_factor_declarations(raw_simulation)
    if unsupported:
        raise UnsupportedInputError(
            "ORE cross-asset input declares unsupported factor families: " + ", ".join(unsupported))
    parsed = parse_ore_simulation_model(raw_simulation)
    cross = parsed.cross_asset
    if cross.measure != "LGM" or cross.discretization != "Exact" or parsed.process.scenario != "Simple":
        raise UnsupportedInputError("Exposure model adapter supports Exact Simple LGM scenarios")
    process = parsed.process
    if (process.sequence.casefold() != "sobolbrownianbridge"
            or process.ordering.casefold() != "steps"
            or process.direction_integers.casefold() != "joekuod7"):
        raise UnsupportedInputError("Exposure path generation supports SobolBrownianBridge Steps JoeKuoD7")
    if process.samples > 2**32 - 1:
        raise UnsupportedInputError("ORE Sobol sample count exceeds the supported stream range")
    simulation_market = ET.fromstring(raw_simulation).find("./Market")
    if simulation_market is None:
        raise UnsupportedInputError("Simulation/Market is required for curve and FX role resolution")
    base_currency = _text(simulation_market, "./BaseCurrency", "Simulation/Market/BaseCurrency").upper()
    market_currencies = tuple((item.text or "").strip().upper()
                              for item in simulation_market.findall("./Currencies/Currency"))
    if base_currency != cross.domestic_currency or market_currencies != cross.currencies:
        raise UnsupportedInputError("Simulation/Market currency order differs from CrossAssetModel")
    index_names = tuple((item.text or "").strip()
                        for item in simulation_market.findall("./Indices/Index"))
    if any(not item for item in index_names) or len(index_names) != len(set(index_names)):
        raise UnsupportedInputError("Simulation/Market indices must be nonempty and unique")
    roles = resolve_market_roles(root, market_path)
    model_discounts, scenario_discounts = _resolve_refs(parsed, roles)
    scenario_role = roles["simulation"]
    forwards = []
    for name in index_names:
        currency = name.split("-", 1)[0].upper()
        if len(currency) != 3 or currency not in cross.currencies:
            raise UnsupportedInputError(f"simulation index {name!r} has no declared model currency")
        reference = scenario_role.objects["IndexForwardingCurves"].values.get(name)
        if reference is None:
            raise UnsupportedInputError(f"simulation market role lacks forwarding curve for {name}")
        forwards.append((name, _yield_reference(reference, "simulation forwarding", currency)))
    fx_bindings = []
    for factor in cross.fx_models:
        model_pair = f"{factor.foreign_currency}{factor.domestic_currency}"
        source_pair = model_pair
        reference = scenario_role.objects["FxSpots"].values.get(source_pair)
        invert = False
        if reference is None:
            source_pair = f"{factor.domestic_currency}{factor.foreign_currency}"
            reference = scenario_role.objects["FxSpots"].values.get(source_pair)
            invert = True
        expected_reference = (f"FX/{source_pair[:3]}/{source_pair[3:]}"
                              if len(source_pair) == 6 else "")
        if reference != expected_reference:
            raise UnsupportedInputError(f"simulation market role lacks correctly oriented FX spot for {model_pair}")
        fx_bindings.append(FxSpotBinding(model_pair, source_pair, reference, invert))

    model_digest = sha256(raw_simulation).hexdigest()
    rate_params = []
    calibration_inputs = []
    for config in cross.rate_models:
        params, descriptor = fixed_lgm_parameters(config, asof, process.day_counter, model_digest)
        rate_params.append((config.currency, params))
        calibration_inputs.append(descriptor)
    fx_factors = []
    for config in cross.fx_models:
        factor, descriptor = fixed_fx_parameters(config, model_digest)
        fx_factors.append(factor)
        calibration_inputs.append(descriptor)

    adjustments, raw_adjustments = read_calendar_adjustments(calendar_path, process.calendar)
    calendar_alias = {"EUR": "TARGET", "USD": "US", "GBP": "UK", "CHF": "Switzerland"}
    calendar_names = tuple(calendar_alias.get(code.upper(), code) for code in process.calendar)
    calendar = resolve_process_calendar(process.calendar, asof, process.grid_input, adjustments)
    process = replace(process, resolved_calendar_name=",".join(calendar_names))
    cross = replace(cross, process=process)
    parsed = replace(parsed, cross_asset=cross, process=process)
    resolved_grid = _resolve_grid(process.grid_input, asof,
        process.resolved_calendar_name or ",".join(process.calendar),
        _day_counter(process.day_counter), None, "ActualDate", calendar=calendar)
    if resolved_grid.day_counter_name != process.day_counter:
        raise UnsupportedInputError("resolved ORE model clock differs from the source process clock")
    grid = SimulationGrid(resolved_grid.dates, resolved_grid.model_times, process.day_counter)
    stream = SobolBridgeStream(process.seed, grid.model_times, cross.factor_order,
        tuple(range(process.samples)), "domestic_cross_asset")
    hashes = [("ore_xml", sha256(raw_ore).hexdigest()),
              ("simulation_xml", model_digest),
              ("market_config_xml", sha256(market_path.read_bytes()).hexdigest())]
    if raw_adjustments is not None:
        hashes.append(("calendar_adjustments_xml", sha256(raw_adjustments).hexdigest()))
    return OreExposureModelSource(
        entrypoint, asof, parsed, grid, stream, tuple(rate_params), tuple(fx_factors),
        tuple(calibration_inputs), roles, model_discounts, scenario_discounts,
        tuple(forwards), tuple(fx_bindings), tuple(hashes), adjustments,
    )


__all__ = [
    "CalibrationInputDescriptor", "FxSpotBinding", "OreExposureModelSource",
    "load_ore_exposure_model",
]
