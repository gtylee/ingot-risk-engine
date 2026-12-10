"""Resolve ORE Exposure LGM inputs into source-bound model and path inputs.

Fixed factors use explicit source parameter values. Active factors require
calibrated overrides tied to the selected simulation source hash.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET
import QuantLib as ql

from ingot.adapters.model_inputs.cross_asset import (
    OreSimulationModelInput, parse_ore_simulation_model,
)
from ingot.adapters.ore_exposure_source import (
    ExposureSourceError, classify_unsupported_factor_families,
    require_static_simulation_volatility,
)
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions import CloseOutGrid, parse_period
from ingot.scenario_identity import canonical_day_counter
from ingot.ore_definitions._grid import (
    _calendar_name_from_ore_tokens, _day_counter, _resolve_grid,
)
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.sobol_bridge import SobolBridgeStream
from .ore_exposure_calendar import (
    parse_source_date, read_calendar_adjustments, resolve_process_calendar,
)
from .ore_exposure_model_config import (
    CalibrationInputDescriptor, fixed_fx_parameters, fixed_lgm_parameters,
    fx_calibration_descriptor, lgm_calibration_descriptor,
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
    closeout_grid: CloseOutGrid | None = None
    model_discount_role: str = "lgmcalibration"

    def __post_init__(self) -> None:
        if self.model_discount_role not in {"lgmcalibration", "simulation"}:
            raise ValueError("ORE model discount role must be lgmcalibration or simulation")
        if self.closeout_grid is not None:
            expected_dates = (self.asof, *tuple(
                day for day in self.closeout_grid.dates if day > self.asof))
            if self.grid.calendar_dates != expected_dates:
                raise ValueError("ORE closeout grid and generated scenario dates differ")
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


def load_ore_exposure_model(
    ore_xml: str | Path, *,
    calibrated_rate_params: Mapping[str, LGMParams] | None = None,
    calibrated_fx_factors: Mapping[str, FxLgmFactor] | None = None,
    calibration_source_sha256: Mapping[str, str] | None = None,
    rates_fx_marginal: bool = False,
) -> OreExposureModelSource:
    """Resolve ORE model inputs, optionally binding validated active calibrations."""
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
    simulation_market = ET.fromstring(raw_simulation).find("./Market")
    if simulation_market is None:
        raise UnsupportedInputError("Simulation/Market is required for curve and FX role resolution")
    try:
        require_static_simulation_volatility(simulation_market, "FxVolatilities")
        require_static_simulation_volatility(simulation_market, "CapFloorVolatilities")
    except ExposureSourceError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    unsupported = classify_unsupported_factor_families(raw_simulation)
    if unsupported and not rates_fx_marginal:
        raise UnsupportedInputError(
            "ORE cross-asset input declares unsupported factor families: " + ", ".join(unsupported))
    marginal = resolve_rates_fx_marginal(raw_simulation) if rates_fx_marginal else None
    parsed = marginal.model if marginal is not None else parse_ore_simulation_model(raw_simulation)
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
    rate_overrides = dict(calibrated_rate_params or {})
    fx_overrides = dict(calibrated_fx_factors or {})
    active_hashes = dict(calibration_source_sha256 or {})
    if rate_overrides or fx_overrides:
        if (not active_hashes or len(active_hashes) != len(calibration_source_sha256 or {})
                or active_hashes.get("simulationFile") != model_digest
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for value in active_hashes.values())):
            raise UnsupportedInputError(
                "calibrated model overrides require source hashes for the selected simulation file")
    rate_params = []
    calibration_inputs = []
    active_rates = set()
    for config in cross.rate_models:
        descriptor = lgm_calibration_descriptor(config)
        if descriptor.active:
            active_rates.add(config.currency)
            params = rate_overrides.get(config.currency)
            if not isinstance(params, LGMParams):
                raise UnsupportedInputError(
                    f"{config.currency} requests active LGM calibration; its selected calibrated fit is required")
            if (params.model_reference_date != asof or params.model_day_counter is None
                    or not params.provenance.strip()):
                raise UnsupportedInputError(
                    f"calibrated ORE rate factor {config.currency} lacks source clock identity")
        else:
            if config.currency in rate_overrides:
                raise UnsupportedInputError(
                    f"calibrated rate override was supplied for inactive factor {config.currency}")
            params, descriptor = fixed_lgm_parameters(config, asof, process.day_counter, model_digest)
        rate_params.append((config.currency, params))
        calibration_inputs.append(descriptor)
    fx_factors = []
    active_fx = set()
    for config in cross.fx_models:
        descriptor = fx_calibration_descriptor(config)
        factor_key = f"FX:{config.foreign_currency}{config.domestic_currency}"
        if descriptor.active:
            active_fx.add(factor_key)
            factor = fx_overrides.get(factor_key)
            if not isinstance(factor, FxLgmFactor) or factor.pair != (
                f"{config.foreign_currency}{config.domestic_currency}"):
                raise UnsupportedInputError(
                    f"{factor_key} requests active FX calibration; its selected calibrated fit is required")
        else:
            if factor_key in fx_overrides:
                raise UnsupportedInputError(
                    f"calibrated FX override was supplied for inactive factor {factor_key}")
            factor, descriptor = fixed_fx_parameters(config, model_digest)
        fx_factors.append(factor)
        calibration_inputs.append(descriptor)
    if set(rate_overrides) != active_rates or set(fx_overrides) != active_fx:
        raise UnsupportedInputError(
            "calibrated model overrides must cover exactly the active source factors")

    adjustments, raw_adjustments = read_calendar_adjustments(calendar_path, process.calendar)
    calendar_name = _calendar_name_from_ore_tokens(process.calendar)
    if calendar_name is None:
        raise UnsupportedInputError("ORE process calendar tokens have no supported calendar mapping")
    calendar = resolve_process_calendar(process.calendar, asof, process.grid_input, adjustments)
    process = replace(process, resolved_calendar_name=calendar_name)
    cross = replace(cross, process=process)
    parsed = replace(parsed, cross_asset=cross, process=process)
    simulation_root = ET.fromstring(raw_simulation)
    parameter_node = simulation_root.find("./Parameters")
    if parameter_node is None:
        raise UnsupportedInputError("selected ORE simulation source has no Parameters")
    closeout_text = (parameter_node.findtext("./CloseOutLag") or "").strip()
    closeout_lag = parse_period(closeout_text, allow_zero=True) if closeout_text else None
    mpor_mode = (parameter_node.findtext("./MporMode") or "ActualDate").strip()
    if mpor_mode not in {"ActualDate", "StickyDate"}:
        raise UnsupportedInputError("selected ORE simulation source has an unknown MporMode")
    resolved_grid = _resolve_grid(process.grid_input, asof,
        process.resolved_calendar_name or ",".join(process.calendar),
        _day_counter(process.day_counter), closeout_lag,
        mpor_mode, calendar=calendar)
    if canonical_day_counter(resolved_grid.day_counter_name) != canonical_day_counter(process.day_counter):
        raise UnsupportedInputError("resolved ORE model clock differs from the source process clock")
    closeout_grid = resolved_grid.close_out_grid
    if closeout_grid is None:
        grid_dates, grid_times = resolved_grid.dates, resolved_grid.model_times
    else:
        grid_dates = (asof, *tuple(day for day in closeout_grid.dates if day > asof))
        reference = ql.Date(asof.day, asof.month, asof.year)
        day_counter = _day_counter(process.day_counter)
        grid_times = tuple(float(day_counter.yearFraction(
            reference, ql.Date(day.day, day.month, day.year))) for day in grid_dates)
    grid = SimulationGrid(grid_dates, grid_times, process.day_counter)
    stream = SobolBridgeStream(process.seed, grid.model_times, cross.factor_order,
        tuple(range(process.samples)), "domestic_cross_asset",
        full_factor_order=None if marginal is None else marginal.full_factor_order)
    hashes = [("ore_xml", sha256(raw_ore).hexdigest()),
              ("simulation_xml", model_digest),
              ("market_config_xml", sha256(market_path.read_bytes()).hexdigest())]
    if marginal is not None:
        hashes.append(("rates_fx_marginal_projection_xml", marginal.projected_xml_sha256))
    if raw_adjustments is not None:
        hashes.append(("calendar_adjustments_xml", sha256(raw_adjustments).hexdigest()))
    return OreExposureModelSource(
        entrypoint, asof, parsed, grid, stream, tuple(rate_params), tuple(fx_factors),
        tuple(calibration_inputs), roles, model_discounts, scenario_discounts,
        tuple(forwards), tuple(fx_bindings), tuple(hashes), adjustments, closeout_grid,
    )


__all__ = [
    "CalibrationInputDescriptor", "FxSpotBinding", "OreExposureModelSource",
    "load_ore_exposure_model",
]
