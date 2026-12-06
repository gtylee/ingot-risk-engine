"""Fail-closed LGM settings adapter for the pinned MinimalSetup source."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from pathlib import Path

from ingot.adapters.model_inputs.cross_asset import (
    OreComponentConfiguration, OreSimulationModelInput,
    parse_ore_simulation_model,
)
from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.ore_definitions._grid import _day_counter, _resolve_grid
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.adapters.minimal_setup_request import MinimalSetupRequest


_MINIMAL_SETUP_CURRENCIES = ("EUR", "GBP")
_ALPHA_TIME_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0)
_INITIAL_ALPHA_VALUES = (0.01,) * 8


@dataclass(frozen=True, slots=True)
class MinimalSetupJointPathInput:
    model: OreSimulationModelInput
    grid: SimulationGrid
    stream: SobolBridgeStream

    @property
    def source_simulation_sha256(self) -> str:
        return self.model.source_sha256


def _require(config: OreComponentConfiguration, path: str, expected: str) -> None:
    actual = config.value(path, default="proRata" if path == "FloatSpreadMapping" else None)
    if actual != expected:
        raise ValueError(f"MinimalSetup LGM source requires {path}={expected}")


def _numbers(config: OreComponentConfiguration, path: str) -> tuple[float, ...]:
    raw = config.value(path)
    try:
        values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"MinimalSetup LGM source has invalid {path}") from exc
    if not values or not all(isfinite(value) for value in values):
        raise ValueError(f"MinimalSetup LGM source has invalid {path}")
    return values


def load_minimal_setup_simulation(
    source_input: str | Path | MinimalSetupRequest,
) -> OreSimulationModelInput:
    """Load and validate the supported two-currency MinimalSetup model input."""
    request = source_input if isinstance(source_input, MinimalSetupRequest) else None
    if request is not None:
        request.validate_source_files()
    path = (request.files["simulation.xml"] if request is not None
            else Path(source_input) / "simulation.xml")
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular MinimalSetup simulation.xml is required")
    parsed = parse_ore_simulation_model(path.read_bytes())
    model = parsed.cross_asset
    process = parsed.process
    if (model.domestic_currency != "EUR" or model.currencies != _MINIMAL_SETUP_CURRENCIES
            or model.factor_order != ("IR:EUR", "IR:GBP", "FX:GBPEUR")
            or model.measure != "LGM" or model.discretization != "Exact"
            or model.salvaging_algorithm != "None"
            or process.scenario != "Simple" or process.calendar != ("EUR", "GBP")
            or process.grid != "81,6M" or process.sequence != "SobolBrownianBridge"
            or process.seed != 42 or process.samples != 1000
            or process.discretization != "Exact" or process.ordering != "Steps"
            or process.direction_integers != "JoeKuoD7"
            or process.day_counter != "Actual/Actual (ISDA)"):
        raise ValueError("pinned MinimalSetup process/model configuration differs")
    process = replace(parsed.process, resolved_calendar_name="TARGET,UK")
    model = replace(parsed.cross_asset, process=process)
    return replace(parsed, cross_asset=model, process=process)


def resolve_minimal_setup_lgm_calibration(
                                          source_input: str | Path | MinimalSetupRequest, currency: str,
                                          model_day_counter: str) -> LgmCalibrationConfiguration:
    """Resolve the complete currency-specific or ORE-cloned default LGM data."""
    parsed = load_minimal_setup_simulation(source_input)
    code = currency.strip().upper()
    if code not in _MINIMAL_SETUP_CURRENCIES:
        raise ValueError("the pinned MinimalSetup model supports its declared EUR and GBP rates")
    config = next(item for item in parsed.cross_asset.rate_models if item.currency == code)
    expected = (
        ("CalibrationType", "Bootstrap"),
        ("Volatility/Calibrate", "Y"),
        ("Volatility/VolatilityType", "Hagan"),
        ("Volatility/ParamType", "Piecewise"),
        ("Reversion/Calibrate", "N"),
        ("Reversion/ReversionType", "HullWhite"),
        ("Reversion/ParamType", "Constant"),
        ("ParameterTransformation/ShiftHorizon", "0.0"),
        ("ParameterTransformation/Scaling", "1.0"),
    )
    for path, value in expected:
        _require(config, path, value)
    _require(config, "FloatSpreadMapping", "proRata")
    if config.value("Reversion/TimeGrid"):
        raise ValueError("constant MinimalSetup LGM reversion needs an empty TimeGrid")
    alpha_times = _numbers(config, "Volatility/TimeGrid")
    initial = _numbers(config, "Volatility/InitialValue")
    if alpha_times != _ALPHA_TIME_GRID or initial != _INITIAL_ALPHA_VALUES:
        raise ValueError("pinned MinimalSetup LGM alpha grid or initial values differ")
    try:
        kappa = float(config.value("Reversion/InitialValue"))
    except ValueError as exc:
        raise ValueError("MinimalSetup LGM reversion must be numeric") from exc
    expiries = tuple(part.strip() for part in config.value(
        "CalibrationSwaptions/Expiries").split(","))
    terms = tuple(part.strip() for part in config.value(
        "CalibrationSwaptions/Terms").split(","))
    strikes = tuple(part.strip() for part in config.value(
        "CalibrationSwaptions/Strikes", default="").split(",") if part.strip())
    if (len(expiries) != 11 or len(terms) != 11 or any(not x for x in (*expiries, *terms))
            or strikes):
        raise ValueError("pinned MinimalSetup eleven-point ATM calibration basket differs")
    return LgmCalibrationConfiguration(code, model_day_counter, kappa, "proRata",
        alpha_times, initial, expiries, terms, strikes,
        parsed.source_sha256, config.qualifier, config.cloned_from)


def build_minimal_setup_joint_path_input(
    source_input: str | Path | MinimalSetupRequest, *, asof: date, path_count: int,
    expected_simulation_sha256: str,
) -> MinimalSetupJointPathInput:
    """Resolve the pinned MinimalSetup dates and Sobol factors before simulation."""
    if (isinstance(path_count, bool) or not isinstance(path_count, int)
            or path_count <= 0 or path_count > 1000):
        raise ValueError("MinimalSetup Sobol path prefix must be between 1 and 1000")
    model = load_minimal_setup_simulation(source_input)
    if model.source_sha256 != expected_simulation_sha256:
        raise ValueError("joint calibration and process simulation XML differ")
    process = model.process
    resolved = _resolve_grid(process.grid_input, asof,
        process.resolved_calendar_name or ",".join(process.calendar),
        _day_counter(process.day_counter), None, "ActualDate")
    if resolved.day_counter_name != process.day_counter:
        raise ValueError("resolved ORE process clock differs from its model input")
    grid = SimulationGrid(resolved.dates, resolved.model_times, resolved.day_counter_name)
    stream = SobolBridgeStream(process.seed, grid.model_times,
        model.cross_asset.factor_order, tuple(range(process.samples)),
        "domestic_cross_asset")
    return MinimalSetupJointPathInput(model, grid, stream)


__all__ = [
    "MinimalSetupJointPathInput", "build_minimal_setup_joint_path_input",
    "load_minimal_setup_simulation", "resolve_minimal_setup_lgm_calibration",
]
