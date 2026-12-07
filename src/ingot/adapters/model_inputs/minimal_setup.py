"""Fail-closed LGM settings adapter for the pinned MinimalSetup source."""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field, replace
from datetime import date
from pathlib import Path

from ingot.adapters.model_inputs.cross_asset import (
    OreSimulationModelInput,
    parse_ore_simulation_model,
)
from ingot.adapters.model_inputs.ore_lgm_configuration import resolve_lgm_configuration
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.ore_definitions._grid import (
    _calendar_name_from_ore_tokens, _day_counter, _resolve_grid,
)
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.adapters.minimal_setup_request import MinimalSetupRequest




@dataclass(frozen=True, slots=True)
class MinimalSetupJointPathInput:
    model: OreSimulationModelInput
    grid: SimulationGrid
    stream: SobolBridgeStream
    model_context: MinimalSetupRunModelContext

    def __post_init__(self) -> None:
        if self.model is not self.model_context.model:
            raise ValueError("MinimalSetup path input must retain its resolved run model context")

    @property
    def source_simulation_sha256(self) -> str:
        return self.model.source_sha256


@dataclass(frozen=True, slots=True, init=False)
class MinimalSetupRunModelContext:
    """One source-bound parse of simulation.xml and its ordered model axes."""

    source: BoundSourceFile
    model: OreSimulationModelInput = dataclass_field(init=False)

    def __init__(self, source: BoundSourceFile) -> None:
        """Parse the model only from the exact bytes carried by its source binding."""
        if not isinstance(source, BoundSourceFile):
            raise TypeError("MinimalSetup model context requires bound simulation.xml bytes")
        model = parse_ore_simulation_model(source.contents)
        if model.source_sha256 != source.sha256:
            raise ValueError("MinimalSetup model parse does not match bound source bytes")
        resolved_calendar_name = _calendar_name_from_ore_tokens(model.process.calendar)
        if resolved_calendar_name is not None:
            process = replace(model.process, resolved_calendar_name=resolved_calendar_name)
            cross_asset = replace(model.cross_asset, process=process)
            model = replace(model, cross_asset=cross_asset, process=process)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "model", model)

    @property
    def source_simulation_sha256(self) -> str:
        return self.source.sha256

    @property
    def factor_order(self) -> tuple[str, ...]:
        return self.model.cross_asset.factor_order

    def assert_current(self) -> None:
        current = bind_source_file(self.source.path, "MinimalSetup simulation.xml")
        if current.sha256 != self.source.sha256:
            raise ValueError("MinimalSetup simulation.xml changed after model resolution")

    def validate_source_input(self, source_input: str | Path | MinimalSetupRequest) -> None:
        if isinstance(source_input, MinimalSetupRequest):
            source_input.validate_source_files()
            path = source_input.files["simulation.xml"]
        else:
            path = Path(source_input) / "simulation.xml"
        candidate = bind_source_file(path, "MinimalSetup simulation.xml")
        if candidate.sha256 != self.source.sha256:
            raise ValueError("MinimalSetup simulation source differs from resolved model context")

    def correlation_for(
        self, factors: tuple[str, ...], *, require_explicit_pairs: bool = False,
    ) -> tuple[tuple[float, ...], ...]:
        """Return the configured matrix in the caller's explicit factor order."""
        requested = tuple(factors)
        if (not requested or len(requested) != len(set(requested))
                or not set(requested).issubset(self.factor_order)):
            raise ValueError("requested model factors do not match the resolved ORE factor axes")
        if require_explicit_pairs:
            declared = {frozenset(pair)
                        for pair in self.model.cross_asset.explicit_correlation_pairs}
            needed = {frozenset((left, right))
                      for index, left in enumerate(requested)
                      for right in requested[index + 1:]}
            if not needed.issubset(declared):
                raise ValueError("simulation.xml must explicitly configure each selected factor pair")
        indices = tuple(self.factor_order.index(factor) for factor in requested)
        matrix = self.model.cross_asset.correlation
        return tuple(tuple(matrix[i][j] for j in indices) for i in indices)


def _simulation_path(source_input: str | Path | MinimalSetupRequest) -> Path:
    if isinstance(source_input, MinimalSetupRequest):
        source_input.validate_source_files()
        return source_input.files["simulation.xml"]
    return Path(source_input) / "simulation.xml"


def _validate_minimal_setup_profile(model: OreSimulationModelInput) -> None:
    cross_asset, process = model.cross_asset, model.process
    if (len(cross_asset.currencies) != 2
            or not process.resolved_calendar_name
            or cross_asset.measure != "LGM" or cross_asset.discretization != "Exact"
            or cross_asset.salvaging_algorithm != "None"
            or process.scenario != "Simple"
            or process.grid != "81,6M" or process.sequence != "SobolBrownianBridge"
            or process.seed != 42 or process.samples != 1000
            or process.discretization != "Exact" or process.ordering != "Steps"
            or process.direction_integers != "JoeKuoD7"
            or process.day_counter != "Actual/Actual (ISDA)"):
        raise ValueError(
            "MinimalSetup process/model configuration differs from the supported "
            "two-currency LGM process profile")


def load_minimal_setup_simulation(
    source_input: str | Path | MinimalSetupRequest,
) -> OreSimulationModelInput:
    """Load the supported two-currency MinimalSetup LGM process for any configured currencies."""
    return resolve_minimal_setup_run_model_context(source_input).model


def resolve_minimal_setup_run_model_context(
    source_input: str | Path | MinimalSetupRequest | MinimalSetupRunModelContext,
) -> MinimalSetupRunModelContext:
    """Bind a supported two-currency MinimalSetup model to one exact source parse."""
    if isinstance(source_input, MinimalSetupRunModelContext):
        source_input.assert_current()
        _validate_minimal_setup_profile(source_input.model)
        return source_input
    source = bind_source_file(_simulation_path(source_input), "MinimalSetup simulation.xml")
    context = MinimalSetupRunModelContext(source)
    _validate_minimal_setup_profile(context.model)
    return context


def resolve_minimal_setup_lgm_calibration(
                                          source_input: str | Path | MinimalSetupRequest, currency: str,
                                          model_day_counter: str, *,
                                          model_context: MinimalSetupRunModelContext | None = None
                                          ) -> LgmCalibrationConfiguration:
    """Resolve currency-specific or ORE-cloned LGM data from the bound model."""
    context = (resolve_minimal_setup_run_model_context(source_input)
               if model_context is None else model_context)
    context.validate_source_input(source_input)
    _validate_minimal_setup_profile(context.model)
    parsed = context.model
    code = currency.strip().upper()
    if code not in context.model.cross_asset.currencies:
        raise ValueError(f"currency {code!r} is not selected by the resolved ORE model")
    config = resolve_lgm_configuration(parsed, code, model_day_counter)
    return config


def build_minimal_setup_joint_path_input(
    source_input: str | Path | MinimalSetupRequest, *, asof: date, path_count: int,
    expected_simulation_sha256: str,
    model_context: MinimalSetupRunModelContext | None = None,
) -> MinimalSetupJointPathInput:
    """Resolve the pinned MinimalSetup dates and Sobol factors before simulation."""
    if (isinstance(path_count, bool) or not isinstance(path_count, int)
            or path_count <= 0 or path_count > 1000):
        raise ValueError("MinimalSetup Sobol path prefix must be between 1 and 1000")
    context = (resolve_minimal_setup_run_model_context(source_input)
               if model_context is None else model_context)
    context.validate_source_input(source_input)
    _validate_minimal_setup_profile(context.model)
    model = context.model
    if context.source_simulation_sha256 != expected_simulation_sha256:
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
    return MinimalSetupJointPathInput(model, grid, stream, context)


__all__ = [
    "MinimalSetupJointPathInput", "MinimalSetupRunModelContext",
    "build_minimal_setup_joint_path_input", "load_minimal_setup_simulation",
    "resolve_minimal_setup_lgm_calibration", "resolve_minimal_setup_run_model_context",
]
