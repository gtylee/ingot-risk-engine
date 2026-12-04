"""Typed, immutable definitions read from an ORE simulation XML file.

These values describe input configuration only. They do not represent a built
market, a calibrated model, a scenario identity, or an executable simulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Literal, Mapping


@dataclass(frozen=True, slots=True)
class PeriodSpec:
    amount: int
    unit: Literal["D", "W", "M", "Y"]
    source: str


@dataclass(frozen=True, slots=True)
class GridInput:
    source: str
    kind: Literal["uniform", "explicit"]
    count: int | None = None
    spacing: PeriodSpec | None = None
    periods: tuple[PeriodSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "periods", tuple(self.periods))
        if self.kind == "uniform":
            if self.count is None or self.count <= 0 or self.spacing is None or self.periods:
                raise ValueError("uniform grid needs a positive count and spacing")
        elif self.kind == "explicit":
            if self.count is not None or self.spacing is not None or not self.periods:
                raise ValueError("explicit grid needs one or more periods")
        else:
            raise ValueError(f"unknown grid kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class CloseOutGrid:
    """Calendar close-out schedule, kept distinct from observation dates."""

    lag: PeriodSpec
    mode: Literal["ActualDate", "StickyDate"]
    valuation_dates: tuple[date, ...]
    close_out_dates: tuple[date, ...]
    dates: tuple[date, ...]
    is_valuation_date: tuple[bool, ...]
    is_close_out_date: tuple[bool, ...]
    valuation_to_close_out: tuple[tuple[date, date], ...]


@dataclass(frozen=True, slots=True)
class ResolvedDateGrid:
    valuation_date: date
    calendar_name: str
    day_counter_name: str
    source_periods: tuple[PeriodSpec, ...]
    future_pillars: tuple[date, ...]
    dates: tuple[date, ...]
    model_times: tuple[float, ...]
    source_to_grid_indices: tuple[int, ...]
    close_out_grid: CloseOutGrid | None = None

    def __post_init__(self) -> None:
        for name in ("source_periods", "future_pillars", "dates", "model_times",
                     "source_to_grid_indices"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.dates or self.dates[0] != self.valuation_date:
            raise ValueError("resolved grid must insert the valuation date at index zero")
        if len(self.dates) != len(self.model_times) or self.model_times[0] != 0.0:
            raise ValueError("resolved dates and model times must align and start at t=0")
        if len(self.source_periods) != len(self.source_to_grid_indices):
            raise ValueError("each input grid pillar must retain its resolved index")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:])):
            raise ValueError("resolved grid dates must strictly increase")
        if any(b <= a for a, b in zip(self.model_times, self.model_times[1:])):
            raise ValueError("resolved model times must strictly increase")
        if any(i < 0 or i >= len(self.dates) for i in self.source_to_grid_indices):
            raise ValueError("source grid mapping points outside the resolved grid")


@dataclass(frozen=True, slots=True)
class Parameters:
    calendar: str
    day_counter: str
    grid: GridInput
    date_grid: ResolvedDateGrid | None
    sequence: str
    seed: int
    samples: int
    discretization: str | None
    close_out_lag: PeriodSpec | None
    mpor_mode: Literal["ActualDate", "StickyDate"]
    time_steps_per_year: int | None
    ordering: str
    direction_integers: str


@dataclass(frozen=True, slots=True)
class LgmParameterSpec:
    parameter_type: Literal["Constant", "Piecewise"]
    time_grid: tuple[float, ...]
    initial_values: tuple[float, ...]
    calibrate: bool
    values_role: Literal["fixed", "calibration_starting_values"]

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_grid", tuple(float(x) for x in self.time_grid))
        object.__setattr__(self, "initial_values", tuple(float(x) for x in self.initial_values))


@dataclass(frozen=True, slots=True)
class LgmModelSpec:
    qualifier: str
    calibration_type: str
    volatility_type: str
    reversion_type: str
    volatility: LgmParameterSpec
    reversion: LgmParameterSpec
    shift_horizon: float
    scaling: float
    float_spread_mapping: str = "proRata"
    calibration_expiries: tuple[str, ...] = ()
    calibration_terms: tuple[str, ...] = ()
    calibration_strikes: tuple[str, ...] = ()

    @property
    def calibration_requested(self) -> bool:
        return self.volatility.calibrate or self.reversion.calibrate


@dataclass(frozen=True, slots=True)
class ModelResolution:
    currency: str
    model: LgmModelSpec
    source_qualifier: str


@dataclass(frozen=True, slots=True)
class CorrelationSpec:
    factor1: str
    factor2: str
    value: float
    index1: int | None = None
    index2: int | None = None


@dataclass(frozen=True, slots=True)
class CrossAssetModel:
    domestic_currency: str
    currencies: tuple[str, ...]
    measure: str
    discretization: str
    bootstrap_tolerance: float
    interest_rate_models: tuple[LgmModelSpec, ...]
    resolved_interest_rate_models: Mapping[str, ModelResolution]
    correlations: tuple[CorrelationSpec, ...]
    unsupported_model_sections: tuple[str, ...] = ()
    unsupported_model_data: tuple[XmlElementRecord, ...] = ()
    salvaging_algorithm: str = "None"
    integration_policy: str = ""
    piecewise_integration: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "currencies", tuple(self.currencies))
        object.__setattr__(self, "interest_rate_models", tuple(self.interest_rate_models))
        object.__setattr__(self, "correlations", tuple(self.correlations))
        object.__setattr__(self, "unsupported_model_sections", tuple(self.unsupported_model_sections))
        object.__setattr__(self, "unsupported_model_data", tuple(self.unsupported_model_data))
        object.__setattr__(self, "resolved_interest_rate_models",
                           MappingProxyType(dict(self.resolved_interest_rate_models)))


@dataclass(frozen=True, slots=True)
class XmlElementRecord:
    """Lossless immutable record for a Market XML subtree."""

    name: str
    text: str
    attributes: tuple[tuple[str, str], ...]
    children: tuple[XmlElementRecord, ...]


@dataclass(frozen=True, slots=True)
class YieldCurveConfiguration:
    curve: str
    tenors: tuple[PeriodSpec, ...]
    interpolation: str | None = None
    extrapolation: str | None = None


@dataclass(frozen=True, slots=True)
class MarketNodeTenors:
    section: str
    coordinate: str
    field: str
    values: tuple[PeriodSpec, ...]


@dataclass(frozen=True, slots=True)
class MarketDefinition:
    base_currency: str | None
    currencies: tuple[str, ...]
    yield_curve_configurations: tuple[YieldCurveConfiguration, ...]
    default_interpolation: str | None
    default_extrapolation: str | None
    indices: tuple[str, ...]
    swap_indices: Mapping[str, str]
    volatility_node_tenors: tuple[MarketNodeTenors, ...]
    recorded_data: tuple[XmlElementRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "currencies", tuple(self.currencies))
        object.__setattr__(self, "yield_curve_configurations", tuple(self.yield_curve_configurations))
        object.__setattr__(self, "indices", tuple(self.indices))
        object.__setattr__(self, "swap_indices", MappingProxyType(dict(self.swap_indices)))
        object.__setattr__(self, "volatility_node_tenors", tuple(self.volatility_node_tenors))
        object.__setattr__(self, "recorded_data", tuple(self.recorded_data))


@dataclass(frozen=True, slots=True)
class ExecutionCapability:
    can_execute_simulation_xml: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SimulationXmlDefinitions:
    parameters: Parameters | None
    cross_asset_model: CrossAssetModel | None
    market: MarketDefinition | None
    execution_capability: ExecutionCapability
    warnings: tuple[str, ...] = ()
