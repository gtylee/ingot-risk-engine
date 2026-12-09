"""Quote-free typed inputs for source calibration assembly."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Literal

from ingot.adapters.model_inputs.cross_asset import (
    OreComponentConfiguration,
    OreFxConfiguration,
)
from ingot.ore_definitions.types import PeriodSpec


@dataclass(frozen=True, slots=True)
class CalibrationClock:
    """Source simulation clock and separate market clocks used for knots."""

    asof: date
    process_day_counter: str
    process_calendar: tuple[str, ...]
    ir_knot_time_basis: str = "selected calibration discount curve timeFromReference"
    fx_knot_time_basis: str = "selected domestic discount curve timeFromReference"

    def __post_init__(self) -> None:
        if (isinstance(self.asof, datetime) or not isinstance(self.asof, date)
                or not self.process_day_counter.strip() or not self.process_calendar
                or any(not item.strip() for item in self.process_calendar)):
            raise ValueError("invalid source calibration clock")
        object.__setattr__(self, "process_calendar", tuple(self.process_calendar))


@dataclass(frozen=True, slots=True)
class MarketObjectReference:
    """Selected market role and ORE object reference used by a request."""

    role: str
    requested_configuration: str
    selected_configuration: str
    object_type: str
    selected_section_id: str
    source_section_id: str
    object_key: str
    object_reference: str

    def __post_init__(self) -> None:
        if any(not value.strip() for value in (
            self.role, self.requested_configuration, self.selected_configuration,
            self.object_type, self.selected_section_id, self.source_section_id,
            self.object_key, self.object_reference,
        )):
            raise ValueError("market surface reference fields must be non-empty")


@dataclass(frozen=True, slots=True)
class FxMarketOrientation:
    """Source FX object orientation relative to an ORE model factor."""

    model_pair: str
    source_spot_pair: str
    source_spot_reference: MarketObjectReference
    invert_spot_to_model: bool
    source_volatility_pair: str

    def __post_init__(self) -> None:
        for pair in (self.model_pair, self.source_spot_pair, self.source_volatility_pair):
            if len(pair) != 6 or not pair.isalpha() or pair.upper() != pair:
                raise ValueError("FX model and market pairs must be ordered currency pairs")
        if (self.source_spot_reference.object_type != "FxSpots"
                or self.source_spot_reference.object_key != self.source_spot_pair
                or self.invert_spot_to_model != (self.source_spot_pair != self.model_pair)):
            raise ValueError("FX spot reference must match the selected source pair")


@dataclass(frozen=True, slots=True)
class CalibrationDateSpec:
    """An exact calendar coordinate; never coerce a source date into a tenor."""

    date: date
    source: str

    def __post_init__(self) -> None:
        if (isinstance(self.date, datetime) or not isinstance(self.date, date)
                or not self.source.strip()):
            raise ValueError("invalid exact calibration coordinate")
        try:
            if date.fromisoformat(self.source) != self.date:
                raise ValueError("exact calibration coordinate differs from its source date")
        except ValueError as exc:
            raise ValueError("invalid exact calibration coordinate source") from exc


CalibrationCoordinate = PeriodSpec | CalibrationDateSpec


def _valid_coordinate(value: CalibrationCoordinate) -> bool:
    return (isinstance(value, CalibrationDateSpec)
            or (isinstance(value, PeriodSpec) and value.amount > 0 and bool(value.source)))


@dataclass(frozen=True, slots=True)
class CalibrationTargetRequest:
    """One requested volatility-surface coordinate, with no quote value."""

    ordinal: int
    expiry: CalibrationCoordinate
    term: CalibrationCoordinate | None
    strike_kind: Literal["ATM", "ATMF", "ABSOLUTE"]
    absolute_strike: float | None
    surface: MarketObjectReference
    expiry_date: date | None
    expiry_date_rule: str

    def __post_init__(self) -> None:
        if (isinstance(self.ordinal, bool) or self.ordinal < 0
                or not _valid_coordinate(self.expiry)
                or self.strike_kind not in {"ATM", "ATMF", "ABSOLUTE"}
                or (self.strike_kind == "ABSOLUTE") != (self.absolute_strike is not None)
                or (self.absolute_strike is not None
                    and (not isfinite(self.absolute_strike) or self.absolute_strike <= 0))
                or (self.expiry_date is not None
                    and (isinstance(self.expiry_date, datetime)
                         or not isinstance(self.expiry_date, date)))
                or (isinstance(self.expiry, CalibrationDateSpec)
                    and self.expiry_date != self.expiry.date)
                or not self.expiry_date_rule.strip()):
            raise ValueError("invalid calibration target request")
        if self.term is not None and not _valid_coordinate(self.term):
            raise ValueError("calibration swaption term must be positive")


@dataclass(frozen=True, slots=True)
class CalibrationParameterRequest:
    """Source parameter block and ORE's calibration knot override rule."""

    name: Literal["Volatility", "Reversion", "Sigma"]
    parameter_type: str
    calibration_type: str
    initial_values: tuple[float, ...]
    configured_time_grid: tuple[float, ...]
    knot_expiry_candidates: tuple[CalibrationCoordinate, ...]
    effective_knot_rule: str
    time_basis: str

    def __post_init__(self) -> None:
        if (self.name not in {"Volatility", "Reversion", "Sigma"}
                or not self.parameter_type.strip() or not self.calibration_type.strip()
                or not self.initial_values
                or not all(isfinite(value) for value in self.initial_values)
                or not all(isfinite(value) and value >= 0 for value in self.configured_time_grid)
                or (self.name == "Sigma" and not self.knot_expiry_candidates)
                or any(not _valid_coordinate(item) for item in self.knot_expiry_candidates)
                or not self.effective_knot_rule.strip()
                or not self.time_basis.strip()):
            raise ValueError("invalid calibration parameter request")
        object.__setattr__(self, "initial_values", tuple(self.initial_values))
        object.__setattr__(self, "configured_time_grid", tuple(self.configured_time_grid))
        object.__setattr__(self, "knot_expiry_candidates", tuple(self.knot_expiry_candidates))


@dataclass(frozen=True, slots=True)
class FactorCalibrationRequest:
    """One ordered IR or FX factor's source calibration request."""

    factor: str
    family: Literal["IR", "FX"]
    currency: str
    configuration_qualifier: str
    cloned_from: str | None
    source_configuration: OreComponentConfiguration | OreFxConfiguration
    calibration_type: str
    parameters: tuple[CalibrationParameterRequest, ...]
    targets: tuple[CalibrationTargetRequest, ...]
    surface: MarketObjectReference
    discount_curves: tuple[MarketObjectReference, ...]
    fx_orientation: FxMarketOrientation | None = None

    def __post_init__(self) -> None:
        if (not self.factor.strip() or self.family not in {"IR", "FX"}
                or len(self.currency) != 3 or not self.currency.isalpha()
                or not self.configuration_qualifier.strip()
                or not self.calibration_type.strip() or not self.parameters or not self.targets
                or not self.discount_curves
                or any(target.surface != self.surface for target in self.targets)
                or (self.family == "FX") != (self.fx_orientation is not None)):
            raise ValueError("invalid factor calibration request")
        if self.family == "IR":
            if (not isinstance(self.source_configuration, OreComponentConfiguration)
                    or self.source_configuration.currency != self.currency
                    or self.source_configuration.qualifier != self.configuration_qualifier
                    or self.source_configuration.cloned_from != self.cloned_from
                    or self.factor != f"IR:{self.currency}"
                    or self.surface.object_type != "SwaptionVolatilities"
                    or self.surface.object_key != self.currency
                    or len(self.discount_curves) != 1
                    or self.discount_curves[0].object_type != "DiscountingCurves"
                    or self.discount_curves[0].object_key != self.currency
                    or self.discount_curves[0].role != "lgmcalibration"
                    or self.surface.role != "lgmcalibration"
                    or any(target.term is None or target.strike_kind == "ATMF"
                           for target in self.targets)
                    or any(parameter.name == "Sigma" for parameter in self.parameters)):
                raise ValueError("IR calibration request has inconsistent source objects or targets")
        else:
            if (not isinstance(self.source_configuration, OreFxConfiguration)
                    or self.source_configuration.foreign_currency != self.currency
                    or self.source_configuration.qualifier != self.configuration_qualifier
                    or self.source_configuration.cloned_from != self.cloned_from
                    or self.factor != f"FX:{self.fx_orientation.model_pair}"
                    or self.surface.object_type != "FxVolatilities"
                    or self.surface.object_key != self.fx_orientation.source_volatility_pair
                    or len(self.discount_curves) != 2
                    or any(item.object_type != "DiscountingCurves"
                           or item.role != "fxcalibration" for item in self.discount_curves)
                    or self.surface.role != "fxcalibration"
                    or any(target.term is not None or target.strike_kind == "ATM"
                           or not isinstance(target.expiry, PeriodSpec)
                           for target in self.targets)
                    or any(parameter.name != "Sigma" for parameter in self.parameters)):
                raise ValueError("FX calibration request has inconsistent source objects or targets")
            if self.fx_orientation.model_pair != (
                    f"{self.currency}{self.source_configuration.domestic_currency}"):
                raise ValueError("FX calibration factor must preserve its configured domestic currency")
            if tuple(item.object_key for item in self.discount_curves) != (
                    self.source_configuration.domestic_currency, self.currency):
                raise ValueError("FX calibration discount curves must be domestic then foreign")
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "discount_curves", tuple(self.discount_curves))


@dataclass(frozen=True, slots=True)
class CalibrationRequestSet:
    """All active factor calibration requests in the source model order."""

    source_sha256: str
    factor_order: tuple[str, ...]
    clock: CalibrationClock
    requests: tuple[FactorCalibrationRequest, ...]

    def __post_init__(self) -> None:
        if (len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)
                or not self.factor_order
                or tuple(request.factor for request in self.requests)
                   != tuple(factor for factor in self.factor_order
                            if any(item.factor == factor for item in self.requests))
                or len({request.factor for request in self.requests}) != len(self.requests)):
            raise ValueError("invalid ordered calibration request set")
        object.__setattr__(self, "factor_order", tuple(self.factor_order))
        object.__setattr__(self, "requests", tuple(self.requests))

    @property
    def target_count(self) -> int:
        return sum(len(request.targets) for request in self.requests)
