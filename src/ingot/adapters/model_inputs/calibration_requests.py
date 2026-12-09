"""Resolve source calibration coordinates before market quotes are assembled.

This layer preserves ORE model order, complete default blocks, selected market
surface references, and the clocks needed by a later market-bound calibrator.
It intentionally carries quote coordinates only; it never invents quote values
or calibrated parameters.
"""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.adapters.model_inputs.cross_asset import (
    OreComponentConfiguration,
    OreFxConfiguration,
    OreSimulationModelInput,
)
from ingot.adapters.model_inputs.calibration_request_types import (
    CalibrationClock, CalibrationCoordinate, CalibrationDateSpec,
    CalibrationParameterRequest,
    CalibrationRequestSet,
    CalibrationTargetRequest,
    FactorCalibrationRequest,
    FxMarketOrientation,
    MarketObjectReference,
)
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions._xml_common import parse_period
from ingot.ore_definitions.types import PeriodSpec


def _field(config: OreComponentConfiguration | OreFxConfiguration,
           path: str, *, default: str | None = None) -> str:
    return config.value(path, default=default)


def _bool_field(config: OreComponentConfiguration | OreFxConfiguration, path: str) -> bool:
    value = _field(config, path).strip().upper()
    if value not in {"Y", "N"}:
        raise ValueError(f"unsupported ORE calibration flag {path}={value!r}")
    return value == "Y"


def _number_list(config: OreComponentConfiguration | OreFxConfiguration,
                 path: str, *, required: bool) -> tuple[float, ...]:
    raw = _field(config, path, default="")
    if not raw.strip():
        if required:
            raise ValueError(f"active calibration requires nonempty {path}")
        return ()
    try:
        result = tuple(float(item.strip()) for item in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"ORE calibration field {path} must contain numbers") from exc
    if (any(not isfinite(item) for item in result)
            or (required and not result)
            or (path.endswith("InitialValue") and any(item <= 0 for item in result))
            or (path.endswith("TimeGrid") and any(item < 0 for item in result))):
        raise ValueError(f"invalid ORE calibration numeric list {path}")
    return result


def _market_object(roles: Mapping[str, ResolvedMarketRole], role_name: str,
                   object_type: str, key: str) -> MarketObjectReference:
    role = roles.get(role_name)
    if role is None or role.role != role_name:
        raise ValueError(f"selected ORE market role {role_name!r} is required")
    mapping = role.objects.get(object_type)
    if mapping is None:
        raise ValueError(f"selected ORE market role {role_name!r} lacks {object_type}")
    if key not in mapping.values:
        raise ValueError(f"selected ORE {object_type} object is missing for {key}")
    source_section = mapping.source_ids.get(key)
    reference = mapping.values[key]
    if not source_section or not reference:
        raise ValueError(f"selected ORE {object_type} object is unresolved for {key}")
    return MarketObjectReference(
        role_name, role.requested_configuration, role.selected_configuration,
        object_type, mapping.selected_id, source_section, key, reference,
    )


def _pair_key(mapping, model_pair: str) -> str:
    reverse = model_pair[3:] + model_pair[:3]
    if model_pair in mapping.values:
        return model_pair
    if reverse in mapping.values:
        return reverse
    raise ValueError(f"selected ORE {mapping.object_type} has no mapping for {model_pair}")


def _strike(raw: str, *, default: Literal["ATM", "ATMF"], family: str
            ) -> tuple[Literal["ATM", "ATMF", "ABSOLUTE"], float | None]:
    value = raw.strip().upper() or default
    if value in {"ATM", "ATMF"}:
        if family == "IR" and value == "ATMF":
            raise ValueError("ORE LGM swaption strike must be ATM or absolute")
        if family == "FX" and value == "ATM":
            raise ValueError("ORE FX option strike must be ATMF or absolute")
        return value, None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"unsupported ORE {family} calibration strike {raw!r}") from exc
    if not isfinite(number) or number <= 0:
        raise ValueError(f"invalid absolute ORE calibration strike {raw!r}")
    return "ABSOLUTE", number


def _csv_field(config: OreComponentConfiguration | OreFxConfiguration,
               path: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    raw = _field(config, path, default="")
    values = tuple(item.strip() for item in raw.split(",")) if raw.strip() else ()
    if not values and allow_empty:
        return ()
    if not values or any(not value for value in values):
        raise ValueError(f"active calibration requires a valid {path} list")
    return values


def _add_period(asof: date, period: PeriodSpec) -> date:
    units = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    result = ql_asof + ql.Period(period.amount, units[period.unit])
    return date(result.year(), int(result.month()), result.dayOfMonth())


def _knot_expiry_candidates(asof: date, expiries: tuple[CalibrationCoordinate, ...],
                            *, allow_single: bool = False) -> tuple[CalibrationCoordinate, ...]:
    """Order and deduplicate source tenors before excluding the final knot.

    The selected volatility surface and discount curve still determine the
    actual helper date and model time, so these remain source-tenor candidates.
    """
    def candidate_date(item: CalibrationCoordinate) -> date:
        return item.date if isinstance(item, CalibrationDateSpec) else _add_period(asof, item)

    ordered: list[tuple[date, CalibrationCoordinate]] = []
    # Exact dates and tenor-derived dates can coincide before calendar
    # adjustment but resolve to different helper exercises. Do not collapse
    # those source coordinate types before resolving the market calendar.
    seen_dates: set[tuple[type, date]] = set()
    for period in sorted(expiries, key=candidate_date):
        expiry_date = candidate_date(period)
        key = (type(period), expiry_date)
        if key not in seen_dates:
            seen_dates.add(key)
            ordered.append((expiry_date, period))
    candidates = tuple(period for _, period in ordered[:-1])
    if not candidates and not (allow_single and len(expiries) == 1):
        raise ValueError("active ORE calibration needs at least two distinct expiry dates")
    return candidates


def _parameter(config: OreComponentConfiguration | OreFxConfiguration,
               name: Literal["Volatility", "Reversion", "Sigma"],
               *, asof: date, time_basis: str, knot_expiries: tuple[CalibrationCoordinate, ...]
               ) -> CalibrationParameterRequest | None:
    prefix = "Sigma" if name == "Sigma" else name
    if not _bool_field(config, f"{prefix}/Calibrate"):
        return None
    calibration_type = _field(config, "CalibrationType").strip()
    parameter_type = _field(config, f"{prefix}/ParamType").strip()
    if calibration_type.casefold() != "bootstrap":
        raise ValueError(f"active ORE {name} request supports Bootstrap only")
    if parameter_type.casefold() != "piecewise":
        raise ValueError(f"active ORE {name} Bootstrap request requires Piecewise parameters")
    initial_values = _number_list(config, f"{prefix}/InitialValue", required=True)
    configured_grid = _number_list(config, f"{prefix}/TimeGrid", required=False)
    # ORE LgmBuilder/FxBsBuilder replace this configured grid with distinct
    # target expiry times except the last one during piecewise bootstrapping.
    knot_candidates = _knot_expiry_candidates(
        asof, knot_expiries, allow_single=name != "Sigma")
    return CalibrationParameterRequest(
        name, parameter_type, calibration_type, initial_values, configured_grid,
        knot_candidates,
        "sorted distinct helper expiry times excluding the latest; market dates/times resolve later",
        time_basis,
    )


def _ir_coordinate(value: str) -> CalibrationCoordinate:
    if value[-1:].upper() in {"D", "W", "M", "Y"}:
        return parse_period(value)
    try:
        # ORE permits date strings; accept unambiguous ISO exact dates here.
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"unsupported IR calibration date or period {value!r}") from exc
    return CalibrationDateSpec(parsed, value)


def _ir_expiry_rule(expiry: CalibrationCoordinate, term: CalibrationCoordinate) -> str:
    if isinstance(expiry, CalibrationDateSpec):
        return "exact source expiry date; surface queried at that date"
    if isinstance(term, CalibrationDateSpec):
        return "dated term helper uses selected surface optionDateFromTenor(expiry)"
    return "period helper expiry from selected swap-index fixing calendar/BDC; surface queried by option tenor"


def _ir_request(config: OreComponentConfiguration, roles: Mapping[str, ResolvedMarketRole],
                asof: date
                ) -> FactorCalibrationRequest | None:
    active = _bool_field(config, "Volatility/Calibrate") or _bool_field(
        config, "Reversion/Calibrate")
    if not active:
        return None
    calibration_type = _field(config, "CalibrationType").strip()
    if calibration_type.casefold() != "bootstrap":
        raise ValueError(f"active ORE LGM request for {config.currency} requires Bootstrap")
    raw_expiries = _csv_field(config, "CalibrationSwaptions/Expiries")
    raw_terms = _csv_field(config, "CalibrationSwaptions/Terms")
    raw_strikes = _csv_field(config, "CalibrationSwaptions/Strikes", allow_empty=True)
    if len(raw_expiries) != len(raw_terms):
        raise ValueError(f"{config.currency} ORE swaption expiry and term baskets are misaligned")
    if raw_strikes and len(raw_strikes) != len(raw_expiries):
        raise ValueError(f"{config.currency} ORE swaption strike basket is misaligned")
    expiries = tuple(_ir_coordinate(value) for value in raw_expiries)
    terms = tuple(_ir_coordinate(value) for value in raw_terms)
    if any(isinstance(expiry, CalibrationDateSpec) and expiry.date <= asof
           for expiry in expiries):
        raise ValueError("IR calibration exact expiry must follow the as-of date")
    strikes = raw_strikes or tuple("" for _ in expiries)
    # A single native IR bootstrap helper sets the sole alpha and has no
    # interior model-time knots. FX still requires two distinct expiries.
    surface = _market_object(roles, "lgmcalibration", "SwaptionVolatilities", config.currency)
    discount_curve = _market_object(
        roles, "lgmcalibration", "DiscountingCurves", config.currency)
    targets = tuple(
        CalibrationTargetRequest(
            ordinal, expiry, term, *_strike(strike, default="ATM", family="IR"),
            surface, expiry.date if isinstance(expiry, CalibrationDateSpec) else None,
            _ir_expiry_rule(expiry, term),
        )
        for ordinal, (expiry, term, strike) in enumerate(zip(expiries, terms, strikes, strict=True))
    )
    parameters = tuple(parameter for parameter in (
        _parameter(config, "Volatility", asof=asof,
                   time_basis="selected calibration discount curve",
                   knot_expiries=expiries),
        _parameter(config, "Reversion", asof=asof,
                   time_basis="selected calibration discount curve",
                   knot_expiries=expiries),
    ) if parameter is not None)
    if not parameters:
        return None
    return FactorCalibrationRequest(
        f"IR:{config.currency}", "IR", config.currency, config.qualifier,
        config.cloned_from, config, calibration_type, parameters, targets, surface,
        (discount_curve,),
    )


def _fx_request(config: OreFxConfiguration, roles: Mapping[str, ResolvedMarketRole],
                asof: date) -> FactorCalibrationRequest | None:
    if not _bool_field(config, "Sigma/Calibrate"):
        return None
    calibration_type = _field(config, "CalibrationType").strip()
    if calibration_type.casefold() != "bootstrap":
        raise ValueError(f"active ORE FX request for {config.foreign_currency} requires Bootstrap")
    raw_expiries = _csv_field(config, "CalibrationOptions/Expiries")
    raw_strikes = _csv_field(config, "CalibrationOptions/Strikes", allow_empty=True)
    if raw_strikes and len(raw_strikes) != len(raw_expiries):
        raise ValueError(f"{config.foreign_currency} ORE FX expiry and strike baskets are misaligned")
    expiries = tuple(parse_period(value) for value in raw_expiries)
    strikes = raw_strikes or tuple("" for _ in expiries)
    if len(expiries) < 2:
        raise ValueError(f"{config.foreign_currency} ORE FX basket needs at least two expiries")
    model_pair = f"{config.foreign_currency}{config.domestic_currency}"
    role = roles.get("fxcalibration")
    if role is None or role.role != "fxcalibration":
        raise ValueError("selected ORE market role 'fxcalibration' is required")
    spot_mapping = role.objects.get("FxSpots")
    vol_mapping = role.objects.get("FxVolatilities")
    if spot_mapping is None:
        raise ValueError("selected ORE market role 'fxcalibration' lacks FxSpots")
    if vol_mapping is None:
        raise ValueError("selected ORE market role 'fxcalibration' lacks FxVolatilities")
    spot_key = _pair_key(spot_mapping, model_pair)
    vol_key = _pair_key(vol_mapping, model_pair)
    spot = _market_object(roles, "fxcalibration", "FxSpots", spot_key)
    surface = _market_object(roles, "fxcalibration", "FxVolatilities", vol_key)
    discount_curves = (
        _market_object(roles, "fxcalibration", "DiscountingCurves", config.domestic_currency),
        _market_object(roles, "fxcalibration", "DiscountingCurves", config.foreign_currency),
    )
    orientation = FxMarketOrientation(
        model_pair, spot_key, spot, spot_key != model_pair, vol_key,
    )
    targets = tuple(
        CalibrationTargetRequest(
            ordinal, expiry, None, *_strike(strike, default="ATMF", family="FX"),
            surface, _add_period(asof, expiry),
            "asof plus the unadjusted ORE option-expiry tenor",
        )
        for ordinal, (expiry, strike) in enumerate(zip(expiries, strikes, strict=True))
    )
    parameter = _parameter(
        config, "Sigma", asof=asof,
        time_basis="selected domestic discount curve",
        knot_expiries=expiries,
    )
    if parameter is None:
        return None
    return FactorCalibrationRequest(
        f"FX:{model_pair}", "FX", config.foreign_currency, config.qualifier,
        config.cloned_from, config, calibration_type, (parameter,), targets, surface,
        discount_curves, orientation,
    )


def resolve_calibration_requests(
    model: OreSimulationModelInput,
    *,
    asof: date,
    market_roles: Mapping[str, ResolvedMarketRole],
) -> CalibrationRequestSet:
    """Build ordered, quote-free calibration requests from resolved ORE inputs.

    ``market_roles`` must come from the source-bound TodayMarket selector
    resolver. Surface references are required, but quote values and numerical
    model outputs belong to the later market/calibration layer.
    """
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("calibration request asof must be a date")
    process = model.process
    clock = CalibrationClock(asof, process.day_counter, process.calendar)
    cross_asset = model.cross_asset
    requests: list[FactorCalibrationRequest] = []
    for config in cross_asset.rate_models:
        request = _ir_request(config, market_roles, asof)
        if request is not None:
            requests.append(request)
    for config in cross_asset.fx_models:
        request = _fx_request(config, market_roles, asof)
        if request is not None:
            requests.append(request)
    return CalibrationRequestSet(
        model.source_sha256, cross_asset.factor_order, clock, tuple(requests),
    )


__all__ = [
    "CalibrationClock", "CalibrationParameterRequest", "CalibrationRequestSet",
    "CalibrationTargetRequest", "FactorCalibrationRequest", "FxMarketOrientation",
    "MarketObjectReference", "resolve_calibration_requests",
]
