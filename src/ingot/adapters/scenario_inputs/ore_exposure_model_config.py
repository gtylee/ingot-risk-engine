"""Resolve fixed ORE Exposure model-factor parameters and calibration inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.errors import UnsupportedInputError
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGM1F, LGMParams


@dataclass(frozen=True, slots=True)
class CalibrationInputDescriptor:
    factor: str
    component: str
    active: bool
    expiries: tuple[str, ...]
    terms: tuple[str, ...]
    strikes: tuple[str, ...]


def _config_value(config, path: str, *, default: str | None = None) -> str:
    matches = [value for key, value in config.fields if key == path]
    if len(matches) > 1:
        raise UnsupportedInputError(f"duplicate ORE model field {path}")
    if not matches:
        if default is not None:
            return default
        raise UnsupportedInputError(f"missing ORE model field {path}")
    return matches[0]


def _numbers(config, field: str, *, allow_empty: bool = False) -> tuple[float, ...]:
    raw = _config_value(config, field, default="" if allow_empty else None)
    if not raw.strip() and allow_empty:
        return ()
    try:
        values = tuple(float(item.strip()) for item in raw.split(","))
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid fixed ORE model number list {field}") from exc
    if not values or not all(isfinite(item) for item in values):
        raise UnsupportedInputError(f"invalid fixed ORE model number list {field}")
    return values


def _strings(config, field: str) -> tuple[str, ...]:
    raw = _config_value(config, field, default="")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _calibrate(config, path: str) -> bool:
    value = _config_value(config, path).upper()
    if value not in {"Y", "N"}:
        raise UnsupportedInputError(f"unsupported ORE calibration flag {path}={value!r}")
    return value == "Y"


def fixed_lgm_parameters(
    config, asof: date, day_counter: str, digest: str,
) -> tuple[LGMParams, CalibrationInputDescriptor]:
    if (_config_value(config, "CalibrationType").casefold() != "bootstrap"
            or _config_value(config, "Volatility/VolatilityType").casefold() != "hagan"
            or _config_value(config, "Reversion/ReversionType").casefold() != "hullwhite"):
        raise UnsupportedInputError(
            f"{config.currency} LGM supports only Bootstrap/Hagan alpha/HullWhite reversion")
    vol_active = _calibrate(config, "Volatility/Calibrate")
    rev_active = _calibrate(config, "Reversion/Calibrate")
    expiries = _strings(config, "CalibrationSwaptions/Expiries")
    terms = _strings(config, "CalibrationSwaptions/Terms")
    strikes = _strings(config, "CalibrationSwaptions/Strikes")
    if len(expiries) != len(terms) or (strikes and len(strikes) != len(expiries)):
        raise UnsupportedInputError(f"{config.currency} LGM calibration basket is misaligned")
    descriptor = CalibrationInputDescriptor(
        f"IR:{config.currency}", "swaption", vol_active or rev_active,
        expiries, terms, strikes,
    )
    if descriptor.active:
        raise UnsupportedInputError(
            f"{config.currency} requests active LGM calibration; source swaption quote resolution is unavailable")
    if _config_value(config, "Volatility/ParamType").casefold() not in {"constant", "piecewise"}:
        raise UnsupportedInputError(f"{config.currency} LGM volatility ParamType is unsupported")
    if _config_value(config, "Reversion/ParamType").casefold() not in {"constant", "piecewise"}:
        raise UnsupportedInputError(f"{config.currency} LGM reversion ParamType is unsupported")
    alpha_times = _numbers(config, "Volatility/TimeGrid", allow_empty=True)
    alpha_values = _numbers(config, "Volatility/InitialValue")
    kappa_times = _numbers(config, "Reversion/TimeGrid", allow_empty=True)
    kappa_values = _numbers(config, "Reversion/InitialValue")
    shift_horizon = float(_config_value(config, "ParameterTransformation/ShiftHorizon", default="0"))
    scaling = float(_config_value(config, "ParameterTransformation/Scaling", default="1"))
    if (not isfinite(shift_horizon) or shift_horizon < 0
            or not isfinite(scaling) or scaling <= 0):
        raise UnsupportedInputError(f"{config.currency} LGM transformation is invalid")
    provenance = f"ore-fixed-lgm:v1:{digest}:{config.currency}:{config.qualifier}"
    base = LGMParams(alpha_times, alpha_values, kappa_times, kappa_values,
                     0.0, 1.0, asof, day_counter, provenance)
    shift = -LGM1F(base).H(shift_horizon) if shift_horizon else 0.0
    params = LGMParams(alpha_times, alpha_values, kappa_times, kappa_values,
                       shift, scaling, asof, day_counter, provenance)
    return params, descriptor


def fixed_fx_parameters(config, digest: str) -> tuple[FxLgmFactor, CalibrationInputDescriptor]:
    active = _calibrate(config, "Sigma/Calibrate")
    expiries = _strings(config, "CalibrationOptions/Expiries")
    strikes = _strings(config, "CalibrationOptions/Strikes")
    if strikes and len(strikes) != len(expiries):
        raise UnsupportedInputError(f"{config.foreign_currency} FX calibration basket is misaligned")
    descriptor = CalibrationInputDescriptor(
        f"FX:{config.foreign_currency}{config.domestic_currency}",
        "fx_option", active, expiries, (), strikes,
    )
    if active:
        raise UnsupportedInputError(
            f"{config.foreign_currency} requests active FX calibration; source FX option quote resolution is unavailable")
    if _config_value(config, "CalibrationType").casefold() != "bootstrap":
        raise UnsupportedInputError(f"{config.foreign_currency} FX CalibrationType is unsupported")
    if _config_value(config, "Sigma/ParamType").casefold() not in {"constant", "piecewise"}:
        raise UnsupportedInputError(f"{config.foreign_currency} FX Sigma ParamType is unsupported")
    times = _numbers(config, "Sigma/TimeGrid", allow_empty=True)
    values = _numbers(config, "Sigma/InitialValue")
    return FxLgmFactor(config.foreign_currency, config.domestic_currency, times, values), descriptor


__all__ = ["CalibrationInputDescriptor", "fixed_fx_parameters", "fixed_lgm_parameters"]
