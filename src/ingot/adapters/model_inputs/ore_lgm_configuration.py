"""Resolve supported ORE LGM component values for any explicitly configured currency."""
from __future__ import annotations

from math import isfinite

from ingot.adapters.model_inputs.cross_asset import OreSimulationModelInput
from ingot.calibration.lgm.config import LgmCalibrationConfiguration


def resolve_lgm_configuration(
    model: OreSimulationModelInput, currency: str, model_day_counter: str,
) -> LgmCalibrationConfiguration:
    """Convert one selected ORE component to typed LGM calibration inputs.

    This parser is currency agnostic. Source profiles may impose narrower
    limits on grids, calibration baskets, and model axes at their entrypoint.
    """
    if not isinstance(model, OreSimulationModelInput):
        raise TypeError("resolved ORE simulation model input is required")
    code = currency.strip().upper()
    matches = [item for item in model.cross_asset.rate_models if item.currency == code]
    if len(matches) != 1:
        raise ValueError(f"ORE LGM configuration for {code!r} must be selected exactly once")
    component = matches[0]

    def require(path: str, expected: str) -> None:
        if component.value(path) != expected:
            raise ValueError(f"unsupported ORE LGM setting {path}; expected {expected}")

    def numbers(path: str) -> tuple[float, ...]:
        try:
            values = tuple(float(value.strip()) for value in component.value(path).split(","))
        except ValueError as exc:
            raise ValueError(f"invalid ORE LGM numeric list {path}") from exc
        if not values or not all(isfinite(value) for value in values):
            raise ValueError(f"invalid ORE LGM numeric list {path}")
        return values

    for path, expected in (
        ("CalibrationType", "Bootstrap"), ("Volatility/Calibrate", "Y"),
        ("Volatility/VolatilityType", "Hagan"), ("Volatility/ParamType", "Piecewise"),
        ("Reversion/Calibrate", "N"), ("Reversion/ReversionType", "HullWhite"),
        ("Reversion/ParamType", "Constant"),
        ("ParameterTransformation/ShiftHorizon", "0.0"),
        ("ParameterTransformation/Scaling", "1.0"),
    ):
        require(path, expected)
    mapping = component.value("FloatSpreadMapping", default="proRata")
    if mapping != "proRata" or component.value("Reversion/TimeGrid", default=""):
        raise ValueError("unsupported ORE LGM spread mapping or reversion grid")
    try:
        kappa = float(component.value("Reversion/InitialValue"))
    except ValueError as exc:
        raise ValueError("ORE LGM reversion initial value must be numeric") from exc
    expiries = tuple(part.strip() for part in component.value("CalibrationSwaptions/Expiries").split(","))
    terms = tuple(part.strip() for part in component.value("CalibrationSwaptions/Terms").split(","))
    strikes = tuple(part.strip() for part in component.value(
        "CalibrationSwaptions/Strikes", default="").split(",") if part.strip())
    return LgmCalibrationConfiguration(
        code, model_day_counter, kappa, mapping, numbers("Volatility/TimeGrid"),
        numbers("Volatility/InitialValue"), expiries, terms, strikes,
        model.source_sha256, component.qualifier, component.cloned_from)


__all__ = ["resolve_lgm_configuration"]
