"""Calibrate LGM against resolved swaption targets and dated curve views."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.calibration.lgm import calibrate_lgm, price_swaption_diagnostics
from ingot.calibration.lgm.config import LgmCalibrationConfiguration
from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult, LGMCalibrationSpec, SwaptionInstrument
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class LgmCalibrationInput:
    """All source selection resolved before the numerical fit begins."""

    instruments: tuple[SwaptionInstrument, ...]
    model_configuration: LgmCalibrationConfiguration
    discount_curve: DateDiscountCurve
    projection_curve: DateDiscountCurve
    source_hashes: tuple[tuple[str, str], ...] = ()
    curve_binding: str = "caller-supplied typed curves; source construction not verified"

    def __post_init__(self) -> None:
        if not self.instruments:
            raise ValueError("a non-empty resolved calibration basket is required")
        if not isinstance(self.model_configuration, LgmCalibrationConfiguration):
            raise TypeError("an explicit resolved LgmCalibrationConfiguration is required")
        config = self.model_configuration
        currencies = {inst.convention.profile.currency for inst in self.instruments}
        asofs = {inst.asof for inst in self.instruments}
        if currencies != {config.currency} or len(asofs) != 1:
            raise ValueError("calibration instruments must match one resolved currency and asof")
        if len(config.calibration_expiries) != len(self.instruments):
            raise ValueError("resolved model basket dimensions differ from compiled instruments")
        if not isinstance(self.curve_binding, str) or not self.curve_binding.strip():
            raise ValueError("curve binding provenance must be explicit")
        if len({inst.quote.quote_id for inst in self.instruments}) != len(self.instruments):
            raise ValueError("calibration basket quote identifiers must be unique")
        discount_digest = source_curve_digest(self.discount_curve)
        projection_digest = source_curve_digest(self.projection_curve)
        if (self.discount_curve.reference_date != self.projection_curve.reference_date
                or self.discount_curve.reference_date != next(iter(asofs))
                or canonical_day_counter(self.discount_curve.day_counter) != config.model_day_counter
                or canonical_day_counter(self.projection_curve.day_counter) != config.model_day_counter):
            raise ValueError("resolved discount and projection curves must share the basket asof")
        for inst in self.instruments:
            if (inst.convention.model_day_count != config.model_day_counter
                    or inst.source_curve_digest != discount_digest
                    or inst.projection_curve_digest != projection_digest):
                raise ValueError("instrument clock or curve provenance differs from resolved inputs")
        names = [name for name, _ in self.source_hashes]
        if len(names) != len(set(names)):
            raise ValueError("calibration source hash names must be unique")
        if any(len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
               for _, digest in self.source_hashes):
            raise ValueError("calibration source provenance values must be SHA-256 digests")

    @property
    def asof(self) -> date:
        return self.instruments[0].asof


@dataclass(frozen=True, slots=True)
class LgmCalibrationFit:
    result: CalibrationResult
    parameters: LGMParams
    repricing_residuals: tuple[float, ...]
    source_hashes: tuple[tuple[str, str], ...]
    configured_alpha_times: tuple[float, ...]
    initial_alpha_values: tuple[float, ...]
    float_spread_mapping: str
    curve_binding: str
    pricing_scope: str = (
        "INGOT resolved conditional Gaussian payoff; source spread mapping is provenance only"
    )


def fit_lgm_basket(
    inputs: LgmCalibrationInput,
    *,
    max_alpha: float,
    quadrature_order: int = 32,
    bracket_steps: int = 32,
) -> LgmCalibrationFit:
    """Fit piecewise alpha to an already resolved, currency-configured basket."""
    if not isinstance(inputs, LgmCalibrationInput):
        raise TypeError("resolved LgmCalibrationInput required")
    if not isfinite(max_alpha) or max_alpha <= 0:
        raise ValueError("finite positive alpha solver bound required")
    if isinstance(bracket_steps, bool) or bracket_steps < 1:
        raise ValueError("positive bracket_steps required")
    if isinstance(quadrature_order, bool) or quadrature_order < 8:
        raise ValueError("quadrature_order must be at least eight")
    config = inputs.model_configuration
    discount_digest = source_curve_digest(inputs.discount_curve)
    projection_digest = source_curve_digest(inputs.projection_curve)
    spec = LGMCalibrationSpec(
        inputs.asof, config.kappa, config.model_day_counter, discount_digest,
        max_alpha=max_alpha, quadrature_order=quadrature_order,
        bracket_steps=bracket_steps, projection_curve_digest=projection_digest,
    )
    result = calibrate_lgm(
        inputs.instruments, spec, inputs.discount_curve,
        projection_curve=inputs.projection_curve,
    )
    if not result.success or result.status != "converged":
        raise ArithmeticError(f"LGM basket calibration failed: {result.status}")
    parameters = LGMParams(
        result.alpha_times, result.alpha_values, (), (result.kappa,),
        model_reference_date=result.model_reference_date,
        model_day_counter=result.model_day_counter,
        provenance=f"resolved-lgm-basket:{result.calibration_digest}",
    )
    residuals = tuple(
        price_swaption_diagnostics(
            instrument, result.model_reference_date, inputs.discount_curve,
            parameters, quadrature_order=quadrature_order,
            projection_curve=inputs.projection_curve,
        ).price - instrument.target_price
        for instrument in inputs.instruments
    )
    if not residuals or not all(isfinite(x) for x in residuals) or max(map(abs, residuals)) > 1e-8:
        raise ArithmeticError("independent LGM basket reprice exceeds 1e-8 unit price")
    return LgmCalibrationFit(
        result, parameters, residuals, inputs.source_hashes,
        config.configured_alpha_times, config.initial_alpha_values,
        config.float_spread_mapping, inputs.curve_binding,
    )


__all__ = ["LgmCalibrationFit", "LgmCalibrationInput", "fit_lgm_basket"]
