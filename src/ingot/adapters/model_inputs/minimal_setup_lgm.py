"""Assemble source-resolved MinimalSetup inputs for generic LGM calibration."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, resolve_minimal_setup_lgm_calibration,
    resolve_minimal_setup_run_model_context,
)
from ingot.adapters.model_inputs.minimal_setup_quotes import (
    MinimalSetupResolvedSwaptionBasket,
    resolve_minimal_setup_eur_swaption_basket,
)
from ingot.calibration.lgm.swaption import DateDiscountCurve
from ingot.calibration.minimal_setup.lgm_fit import LgmCalibrationInput


def resolve_minimal_setup_eur_lgm_input(
    source_input: str | Path,
    discount_curve: DateDiscountCurve,
    projection_curve: DateDiscountCurve,
    *, model_context: MinimalSetupRunModelContext | None = None,
) -> tuple[LgmCalibrationInput, MinimalSetupResolvedSwaptionBasket]:
    """Resolve EUR quotes and LGM config, then return a source-free fit input."""
    context = (resolve_minimal_setup_run_model_context(source_input)
               if model_context is None else model_context)
    context.validate_source_input(source_input)
    source_basket = resolve_minimal_setup_eur_swaption_basket(
        source_input, discount_curve, projection_curve, model_context=context,
    )
    model_config = resolve_minimal_setup_lgm_calibration(
        source_input, "EUR", source_basket.instruments[0].convention.model_day_count,
        model_context=context,
    )
    actual_hashes = dict(source_basket.source_hashes)
    if actual_hashes.get("simulation.xml") != model_config.source_simulation_sha256:
        raise ValueError("quote and LGM model settings came from different simulation sources")
    if source_basket.requested_tenors != tuple(zip(
        model_config.calibration_expiries, model_config.calibration_terms, strict=True,
    )):
        raise ValueError("source quote and LGM calibration baskets differ")
    return LgmCalibrationInput(
        source_basket.instruments, model_config, discount_curve, projection_curve,
        source_basket.source_hashes, source_basket.curve_binding,
    ), source_basket


__all__ = ["resolve_minimal_setup_eur_lgm_input"]
