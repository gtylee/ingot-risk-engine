"""Bind selected CCS FX volatility markets to the shared Gaussian FX fitter."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsCalibrationMarket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    CcsIrCalibrationInputs,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import _curve_view
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult
from ingot.calibration.minimal_setup.fx_fit import (
    FxCalibrationInput, FxOptionMarketTarget, GaussianFxCalibrationFit,
    fit_gaussian_fx_calibration,
)
from ingot.curve_views import ContinuousCurveView
from ingot.simulation import LGMParams


@dataclass(frozen=True, slots=True)
class CcsFxCalibrationBasket:
    """One source FX option basket and its selected curves/rate fits."""

    factor: str
    inputs: FxCalibrationInput
    domestic_currency: str
    foreign_currency: str
    domestic_curve_reference: str
    foreign_curve_reference: str
    volatility_foreign_curve_reference: str
    volatility_domestic_curve_reference: str
    domestic_curve: ContinuousCurveView
    foreign_curve: ContinuousCurveView
    domestic_params: LGMParams
    foreign_params: LGMParams
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        hashes = tuple(sorted(self.source_sha256))
        digests = dict(self.inputs.curve_digests)
        if (not self.factor.startswith("FX:")
                or len(self.inputs.targets) < 2
                or len(hashes) != len({name for name, _ in hashes})
                or hashes != tuple(sorted(self.inputs.source_hashes))
                or not self.volatility_foreign_curve_reference
                or not self.volatility_domestic_curve_reference
                or self.inputs.model_day_counter != self.domestic_curve.day_counter
                or self.domestic_curve.day_counter != self.foreign_curve.day_counter
                or digests.get("domestic") != source_curve_digest(self.domestic_curve)
                or digests.get("foreign") != source_curve_digest(self.foreign_curve)
                or self.domestic_params.model_reference_date != self.inputs.asof
                or self.foreign_params.model_reference_date != self.inputs.asof
                or self.domestic_params.model_day_counter != self.inputs.model_day_counter
                or self.foreign_params.model_day_counter != self.inputs.model_day_counter):
            raise ValueError("CCS FX calibration basket is incomplete or inconsistently source-bound")
        object.__setattr__(self, "source_sha256", hashes)


@dataclass(frozen=True, slots=True)
class CcsFxCalibrationInputs:
    baskets: Mapping[str, CcsFxCalibrationBasket]
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        baskets = dict(self.baskets)
        hashes = tuple(sorted(self.source_sha256))
        if (not baskets
                or any(key != basket.factor or basket.source_sha256 != hashes
                       for key, basket in baskets.items())):
            raise ValueError("CCS FX inputs require factor-keyed source baskets")
        object.__setattr__(self, "baskets", MappingProxyType(baskets))
        object.__setattr__(self, "source_sha256", hashes)


def _asof_ql(asof: date) -> ql.Date:
    return ql.Date(asof.day, asof.month, asof.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _fit_params(result: CalibrationResult, basket, factor: str) -> LGMParams:
    if (not isinstance(result, CalibrationResult) or not result.success
            or result.instruments != basket.instruments
            or result.source_curve_digest != basket.spec.source_curve_digest
            or result.model_reference_date != basket.spec.asof
            or result.model_day_counter != basket.spec.model_day_counter
            or result.kappa != basket.spec.kappa):
        raise ExposureCcsMarketError(f"selected IR fit is missing or differs from its basket: {factor}")
    return LGMParams(
        result.alpha_times, result.alpha_values, (), (result.kappa,),
        model_reference_date=result.model_reference_date,
        model_day_counter=result.model_day_counter,
        provenance=f"ccs-ir-fit:{result.calibration_digest}",
    )


def build_exposure_ccs_fx_calibration_inputs(
    *, market: ExposureCcsCalibrationMarket,
    source_files: Mapping[str, Path],
    ir_inputs: CcsIrCalibrationInputs,
    ir_results: Mapping[str, CalibrationResult],
    available_curves: Mapping[str, ql.YieldTermStructure] | None = None,
) -> CcsFxCalibrationInputs:
    """Resolve all configured FX targets from the selected CCS source market.

    FX quotes are the source ATM lognormal volatilities. Their domestic option
    premiums are computed with QuantLib Black using the selected FX spot and
    selected domestic/foreign discount curves. Sigma bounds remain a caller
    solver setting because the ORE input contains no sigma maximum. The
    optional supplemental objects must come from the same explicitly selected
    source market; they complete the calibration closure without changing the
    requested curve reference.
    """
    if not isinstance(ir_inputs, CcsIrCalibrationInputs):
        raise TypeError("source-bound CCS IR inputs are required for FX fitting")
    required = set(market.source_sha256)
    if not required <= set(source_files):
        raise ExposureCcsMarketError(
            f"CCS FX source bindings are incomplete: {sorted(required - set(source_files))}")
    bound_paths = {name: Path(source_files[name]) for name in required}
    market.assert_sources_unchanged(bound_paths)
    simulation_path = bound_paths.get("simulationFile")
    if simulation_path is None:
        raise ExposureCcsMarketError("CCS FX calibration requires the selected simulationFile")
    try:
        raw_simulation = simulation_path.read_bytes()
        model = (resolve_rates_fx_marginal(raw_simulation).model if market.rates_fx_marginal
                 else parse_ore_simulation_model(raw_simulation))
    except (OSError, ValueError) as exc:
        raise ExposureCcsMarketError(f"selected CCS simulation model is invalid: {exc}") from exc
    cross_asset = model.cross_asset
    simulation_hash = dict(market.source_sha256).get("simulationFile")
    if (model.source_sha256 != simulation_hash
            or market.requests.source_sha256 != simulation_hash
            or cross_asset.factor_order != market.requests.factor_order):
        raise ExposureCcsMarketError("CCS FX model axes differ from the selected source calibration requests")
    if (set(ir_inputs.baskets) != set(ir_results)
            or ir_inputs.source_sha256 != tuple(sorted(market.source_sha256.items()))):
        raise ExposureCcsMarketError("CCS FX rate fits do not cover this selected IR source market")

    fitted_params = {
        factor: _fit_params(result, ir_inputs.baskets[factor], factor)
        for factor, result in ir_results.items()
    }
    source_hashes = tuple(sorted(market.source_sha256.items()))
    curves = dict(market.curve_objects)
    curves.update({reference: curve for (role, reference), curve in market.role_curve_objects.items()
                   if role == "DiscountingCurves"})
    for reference, curve in (available_curves or {}).items():
        curves.setdefault(reference, curve)
    asof = market.requests.clock.asof
    baskets: dict[str, CcsFxCalibrationBasket] = {}
    with source_curve_ql_state(asof, at_par_coupons=True):
        for request in market.requests.requests:
            if request.family != "FX":
                continue
            orientation = request.fx_orientation
            if orientation is None:
                raise ExposureCcsMarketError(f"FX request lacks pair orientation: {request.factor}")
            domestic = request.source_configuration.domestic_currency
            foreign = request.currency
            if orientation.model_pair != f"{foreign}{domestic}":
                raise ExposureCcsMarketError(f"FX model pair differs from source config: {request.factor}")
            surface = market.fx_vol_surfaces.get(request.surface.object_reference)
            spot = market.fx_spots.get(orientation.source_spot_reference.object_reference)
            if (surface is None or spot is None
                    or surface.reference != request.surface.object_reference
                    or surface.pair != orientation.source_volatility_pair
                    or surface.spot_reference != spot.reference
                    or spot.pair != orientation.source_spot_pair
                    or not surface.quote_keys
                    or any("/RATE_LNVOL/" not in key for key in surface.quote_keys)):
                raise ExposureCcsMarketError(f"selected FX surface or spot differs from {request.factor}")
            if not set(surface.source_sha256) <= set(source_hashes):
                raise ExposureCcsMarketError(f"selected FX surface provenance differs for {request.factor}")
            curve_references = {item.object_key: item.object_reference
                                for item in request.discount_curves}
            if set(curve_references) != {domestic, foreign}:
                raise ExposureCcsMarketError(f"selected FX curve currencies differ for {request.factor}")
            domestic_reference = curve_references[domestic]
            foreign_reference = curve_references[foreign]
            missing_curves = tuple(
                reference for reference in (domestic_reference, foreign_reference)
                if reference not in curves
            )
            if missing_curves:
                details = tuple(
                    f"{reference}: {market.curve_blockers.get(reference, 'not selected or unavailable')}"
                    for reference in missing_curves
                )
                raise ExposureCcsMarketError(
                    f"selected FX discount curves are unavailable for {request.factor}: "
                    + "; ".join(details))
            domestic_curve = _curve_view(
                market.curve_for("DiscountingCurves", domestic_reference)
                or curves[domestic_reference], domestic_reference,
                source_hashes, role="discount")
            foreign_curve = _curve_view(
                market.curve_for("DiscountingCurves", foreign_reference)
                or curves[foreign_reference], foreign_reference,
                source_hashes, role="discount")
            domestic_factor, foreign_factor = f"IR:{domestic}", f"IR:{foreign}"
            if domestic_factor not in fitted_params or foreign_factor not in fitted_params:
                raise ExposureCcsMarketError(f"selected FX rate fit is missing for {request.factor}")
            domestic_params, foreign_params = fitted_params[domestic_factor], fitted_params[foreign_factor]
            if (domestic_curve.reference_date != asof or foreign_curve.reference_date != asof
                    or domestic_curve.day_counter != foreign_curve.day_counter
                    or domestic_params.model_day_counter != foreign_params.model_day_counter
                    or domestic_curve.day_counter != domestic_params.model_day_counter):
                raise ExposureCcsMarketError(f"selected FX curves and rate fits have different clocks: {request.factor}")
            model_factors = (domestic_factor, foreign_factor, request.factor)
            try:
                indices = tuple(cross_asset.factor_order.index(factor) for factor in model_factors)
            except ValueError as exc:
                raise ExposureCcsMarketError(f"selected FX correlation factors are missing: {request.factor}") from exc
            correlation = tuple(tuple(cross_asset.correlation[i][j] for j in indices)
                                for i in indices)
            targets = []
            requested_volatilities = market.target_surface_volatilities.get(request.factor)
            if (requested_volatilities is None
                    or len(requested_volatilities) != len(request.targets)
                    or any(target.strike_kind != "ATMF" for target in request.targets)):
                raise ExposureCcsMarketError(f"unsupported or incomplete selected FX target set: {request.factor}")
            model_spot = 1. / spot.value if orientation.invert_spot_to_model else spot.value
            for target, requested_volatility in zip(
                    request.targets, requested_volatilities, strict=True):
                # FxBsBuilder::optionExpiry in the pinned ORE source resolves
                # a configured period as `today + period`; it does not apply
                # the FX surface calendar's business-day adjustment. Preserve
                # that exact date for the helper expiry and sigma bucket.
                expiry_ql = _asof_ql(asof) + ql.Period(target.expiry.source)
                expiry = _date(expiry_ql)
                black_variance = float(surface.surface.blackVariance(expiry_ql, 0., True))
                source_volatility = float(surface.surface.blackVol(expiry_ql, 0., True))
                if (not isfinite(black_variance) or black_variance <= 0
                        or abs(sqrt(black_variance / surface.surface.dayCounter().yearFraction(
                            _asof_ql(asof), expiry_ql)) - source_volatility) > 1e-12
                        or abs(source_volatility - requested_volatility) > 1e-12):
                    raise ExposureCcsMarketError(
                        f"selected FX lognormal surface target differs for {request.factor}"
                        f"/{target.expiry.source}")
                forward = (model_spot * foreign_curve.discount_date(expiry)
                           / domestic_curve.discount_date(expiry))
                discount = domestic_curve.discount_date(expiry)
                premium = float(ql.blackFormula(
                    ql.Option.Call, forward, forward, sqrt(black_variance), discount))
                targets.append(FxOptionMarketTarget(
                    expiry, model_spot, forward, premium,
                    f"{surface.reference}:{target.ordinal}:{target.expiry.source}:ATMF",
                    forward, True))
            if len(targets) != len(request.targets):
                raise ExposureCcsMarketError(f"FX target count was reduced for {request.factor}")
            inputs = FxCalibrationInput(
                asof, domestic_params.model_day_counter, tuple(targets), correlation,
                source_hashes,
                (("domestic", source_curve_digest(domestic_curve)),
                 ("foreign", source_curve_digest(foreign_curve))),
            )
            baskets[request.factor] = CcsFxCalibrationBasket(
                request.factor, inputs, domestic, foreign,
                curve_references[domestic], curve_references[foreign],
                surface.foreign_curve_reference, surface.domestic_curve_reference,
                domestic_curve, foreign_curve, domestic_params, foreign_params,
                source_hashes,
            )
    return CcsFxCalibrationInputs(baskets, source_hashes)


def fit_exposure_ccs_fx_basket(
    basket: CcsFxCalibrationBasket, *, max_sigma: float,
    bracket_steps: int = 48,
) -> GaussianFxCalibrationFit:
    """Fit one selected CCS FX basket using the shared domestic-measure kernel."""
    if not isinstance(basket, CcsFxCalibrationBasket):
        raise TypeError("source-bound CCS FX calibration basket required")
    if not isfinite(max_sigma) or max_sigma <= 0:
        raise ValueError("an explicit positive FX sigma solver bound is required")
    return fit_gaussian_fx_calibration(
        basket.inputs, basket.domestic_params, basket.foreign_params,
        basket.domestic_curve, basket.foreign_curve,
        max_sigma=max_sigma, bracket_steps=bracket_steps,
    )


__all__ = [
    "CcsFxCalibrationBasket", "CcsFxCalibrationInputs",
    "build_exposure_ccs_fx_calibration_inputs", "fit_exposure_ccs_fx_basket",
]
