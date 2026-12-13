"""Resolve and fit source-selected ORE CCS interest-rate calibration baskets."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsCalibrationMarket,
)
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.model_inputs.calibration_request_types import FactorCalibrationRequest
from ingot.calibration.lgm.ore_exercise_boundary import OreExerciseBoundaryPolicy
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.calibration.lgm.swaption import normal_vol_from_price, source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult, LGMCalibrationSpec
from ingot.curve_views import ContinuousCurveView
from ingot.market_types import ResolvedMarketRole
from ingot.scenario_identity import canonical_day_counter
from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _curve_view, _instrument_for_target, _pydate, _target_curve_query_dates,
    _target_schedule,
    _select_swap_index_curve_group, _swap_index_discount_reference,
)


@dataclass(frozen=True, slots=True)
class CcsIrCalibrationBasket:
    """Source-bound helper basket ready for the shared LGM fitter."""

    request: FactorCalibrationRequest
    instruments: tuple
    discount_curve: ContinuousCurveView
    discount_curve_reference: str
    projection_curves: Mapping[str, ContinuousCurveView]
    projection_curve_references: tuple[str, ...]
    float_spread_mapping: str
    spec: LGMCalibrationSpec
    source_sha256: tuple[tuple[str, str], ...]
    discount_curve_role: str = "DiscountingCurves"
    ore_exercise_policy: OreExerciseBoundaryPolicy | None = None

    def __post_init__(self) -> None:
        instruments = tuple(self.instruments)
        projections = dict(self.projection_curves)
        references = tuple(self.projection_curve_references)
        if (self.request.family != "IR" or not instruments
                or len(instruments) != len(self.request.targets)
                or len(references) != len(instruments)
                or set(projections) != {item.projection_curve_digest for item in instruments}
                or not self.float_spread_mapping.strip()
                or self.discount_curve_reference == ""
                or self.discount_curve_role not in {"DiscountingCurves", "IndexForwardingCurves"}
                or self.spec.source_curve_digest != source_curve_digest(self.discount_curve)):
            raise ValueError("CCS IR calibration basket is incomplete or inconsistently bound")
        object.__setattr__(self, "instruments", instruments)
        object.__setattr__(self, "projection_curves", MappingProxyType(projections))
        object.__setattr__(self, "projection_curve_references", references)
        object.__setattr__(self, "float_spread_mapping", self.float_spread_mapping.strip())
        object.__setattr__(self, "source_sha256", tuple(self.source_sha256))


@dataclass(frozen=True, slots=True)
class CcsIrCalibrationInputs:
    baskets: Mapping[str, CcsIrCalibrationBasket]
    selected_role: str
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        baskets = dict(self.baskets)
        if not baskets or any(key != value.request.factor for key, value in baskets.items()):
            raise ValueError("CCS IR calibration inputs require factor-keyed baskets")
        object.__setattr__(self, "baskets", MappingProxyType(baskets))
        object.__setattr__(self, "source_sha256", tuple(self.source_sha256))

    @property
    def target_count(self) -> int:
        return sum(len(basket.instruments) for basket in self.baskets.values())


def build_exposure_ccs_ir_calibration_inputs(
    *, market: ExposureCcsCalibrationMarket,
    role: ResolvedMarketRole,
    source_files: Mapping[str, Path],
    quadrature_order: int = 32,
    bracket_steps: int = 64,
    ore_bootstrap_tolerance: float | None = None,
) -> CcsIrCalibrationInputs:
    """Bind all selected source IR targets to ORE swap-index curve roles."""
    if role.role != "lgmcalibration":
        raise ExposureCcsMarketError("CCS IR calibration requires the selected lgmcalibration role")
    if quadrature_order < 32 or bracket_steps < 8:
        raise ValueError("LGM fit requires quadrature_order >= 32 and bracket_steps >= 8")
    required_sources = set(market.source_sha256)
    if not required_sources <= set(source_files):
        raise ExposureCcsMarketError(
            f"CCS IR source bindings are incomplete: {sorted(required_sources - set(source_files))}")
    bound_paths = {name: Path(source_files[name]) for name in required_sources}
    market.assert_sources_unchanged(bound_paths)
    convention_path = bound_paths.get("conventionsFile")
    market_path = bound_paths.get("marketConfigFile")
    if convention_path is None or market_path is None:
        raise ExposureCcsMarketError(
            "CCS IR calibration requires selected conventionsFile and marketConfigFile sources")
    try:
        conventions_root = ET.fromstring(convention_path.read_bytes())
        market_root = ET.fromstring(market_path.read_bytes())
    except (OSError, ET.ParseError) as exc:
        raise ExposureCcsMarketError("selected CCS calibration convention files are invalid") from exc
    index_mapping = role.objects.get("IndexForwardingCurves")
    if index_mapping is None:
        raise ExposureCcsMarketError("selected CCS lgmcalibration role lacks index forwarding curves")
    swap_index_group = _select_swap_index_curve_group(market_root, role)
    source_hashes = tuple(sorted(market.source_sha256.items()))
    baskets = {}
    with source_curve_ql_state(market.requests.clock.asof, at_par_coupons=True):
        for request in market.requests.requests:
            if request.family != "IR":
                continue
            surface = market.swaption_surfaces.get(request.surface.object_reference)
            if surface is None:
                raise ExposureCcsMarketError(f"selected CCS swaption surface is missing for {request.factor}")
            long_discount_index = _swap_index_discount_reference(
                surface.swap_index_base, swap_index_group, role)
            # ORE's SwapIndexCurves/Discounting child names an Index, whose
            # selected market object is resolved through IndexForwardingCurves.
            # It is independent of the CAM currency discount curve (and can
            # therefore receive a different XVA INDEX_CURVE scenario).
            discount_curve = market.curve_for("IndexForwardingCurves", long_discount_index)
            if discount_curve is None:
                raise ExposureCcsMarketError(
                    f"selected ORE swap-index discount curve is unavailable for {request.factor}: "
                    f"{long_discount_index}")
            target_values = market.target_surface_volatilities.get(request.factor)
            if target_values is None or len(target_values) != len(request.targets):
                raise ExposureCcsMarketError(f"selected CCS surface values are incomplete for {request.factor}")

            # Resolve target schedules before freezing curve views. QuantLib's
            # source curves can end just before the last adjusted/index date;
            # the mapper needs that exact requested horizon to preserve the
            # source curve's configured extrapolation policy.
            resolved_targets = []
            discount_query_dates = []
            projection_query_dates = {}
            projection_objects = {}
            for target, value in zip(request.targets, target_values, strict=True):
                schedule = _target_schedule(
                    request, target, surface, conventions_root,
                    market.requests.clock.asof,
                )
                projection_reference = index_mapping.values.get(schedule.index_name)
                if not projection_reference:
                    raise ExposureCcsMarketError(
                        f"selected ORE projection index {schedule.index_name!r} has no role curve")
                projection_qcurve = market.curve_for("IndexForwardingCurves", projection_reference)
                if projection_qcurve is None:
                    raise ExposureCcsMarketError(
                        f"selected ORE projection curve is unavailable for {request.factor}: "
                        f"{projection_reference}")
                target_dates = _target_curve_query_dates(schedule)
                discount_query_dates.extend(target_dates)
                projection_query_dates.setdefault(projection_reference, []).extend(target_dates)
                projection_objects[projection_reference] = projection_qcurve
                resolved_targets.append((target, value, schedule, projection_reference,
                                         target_dates))

            discount_through_date = max(
                _pydate(discount_curve.maxDate()), max(discount_query_dates))
            discount_view = _curve_view(
                discount_curve, long_discount_index, source_hashes,
                role="discount", through_date=discount_through_date)
            projections_by_reference = {
                reference: _curve_view(
                    projection_objects[reference], reference, source_hashes,
                    role="projection",
                    through_date=max(_pydate(projection_objects[reference].maxDate()),
                                     max(dates)),
                )
                for reference, dates in projection_query_dates.items()
            }

            instruments, projection_references, projections = [], [], {}
            for target, value, schedule, projection_reference, target_dates in resolved_targets:
                projection_view = projections_by_reference[projection_reference]
                instrument, bound_reference = _instrument_for_target(
                    request, target, surface, value, discount_view, projection_view,
                    projection_reference, conventions_root,
                    market.requests.clock.asof,
                    resolved_schedule=schedule,
                )
                if not set(instrument.curve_dates) <= {
                        market.requests.clock.asof, *target_dates}:
                    raise ExposureCcsMarketError(
                        f"selected swaption instrument schedule differs from its curve closure: "
                        f"{request.factor}/{target.ordinal}")
                if abs(instrument.expiry_time - discount_view.time_from_date(instrument.quote.expiry)) > 1e-12:
                    raise ExposureCcsMarketError("ORE LGM calibration knot differs from discount-curve timeFromReference")
                instruments.append(instrument)
                projection_references.append(bound_reference)
                projections[instrument.projection_curve_digest] = projection_view
            model = request.source_configuration
            exercise_policy = None
            try:
                if model.value("Volatility/Calibrate").strip().upper() != "Y":
                    raise ValueError("volatility parameter is not selected for calibration")
                if model.value("Reversion/Calibrate").strip().upper() != "N":
                    raise ValueError("simultaneous reversion calibration is unsupported")
                if model.value("Reversion/ParamType").strip().casefold() != "constant":
                    raise ValueError("nonconstant source LGM reversion is unsupported")
                kappa = float(model.value("Reversion/InitialValue"))
                if ore_bootstrap_tolerance is not None:
                    # The request already resolved the complete currency/default
                    # LGM block and validated its mandatory initial values.
                    # LgmBuilder initializes every bootstrap segment from the
                    # first value, irrespective of the configured time grid.
                    volatility = next(parameter for parameter in request.parameters
                                      if parameter.name == "Volatility")
                    exercise_policy = OreExerciseBoundaryPolicy(
                        initial_alpha=volatility.initial_values[0],
                        bootstrap_tolerance=ore_bootstrap_tolerance,
                    )
                transform_shift = float(model.value("ParameterTransformation/ShiftHorizon", default="0.0"))
                transform_scale = float(model.value("ParameterTransformation/Scaling", default="1.0"))
                if (not isfinite(transform_shift) or transform_shift < 0.0
                        or not isfinite(transform_scale) or transform_scale <= 0.0):
                    raise ValueError("source LGM parameter transformation is invalid")
                # Pinned ORE's LgmBuilder applies H* = s H - H(T) and
                # alpha* = alpha/s (where T is ShiftHorizon). Bond loadings
                # therefore scale by s while their state variance scales by
                # 1/s**2; the shift is a common state-coordinate origin.
                # These transformations preserve the swaption prices used by
                # this bootstrap, whose bond loadings are relative H values.
                # Keep the raw settings in source provenance; no fitted
                # parameter correction is required.
            except (KeyError, ValueError) as exc:
                raise ExposureCcsMarketError(f"unsupported source LGM parameterization for {request.factor}: {exc}") from exc
            spec = LGMCalibrationSpec(
                market.requests.clock.asof, kappa, discount_view.day_counter,
                source_curve_digest(discount_view), quadrature_order=quadrature_order,
                bracket_steps=bracket_steps,
            )
            baskets[request.factor] = CcsIrCalibrationBasket(
                request, tuple(instruments), discount_view, long_discount_index,
                projections, tuple(projection_references),
                model.value("FloatSpreadMapping", default="proRata"),
                spec, source_hashes, discount_curve_role="IndexForwardingCurves",
                ore_exercise_policy=exercise_policy,
            )
    return CcsIrCalibrationInputs(baskets, role.role, source_hashes)


def fit_exposure_ccs_ir_basket(basket: CcsIrCalibrationBasket) -> CalibrationResult:
    """Fit one source-bound CCS IR basket with the shared LGM calibrator."""
    if not isinstance(basket, CcsIrCalibrationBasket):
        raise TypeError("source-bound CCS IR calibration basket required")
    if basket.float_spread_mapping.casefold() == "prorata":
        fitted = fit_pro_rata_lgm(
            basket.instruments, basket.discount_curve,
            model_clock=basket.spec.model_day_counter, kappa=basket.spec.kappa,
            max_alpha=basket.spec.max_alpha, bracket_steps=basket.spec.bracket_steps,
            projection_curves=basket.projection_curves,
            float_spread_mapping=basket.float_spread_mapping,
            ore_exercise_policy=basket.ore_exercise_policy,
        )
        instruments = tuple(basket.instruments)
        price_residuals = tuple(fitted.price_residuals)
        implied_vol_residuals = tuple(
            normal_vol_from_price(
                price, inst.forward, inst.quote.strike, inst.quote_expiry_time,
                inst.annuity, inst.quote.payer,
            ) - inst.quote.normal_volatility
            if inst.quote.normal_volatility > 0.0 and inst.quote_expiry_time > 0.0
            else None
            for inst, price in zip(instruments, fitted.model_prices, strict=True)
        )
        quote_payload = tuple(
            (inst.quote, inst.convention, inst.schedule, inst.floating_schedule,
             inst.source_curve_digest, inst.projection_curve_digest)
            for inst in instruments
        )
        quote_digest = sha256(repr(quote_payload).encode("utf-8")).hexdigest()
        projection_digests = tuple(sorted(basket.projection_curves))
        calibration_payload = (
            basket.spec, basket.float_spread_mapping, quote_digest,
            fitted.alpha_times, fitted.alpha_values, fitted.model_prices,
            price_residuals, projection_digests,
        )
        exercise_note = ""
        if basket.ore_exercise_policy is not None:
            exercise_note = "; exercise boundary=ORE QuantLib Brent/Bisection"
            calibration_payload += (basket.ore_exercise_policy, exercise_note)
        calibration_digest = sha256(repr(calibration_payload).encode("utf-8")).hexdigest()
        price_ok = all(
            abs(residual) <= basket.spec.price_atol + basket.spec.price_rtol * abs(inst.target_price)
            for inst, residual in zip(instruments, price_residuals, strict=True)
        )
        vol_ok = all(
            residual is None or abs(residual) <= basket.spec.implied_vol_tolerance
            for residual in implied_vol_residuals
        )
        failures = []
        if not price_ok:
            failures.append("price residual tolerance exceeded")
        if not vol_ok:
            failures.append("implied normal volatility residual exceeded")
        success = not failures
        status = "converged" if success else "; ".join(failures)
        result = CalibrationResult(
            fitted.alpha_times, fitted.alpha_values, basket.spec.kappa,
            basket.spec.asof, basket.spec.model_day_counter,
            basket.spec.source_curve_digest, quote_digest, calibration_digest,
            instruments, fitted.model_prices, price_residuals,
            implied_vol_residuals, (0.0,) * len(instruments),
            (0.0,) * len(instruments), success, status,
            (f"INGOT analytic proRata LGM objective; source FloatSpreadMapping="
             f"{basket.float_spread_mapping}; source_curve_sha256="
             f"{basket.spec.source_curve_digest}; projection_curve_sha256="
             f"{','.join(projection_digests)}; calibration_sha256={calibration_digest}{exercise_note}"),
            projection_curve_digests=projection_digests,
        )
    else:
        raise ExposureCcsMarketError(
            f"unsupported source FloatSpreadMapping {basket.float_spread_mapping!r}; "
            "only the source-configured proRata objective is implemented")
    if not result.success:
        raise ArithmeticError(f"CCS IR fit failed for {basket.request.factor}: {result.status}")
    return result


__all__ = [
    "CcsIrCalibrationBasket", "CcsIrCalibrationInputs",
    "build_exposure_ccs_ir_calibration_inputs", "fit_exposure_ccs_ir_basket",
]
