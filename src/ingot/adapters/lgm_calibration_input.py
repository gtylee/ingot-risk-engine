"""Explicit adapter from calibration results to simulation model parameters."""
from ingot.calibration.lgm.types import CalibrationResult
from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation import LGMParams, SimulationGrid


def to_lgm_params(result: CalibrationResult, *, simulation_curve: DateDiscountCurve, simulation_grid: SimulationGrid,
                  simulation_projection_curve: DateDiscountCurve | None = None) -> LGMParams:
    """Bind a successful fit to the exact model clock, dates, curve and quote set."""
    if not result.success: raise ValueError(f"cannot adapt failed LGM calibration: {result.status}")
    if not result.alpha_values or len(result.alpha_values)!=len(result.alpha_times)+1:
        raise ValueError("calibration result has invalid alpha parameterization")
    if simulation_grid.calendar_dates[0]!=result.model_reference_date: raise ValueError("simulation reference date is incompatible with calibration")
    if canonical_day_counter(simulation_grid.model_clock)!=result.model_day_counter: raise ValueError("simulation model day counter is incompatible with calibration")
    if simulation_curve.reference_date!=result.model_reference_date: raise ValueError("simulation source curve reference date is incompatible with calibration")
    if canonical_day_counter(simulation_curve.day_counter)!=result.model_day_counter: raise ValueError("simulation source curve day counter is incompatible with calibration")
    if source_curve_digest(simulation_curve)!=result.source_curve_digest: raise ValueError("simulation source curve digest is incompatible with calibration")
    if (simulation_projection_curve is None)!=(result.projection_curve_digest is None):
        raise ValueError("simulation projection curve presence is incompatible with calibration")
    if simulation_projection_curve is not None:
        if (simulation_projection_curve.reference_date!=result.model_reference_date
                or canonical_day_counter(simulation_projection_curve.day_counter)!=canonical_day_counter(simulation_curve.day_counter)
                or source_curve_digest(simulation_projection_curve)!=result.projection_curve_digest):
            raise ValueError("simulation projection curve digest or clock is incompatible with calibration")
    if any(inst.convention.model_day_count!=result.model_day_counter or inst.source_curve_digest!=result.source_curve_digest
           or inst.projection_curve_digest!=result.projection_curve_digest for inst in result.instruments):
        raise ValueError("calibration result instrument provenance is inconsistent")
    for inst in result.instruments:
        if (inst.asof!=result.model_reference_date
                or any(abs(simulation_curve.discount_date(d)-stored)>1e-13*max(1.,abs(stored))
                       for d,stored in zip(inst.curve_dates,inst.curve_discounts))):
            raise ValueError("calibration discount instrument data differs from live curve")
        if simulation_projection_curve is not None and any(
                abs(simulation_projection_curve.discount_date(d)-stored)>1e-13*max(1.,abs(stored))
                for d,stored in zip(inst.curve_dates,inst.projection_discounts)):
            raise ValueError("calibration projection instrument data differs from live curve")
    provenance=("calibrated-lgm:v1;"
                f"source_curve_sha256={result.source_curve_digest};"
                f"projection_curve_sha256={result.projection_curve_digest or 'single-curve'};"
                f"quote_sha256={result.quote_digest};"
                f"calibration_sha256={result.calibration_digest}")
    return LGMParams(alpha_times=result.alpha_times,alpha_values=result.alpha_values,kappa_times=(),
                     kappa_values=(result.kappa,),shift=0.0,scaling=1.0,
                     model_reference_date=result.model_reference_date,
                     model_day_counter=result.model_day_counter,provenance=provenance)
