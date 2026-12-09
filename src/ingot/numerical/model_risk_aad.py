"""Implicit model-calibration quote adjoint on explicit physical axes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import numpy as np

_CONDITION_LIMIT = 1.0e12

@dataclass(frozen=True, slots=True)
class CalibrationQuoteAdjointResult:
    """Quote gradient from a model gradient and explicit residual Jacobians."""

    quote_gradient: tuple[float, ...]
    adjoint: tuple[float, ...]
    condition_number: float
    solve_residual: float
    model_identity: str
    quote_identity: str
    derivative_method: str = "implicit"

    def __post_init__(self):
        if (not self.quote_gradient or not self.adjoint
                or not all(isfinite(x) for x in (*self.quote_gradient,*self.adjoint,
                                                 self.condition_number,self.solve_residual))
                or self.condition_number<1 or self.solve_residual<0
                or self.derivative_method!="implicit"):
            raise ValueError("calibration quote adjoint must contain finite verified results")


def project_calibration_quote_adjoint(
    model_gradient, calibrated_jacobian, residual_quote_jacobian, *,
    direct_quote_gradient=None, model_identity: str = "resolved_model",
    quote_identity: str = "raw_quotes",
) -> CalibrationQuoteAdjointResult:
    """Apply ``F_z dz + F_q dq = 0`` without conflating z and q.

    For ``V_z = model_gradient`` and direct quote derivative ``V_q`` this
    returns ``V_q - F_q.T @ lambda``, where ``F_z.T lambda = V_z``.  A
    square, well-conditioned calibrated system is required; singular and
    rank-changing calibrations fail closed instead of receiving a jittered
    pseudo-inverse or a finite-difference approximation.
    """
    g = np.asarray(model_gradient, dtype=np.float64)
    fz = np.asarray(calibrated_jacobian, dtype=np.float64)
    fq = np.asarray(residual_quote_jacobian, dtype=np.float64)
    if (g.ndim != 1 or not g.size or fz.ndim != 2 or fq.ndim != 2 or not fq.shape[1] or fz.shape[0] != fz.shape[1]
            or fz.shape[0] != g.size or fq.shape[0] != g.size
            or not np.isfinite(g).all() or not np.isfinite(fz).all() or not np.isfinite(fq).all()):
        raise ValueError("calibration adjoint axes must be finite and dimensionally aligned")
    condition = float(np.linalg.cond(fz))
    if not isfinite(condition) or condition > _CONDITION_LIMIT:
        raise ValueError("calibrated parameter Jacobian is singular or ill-conditioned")
    q, r = np.linalg.qr(fz.T)
    diagonal = np.diag(r)
    if np.any(np.abs(diagonal) <= np.finfo(float).eps * max(1.0, np.max(np.abs(r)))):
        raise ValueError("calibrated parameter Jacobian has a rank-changing pivot")
    with np.errstate(over="ignore",invalid="ignore"):
        adjoint = np.linalg.solve(r, q.T @ g)
        residual = float(np.max(np.abs(fz.T @ adjoint - g)))
    if not np.isfinite(adjoint).all() or not isfinite(residual) or residual > 1e-10 * max(1.0, float(np.max(np.abs(g)))):
        raise ValueError("calibration adjoint solve failed its residual gate")
    direct = np.zeros(fq.shape[1], dtype=np.float64) if direct_quote_gradient is None else np.asarray(direct_quote_gradient, dtype=np.float64)
    if direct.shape != (fq.shape[1],) or not np.isfinite(direct).all():
        raise ValueError("direct quote gradient must match the raw quote axis")
    with np.errstate(over="ignore",invalid="ignore"):
        quote = direct - fq.T @ adjoint
    if not np.isfinite(quote).all():
        raise ValueError("nonfinite projected raw calibration quote gradient")
    return CalibrationQuoteAdjointResult(tuple(float(x) for x in quote), tuple(float(x) for x in adjoint),
                                          condition, residual, str(model_identity), str(quote_identity))


__all__ = ["CalibrationQuoteAdjointResult", "project_calibration_quote_adjoint"]
