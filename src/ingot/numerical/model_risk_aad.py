"""Small, explicit AAD kernels for model risk and calibration adjoints.

This module deliberately sits below product pricing.  It differentiates a
fixed-CRN ordered LGM state experiment and projects a model-parameter
gradient through an already-resolved calibration system.  Raw calibration
quotes and calibrated parameters are different axes: the latter are inputs to
the model kernel, while the former enter only through the residual Jacobian.

The state experiment is useful for checking model and correlation risk before
it is connected to a product pricer.  It is not a replacement for the native
ORE transition kernel.  In particular, an invalid or rank-deficient
correlation matrix is rejected rather than salvaged or jittered.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np

from ingot.numerical.backend import NumericalBackend


_CONDITION_LIMIT = 1.0e12
_EIGEN_FLOOR = 1.0e-10


def _finite_tuple(values, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or not all(isfinite(value) for value in result):
        raise ValueError(f"{name} must be a non-empty finite sequence")
    return result


def _digest(*parts: object) -> str:
    digest = sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            array = np.ascontiguousarray(part, dtype=np.float64)
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        else:
            digest.update(repr(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class LgmModelRiskRequest:
    """Resolved, currency-agnostic inputs for an ordered fixed-CRN LGM test.

    ``alpha`` and ``kappa`` are model parameters, one row per factor and one
    value per model interval.  ``draws`` are the immutable native Brownian
    coordinates in ``[step, factor, path]`` order.  ``factor_order`` and
    ``path_ids`` are part of the contract, so a reordering cannot silently
    change the meaning of an AAD result.  ``factor_weights`` describe a small
    smooth linear bond-like exposure; callers should connect this kernel to a
    resolved product graph rather than put calibration quote conventions here.
    """

    model_times: tuple[float, ...]
    alpha: tuple[tuple[float, ...], ...]
    kappa: tuple[tuple[float, ...], ...]
    correlation: tuple[tuple[float, ...], ...]
    draws: object
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    factor_weights: tuple[float, ...]
    discount_factors: tuple[float, ...]
    profile_weights: tuple[float, ...]
    provenance: str = "resolved_model_risk"

    def __post_init__(self) -> None:
        times = _finite_tuple(self.model_times, "model times")
        if len(times) < 2 or times[0] != 0.0 or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("model times must start at zero and be strictly increasing")
        factors = tuple(str(key).strip() for key in self.factor_order)
        if not factors or len(factors) != len(set(factors)) or any(not key for key in factors):
            raise ValueError("factor order must contain unique non-empty keys")
        steps, dimension = len(times) - 1, len(factors)
        alpha = tuple(tuple(float(value) for value in row) for row in self.alpha)
        kappa = tuple(tuple(float(value) for value in row) for row in self.kappa)
        if (len(alpha) != dimension or len(kappa) != dimension
                or any(len(row) != steps for row in (*alpha, *kappa))
                or any(not isfinite(value) or value <= 0 for row in alpha for value in row)
                or any(not isfinite(value) or value < 0 for row in kappa for value in row)):
            raise ValueError("alpha/kappa must be finite [factor,interval] with alpha>0 and kappa>=0")
        corr = np.asarray(self.correlation, dtype=np.float64)
        if (corr.shape != (dimension, dimension) or not np.isfinite(corr).all()
                or not np.allclose(corr, corr.T, atol=1e-13, rtol=0)
                or not np.array_equal(np.diag(corr), np.ones(dimension))
                or np.linalg.eigvalsh(corr)[0] <= _EIGEN_FLOOR):
            raise ValueError("correlation must be finite, ordered, symmetric and strictly PSD")
        draws = np.asarray(self.draws, dtype=np.float64)
        paths = tuple(int(path) for path in self.path_ids)
        if (draws.shape[0:2] != (steps, dimension) or draws.ndim != 3
                or not draws.shape[2] or len(paths) != draws.shape[2]
                or len(set(paths)) != len(paths) or not np.isfinite(draws).all()):
            raise ValueError("draws must be finite [step,factor,path] with unique path ids")
        factors_w = _finite_tuple(self.factor_weights, "factor weights")
        discounts = _finite_tuple(self.discount_factors, "discount factors")
        profile = _finite_tuple(self.profile_weights, "profile weights")
        if (len(factors_w) != dimension or len(discounts) != len(times)
                or len(profile) != len(times) or any(value <= 0 for value in discounts)):
            raise ValueError("weights must match factor/time axes and discounts must be positive")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("model-risk provenance must be non-empty")
        draws = np.array(draws, dtype=np.float64, copy=True)
        draws.setflags(write=False)
        object.__setattr__(self, "model_times", times)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "kappa", kappa)
        object.__setattr__(self, "correlation", tuple(map(tuple, corr)))
        object.__setattr__(self, "draws", draws)
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "factor_weights", factors_w)
        object.__setattr__(self, "discount_factors", discounts)
        object.__setattr__(self, "profile_weights", profile)
        object.__setattr__(self, "provenance", self.provenance.strip())

    @property
    def crn_identity(self) -> str:
        """Identity of the ordered Brownian coordinates, not just their values."""
        return _digest(self.factor_order, self.path_ids, self.model_times, self.draws)


@dataclass(frozen=True, slots=True)
class LgmModelRiskAadResult:
    """Model-parameter and correlation derivatives for one fixed CRN."""

    objective: float
    profile: tuple[float, ...]
    alpha_gradient: tuple[tuple[float, ...], ...]
    kappa_gradient: tuple[tuple[float, ...], ...]
    correlation_keys: tuple[tuple[int, int], ...]
    correlation_gradient: tuple[float, ...]
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    crn_identity: str
    model_parameter_identity: str
    derivative_method: str = "pathwise"

    def __post_init__(self) -> None:
        values = (self.objective, *self.profile, *self.correlation_gradient,
                  *(x for row in self.alpha_gradient for x in row),
                  *(x for row in self.kappa_gradient for x in row))
        if (not all(isfinite(float(value)) for value in values)
                or self.derivative_method != "pathwise"
                or len(self.correlation_keys) != len(self.correlation_gradient)
                or len(self.path_ids) != len(set(self.path_ids))):
            raise ValueError("model-risk AAD result is non-finite or has invalid axis metadata")
        object.__setattr__(self, "factor_order", tuple(self.factor_order))
        object.__setattr__(self, "path_ids", tuple(self.path_ids))
        object.__setattr__(self, "profile", tuple(float(x) for x in self.profile))
        object.__setattr__(self, "objective", float(self.objective))


def _primitive(kappa, width, torch):
    """Stable integral of exp(-kappa*t), including the kappa=0 limit."""
    safe_kappa = torch.where(torch.abs(kappa) < 1.0e-8,
                             torch.ones_like(kappa), kappa)
    direct = -torch.expm1(-kappa * width) / safe_kappa
    series = width * (1.0 - 0.5 * kappa * width + (kappa * width) ** 2 / 6.0)
    return torch.where(torch.abs(kappa) < 1.0e-8, series, direct)


def _loading(times, kappa, torch):
    """Piecewise LGM H(t)=integral exp(-integral kappa), at grid times."""
    result = [torch.zeros((), dtype=kappa.dtype, device=kappa.device)]
    decay = torch.ones((), dtype=kappa.dtype, device=kappa.device)
    for i, width in enumerate(np.diff(times)):
        result.append(result[-1] + decay * _primitive(kappa[i], float(width), torch))
        decay = decay * torch.exp(-kappa[i] * float(width))
    return torch.stack(result)


def _ordered_correlation(values, dimension, torch):
    rows, cols = np.tril_indices(dimension, -1)
    lower = torch.zeros((dimension, dimension), dtype=values.dtype, device=values.device)
    if len(rows):
        lower = lower.index_put((torch.tensor(rows, device=values.device),
                                 torch.tensor(cols, device=values.device)), values)
    return torch.eye(dimension, dtype=values.dtype, device=values.device) + lower + lower.T


def _torch_objective(request: LgmModelRiskRequest, alpha, kappa, rho, torch):
    dimension, steps, paths = len(request.factor_order), len(request.model_times) - 1, len(request.path_ids)
    corr = _ordered_correlation(rho, dimension, torch)
    factor = torch.linalg.cholesky(corr)
    draws = torch.as_tensor(request.draws, dtype=torch.float64, device=alpha.device)
    state = torch.zeros((dimension, paths), dtype=torch.float64, device=alpha.device)
    states = [state]
    for step in range(steps):
        delta_zeta = alpha[:, step] * float(np.sqrt(request.model_times[step + 1] - request.model_times[step]))
        state = state + factor @ (delta_zeta[:, None] * draws[step])
        states.append(state)
    h = torch.stack([_loading(request.model_times, kappa[i], torch) for i in range(dimension)])
    weights = torch.as_tensor(request.factor_weights, dtype=torch.float64, device=alpha.device)
    discounts = torch.as_tensor(request.discount_factors, dtype=torch.float64, device=alpha.device)
    profile_weights = torch.as_tensor(request.profile_weights, dtype=torch.float64, device=alpha.device)
    profile = []
    for time, state_at_time in enumerate(states):
        mark = discounts[time] * torch.sum(weights * h[:, time] * state_at_time, dim=0)
        profile.append(torch.mean(mark))
    profile = torch.stack(profile)
    return torch.sum(profile_weights * profile), profile


def evaluate_lgm_model_risk(request: LgmModelRiskRequest) -> tuple[float, tuple[float, ...]]:
    """Independent NumPy forward evaluation used for non-AAD validation."""
    if not isinstance(request, LgmModelRiskRequest):
        raise TypeError("resolved LGM model-risk request required")
    corr = np.asarray(request.correlation, dtype=np.float64)
    factor = np.linalg.cholesky(corr)
    states = [np.zeros((len(request.factor_order), len(request.path_ids)))]
    for step, width in enumerate(np.diff(request.model_times)):
        scale = np.asarray(request.alpha, dtype=np.float64)[:, step] * np.sqrt(width)
        states.append(states[-1] + factor @ (scale[:, None] * request.draws[step]))
    h = np.asarray([_numpy_loading(request.model_times, row) for row in request.kappa])
    weights = np.asarray(request.factor_weights)
    discounts = np.asarray(request.discount_factors)
    profile = tuple(float(discounts[i] * np.mean(np.sum(weights * h[:, i, None] * states[i], axis=0)))
                    for i in range(len(states)))
    objective = float(np.dot(request.profile_weights, profile))
    return objective, profile


def _numpy_loading(times, kappa):
    values, decay = [0.0], 1.0
    for value, width in zip(kappa, np.diff(times), strict=True):
        integral = width if value == 0.0 else (1.0 - np.exp(-value * width)) / value
        values.append(values[-1] + decay * integral)
        decay *= np.exp(-value * width)
    return np.asarray(values)


def differentiate_lgm_model_risk(request: LgmModelRiskRequest, *, device: str = "cpu") -> LgmModelRiskAadResult:
    """Differentiate the fixed-CRN state experiment with CPU float64 Torch AAD."""
    if not isinstance(request, LgmModelRiskRequest):
        raise TypeError("resolved LGM model-risk request required")
    ops = NumericalBackend.torch(device)
    import torch

    alpha = ops.array(request.alpha, requires_grad=True)
    kappa = ops.array(request.kappa, requires_grad=True)
    rows, cols = np.tril_indices(len(request.factor_order), -1)
    rho_values = np.asarray([request.correlation[i][j] for i, j in zip(rows, cols, strict=True)], dtype=np.float64)
    rho = ops.array(rho_values, requires_grad=True)
    objective, profile = _torch_objective(request, alpha, kappa, rho, torch)
    gradients = torch.autograd.grad(objective, (alpha, kappa, rho))
    alpha_grad, kappa_grad, rho_grad = (np.asarray(ops.materialize(value), dtype=np.float64) for value in gradients)
    profile_values = tuple(float(x) for x in ops.materialize(profile))
    return LgmModelRiskAadResult(
        float(ops.materialize(objective)[0]), profile_values,
        tuple(tuple(float(x) for x in row) for row in alpha_grad),
        tuple(tuple(float(x) for x in row) for row in kappa_grad),
        tuple((int(i), int(j)) for i, j in zip(rows, cols, strict=True)),
        tuple(float(x) for x in rho_grad), request.factor_order, request.path_ids,
        request.crn_identity, _digest(request.alpha, request.kappa, request.correlation),
    )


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
    if (g.ndim != 1 or fz.ndim != 2 or fq.ndim != 2 or fz.shape[0] != fz.shape[1]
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
    adjoint = np.linalg.solve(r, q.T @ g)
    residual = float(np.max(np.abs(fz.T @ adjoint - g)))
    if residual > 1e-10 * max(1.0, float(np.max(np.abs(g)))):
        raise ValueError("calibration adjoint solve failed its residual gate")
    direct = np.zeros(fq.shape[1], dtype=np.float64) if direct_quote_gradient is None else np.asarray(direct_quote_gradient, dtype=np.float64)
    if direct.shape != (fq.shape[1],) or not np.isfinite(direct).all():
        raise ValueError("direct quote gradient must match the raw quote axis")
    quote = direct - fq.T @ adjoint
    return CalibrationQuoteAdjointResult(tuple(float(x) for x in quote), tuple(float(x) for x in adjoint),
                                          condition, residual, str(model_identity), str(quote_identity))


__all__ = ["CalibrationQuoteAdjointResult", "LgmModelRiskAadResult", "LgmModelRiskRequest",
           "differentiate_lgm_model_risk", "evaluate_lgm_model_risk", "project_calibration_quote_adjoint"]
