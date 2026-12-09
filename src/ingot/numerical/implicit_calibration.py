"""Implicit calibration adjoint: one reusable QR factorization, no inverse."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite

import numpy as np

from ingot.market.calibration_residual_plan import CalibrationResidualPlan
from ingot.market.quote_jacobian_contracts import CONDITION_LIMIT
from ingot.market.quote_jacobian_source import RESIDUAL_LIMIT
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.calibration_residuals import SwapParResidual
from ingot.numerical.tensor_contracts import BackendIdentity

IMPLICIT_METHOD = "implicit_calibration_adjoint"
SOLVE_REL_TOL = 1e-12


def _immutable(matrix):
    return tuple(tuple(float(x) for x in row) for row in matrix)


@dataclass(frozen=True, slots=True)
class ImplicitCalibrationAdjoint:
    """Torch residual derivative and CPU QR of the calibrated Jacobian transpose.

    Full F_z includes explicit dated nodes, but only recipe-built x coordinates
    vary under the raw rate quote calibration. F_q is exactly -I: each quote
    enters additively as its own target, and geometry is frozen.
    """

    plan: CalibrationResidualPlan
    device: str = "cpu"
    backend_identity: BackendIdentity = field(init=False)
    full_residual_jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    calibrated_jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    qr_q: tuple[tuple[float, ...], ...] = field(init=False, repr=False)
    qr_r: tuple[tuple[float, ...], ...] = field(init=False, repr=False)
    max_base_residual: float = field(init=False)
    condition_number: float = field(init=False)
    max_factorization_residual: float = field(init=False)
    identity: str = field(init=False)
    method: str = field(default=IMPLICIT_METHOD, init=False)

    def __post_init__(self):
        if not isinstance(self.plan, CalibrationResidualPlan):
            raise TypeError("typed resolved calibration residual plan required")
        ops = NumericalBackend.torch(self.device)
        # Lazy Torch import; ordinary INGOT and NumPy residual plans remain optional.
        import torch

        z = ops.array(self.plan.node_values, requires_grad=True)
        q = ops.array(self.plan.quote_values)
        residual = self.plan.residuals(backend=ops, zero_rates=z, quote_rates=q)
        values = np.asarray(ops.materialize(residual), dtype=np.float64)
        reference = np.asarray(self.plan.residuals(backend=NumericalBackend.numpy()), dtype=np.float64)
        max_residual = float(max(np.max(np.abs(values)), np.max(np.abs(reference))))
        if max_residual > RESIDUAL_LIMIT or np.max(np.abs(values-reference)) > RESIDUAL_LIMIT:
            raise ValueError("resolved residuals do not reprice the existing QL primal quotes")
        # One graph; calculate each row w.r.t. the same full physical vector.
        full = []
        for i in range(len(self.plan.quote_axis.keys)):
            derivative, = torch.autograd.grad(residual[i], z, retain_graph=i+1<len(self.plan.quote_axis.keys))
            full.append(ops.materialize(derivative))
        full = np.asarray(full, dtype=np.float64)
        if (full.shape != (len(self.plan.quote_axis.keys), len(self.plan.node_axis.keys))
                or not np.isfinite(full).all()):
            raise ValueError("implicit residual Jacobian differs from physical quote/node axes")
        for i, row in enumerate(self.plan.residual_rows):
            affected = {row.key.qualifier}
            if isinstance(row, SwapParResidual):
                affected.add(row.discount_curve_id)
            inactive = [j for j,key in enumerate(self.plan.node_axis.keys) if key.qualifier not in affected]
            if np.any(full[i,inactive] != 0.0):
                raise ValueError("residual derivative escaped its actual helper curve roles")
        fx = full[:, self.plan.calibrated_positions]
        if fx.shape[0] != fx.shape[1]:
            raise ValueError("implicit calibrated residual system must be square")
        condition = float(np.linalg.cond(fx))
        if not isfinite(condition) or condition > CONDITION_LIMIT:
            raise ValueError("implicit calibrated residual system is singular or ill-conditioned")
        orthogonal, triangular = np.linalg.qr(fx.T)
        factor_error = float(np.max(np.abs(orthogonal @ triangular - fx.T)))
        if (factor_error > SOLVE_REL_TOL * max(1.0, float(np.max(np.abs(fx))))
                or np.max(np.abs(orthogonal.T @ orthogonal - np.eye(len(fx)))) > SOLVE_REL_TOL
                or np.any(np.diag(triangular) == 0)):
            raise ValueError("implicit QR factorization failed its reconstruction gate")
        for name,value in {
            "backend_identity": ops.identity, "full_residual_jacobian": _immutable(full),
            "calibrated_jacobian": _immutable(fx), "qr_q": _immutable(orthogonal),
            "qr_r": _immutable(triangular), "max_base_residual": max_residual,
            "condition_number": condition, "max_factorization_residual": factor_error,
        }.items():
            object.__setattr__(self,name,value)
        payload = (self.method, self.plan.identity, ops.identity, self.full_residual_jacobian,
                   self.calibrated_jacobian, self.qr_q, self.qr_r)
        object.__setattr__(self,"identity",sha256(repr(payload).encode()).hexdigest())

    def solve(self, full_node_gradient: np.ndarray) -> tuple[tuple[float, ...], float]:
        """Solve F_x^T lambda=g_x; dV/dq=lambda since V_q=0 and F_q=-I."""
        g = np.asarray(full_node_gradient,dtype=np.float64)
        if g.shape != (len(self.plan.node_axis.keys),) or not np.isfinite(g).all():
            raise ValueError("full node gradient must align with calibrated physical market")
        g = g[list(self.plan.calibrated_positions)]
        q,r = np.asarray(self.qr_q),np.asarray(self.qr_r)
        rhs = q.T @ g
        result = np.empty_like(rhs)
        # Triangular substitution reuses the factorization rather than doing
        # an O(n^3) factorization (or forming an inverse) for every trade.
        for i in range(len(rhs)-1,-1,-1):
            result[i] = (rhs[i] - r[i,i+1:] @ result[i+1:]) / r[i,i]
        residual = float(np.max(np.abs(np.asarray(self.calibrated_jacobian).T @ result - g)))
        scaled = residual / max(1.0, float(np.max(np.abs(g))))
        if not np.isfinite(result).all() or not isfinite(scaled) or scaled > SOLVE_REL_TOL:
            raise ValueError("implicit adjoint triangular solve failed residual gate")
        return tuple(float(x) for x in result), scaled
