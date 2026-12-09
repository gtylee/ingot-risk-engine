"""Immutable reusable calibration-Jacobian snapshot (hybrid rebootstrap)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from hashlib import sha256
from math import isfinite

import numpy as np

from ingot.domain.risk_objective import RiskAxis
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.market.native_recipe_types import NativeCurveCalibration, NativeCurveRecipe
from ingot.market.quote_jacobian_source import (
    affected_curve_ids, bump_recipe_quote, dependency_closure, market_identity,
    resolved_axes, selected_market,
)
from ingot.risk_factors.types import RiskFactorKey

# Three ordered central bumps; no differentiation through QL. Snapshot
# acceptance is intentionally tighter than the ordinary helper residual gate.
FD_STEPS = (1e-5, 1e-6, 1e-7)
JAC_ABS_TOL = 2e-6
JAC_REL_TOL = 2e-5
CONDITION_LIMIT = 1e8
METHOD = "hybrid_aad_fd_rebootstrap"


@dataclass(frozen=True, slots=True)
class QuoteBumpReceipt:
    """Dated QL output and helper repricing evidence for one raw quote bump."""

    key: RiskFactorKey
    amount: float
    built_curves: tuple[DatedCurve, ...]
    calibrations: tuple[NativeCurveCalibration, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.key, RiskFactorKey) or self.key.kind != "CURVE_QUOTE"
                or not isfinite(self.amount) or self.amount == 0):
            raise ValueError("quote bump receipt requires one nonzero raw rate shift")
        object.__setattr__(self, "built_curves", tuple(self.built_curves))
        object.__setattr__(self, "calibrations", tuple(self.calibrations))


@dataclass(frozen=True, slots=True)
class CalibrationJacobian:
    """Source-bound dz/dq in physical continuous-zero / raw decimal-rate units.

    The rows include all calibrated node coordinates and any explicit dated
    dependency nodes; the latter have zero quote sensitivity. Columns are
    actual selected calibration-helper quotes. No pricing graph or mutable QL
    handles are retained. One snapshot can be reused by many trade plans.
    """

    source_market: MarketInputs
    requested_curve_ids: tuple[str, ...]
    built_curves: tuple[DatedCurve, ...]
    calibrations: tuple[NativeCurveCalibration, ...]
    bump_receipts: tuple[QuoteBumpReceipt, ...]
    steps: tuple[float, ...] = FD_STEPS
    method: str = field(default=METHOD, init=False)
    jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    coarse_jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    middle_jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    fine_jacobian: tuple[tuple[float, ...], ...] = field(init=False)
    max_bumped_residual: float = field(init=False)
    closure_curve_ids: tuple[str, ...] = field(init=False)
    node_axis: RiskAxis = field(init=False)
    quote_axis: RiskAxis = field(init=False)
    node_values: tuple[float, ...] = field(init=False)
    quote_values: tuple[float, ...] = field(init=False)
    quote_pillars: tuple[tuple[RiskFactorKey, date], ...] = field(init=False)
    curve_sources: tuple[tuple[str, str], ...] = field(init=False)
    source_identity: str = field(init=False)
    identity: str = field(init=False)
    condition_number: float = field(init=False)
    max_base_residual: float = field(init=False)
    max_refined_error: float = field(init=False)
    max_coarse_difference: float = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source_market, MarketInputs):
            raise TypeError("typed raw source market required")
        requested = tuple(self.requested_curve_ids)
        closure = dependency_closure(self.source_market, requested)
        raw = selected_market(self.source_market, closure)
        built = tuple(sorted(self.built_curves, key=lambda c: c.curve_id))
        calibrations = tuple(self.calibrations)
        (nodes, node_values, sources, quotes, quote_values, pillars, max_base) = resolved_axes(raw, built, calibrations)
        # Derive the matrices from immutable native receipts, never accept an
        # independently supplied matrix whose source or method is ambiguous.
        steps = tuple(self.steps)
        if steps != FD_STEPS:
            raise ValueError("quote Jacobian currently requires the verified three-step central grid")
        receipts = tuple(self.bump_receipts)
        expected = tuple((key,sign*h) for key in quotes.keys for h in steps for sign in (1,-1))
        if (any(not isinstance(r,QuoteBumpReceipt) for r in receipts)
                or tuple((r.key,r.amount) for r in receipts) != expected):
            raise ValueError("quote Jacobian requires one ordered native receipt per signed bump")
        matrices = [np.empty((len(nodes.keys),len(quotes.keys)),dtype=np.float64) for _ in steps]
        max_bumped = 0.0
        cursor = iter(receipts)
        base_by_id = {c.curve_id:c for c in built}
        for j,key in enumerate(quotes.keys):
            affected = affected_curve_ids(raw,key.qualifier)
            for k,h in enumerate(steps):
                vectors = []
                for sign in (1,-1):
                    receipt = next(cursor)
                    bumped_market = bump_recipe_quote(raw,key,sign*h)
                    b_nodes,b_values,_,b_quotes,b_qvalues,b_pillars,residual = resolved_axes(
                        bumped_market,receipt.built_curves,receipt.calibrations)
                    bumped = {c.curve_id:c for c in receipt.built_curves}
                    if any(bumped[c] != base_by_id[c] for c in closure if c not in affected):
                        raise ValueError("unaffected curve drifted during quote rebootstrap")
                    expected_quotes = tuple(v+sign*h if i==j else v for i,v in enumerate(quote_values))
                    if (b_nodes.identity != nodes.identity or b_quotes.identity != quotes.identity
                            or b_pillars != pillars or b_qvalues != expected_quotes):
                        raise ValueError("quote bump changed physical calibration axes or source coordinates")
                    max_bumped = max(max_bumped,residual)
                    vectors.append(np.asarray(b_values,dtype=np.float64))
                matrices[k][:,j] = (vectors[0]-vectors[1])/(2*h)
        coarse,middle,fine = matrices
        ratio_sq = (steps[0]/steps[1])**2
        actual = (ratio_sq*middle-coarse)/(ratio_sq-1.0)
        if any(not np.isfinite(matrix).all() for matrix in (*matrices,actual)):
            raise ValueError("calibration Jacobian requires finite physical node derivatives")
        for field_name,matrix in (("jacobian",actual),("coarse_jacobian",coarse),
                                  ("middle_jacobian",middle),("fine_jacobian",fine)):
            object.__setattr__(self,field_name,tuple(tuple(float(x) for x in row) for row in matrix))
        error = np.abs(actual-fine)
        tolerance = JAC_ABS_TOL+JAC_REL_TOL*np.maximum(np.abs(actual),np.abs(fine))
        if (np.any(error > tolerance)
                or np.any(np.abs(middle-fine) > tolerance)
                or np.any(np.abs(coarse-middle) > ratio_sq*tolerance)):
            raise ValueError("quote-to-node central differences fail refinement convergence")
        calibrated = {c.curve_id for c in raw.curves if isinstance(c, NativeCurveRecipe)}
        calibrated_rows = [i for i,k in enumerate(nodes.keys) if k.qualifier in calibrated]
        block = actual[calibrated_rows]
        if block.shape[0] != block.shape[1]:
            raise ValueError("calibration requires one physical node per actual market quote")
        condition = float(np.linalg.cond(block))
        if not isfinite(condition) or condition > CONDITION_LIMIT:
            raise ValueError("calibrated quote-to-node block is singular or ill-conditioned")
        for j,key in enumerate(quotes.keys):
            affected = affected_curve_ids(raw, key.qualifier)
            unaffected = [i for i,k in enumerate(nodes.keys) if k.qualifier not in affected]
            if any(np.any(matrix[unaffected,j] != 0.0) for matrix in (*matrices,actual)):
                raise ValueError("quote sensitivity escaped its declared dependency closure")
        values = {
            "requested_curve_ids": tuple(sorted(requested)), "closure_curve_ids": closure,
            "built_curves": built, "calibrations": calibrations, "bump_receipts": receipts,
            "max_bumped_residual": max_bumped,
            "node_axis": nodes, "quote_axis": quotes,
            "node_values": node_values, "quote_values": quote_values, "quote_pillars": pillars,
            "curve_sources": sources, "steps": steps,
            "source_identity": market_identity(self.source_market),
            "condition_number": condition, "max_base_residual": max_base,
            "max_refined_error": float(np.max(error)),
            "max_coarse_difference": float(np.max(np.abs(actual-coarse))),
        }
        for field_name,value in values.items():
            object.__setattr__(self, field_name, value)
        payload = (self.method, self.source_identity, closure, sources, nodes.identity,
                   quotes.identity, steps, self.jacobian, self.coarse_jacobian,
                   self.middle_jacobian, self.fine_jacobian, self.max_bumped_residual,
                   receipts)
        object.__setattr__(self, "identity", sha256(repr(payload).encode()).hexdigest())

    @property
    def dated_market(self) -> MarketInputs:
        """Freeze the selected closure; unrelated source inputs remain untouched."""
        built = {c.curve_id: c for c in self.built_curves}
        return replace(self.source_market, curves=tuple(built.get(c.curve_id,c) for c in self.source_market.curves))
