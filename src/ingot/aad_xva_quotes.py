"""Implicit raw-quote AAD for fixed-CRN stochastic LGM XVA.

The stochastic graphs in :mod:`ingot.aad_lgm` and
:mod:`ingot.aad_lgm_sparse_aad` differentiate with respect to the physical
zero-node/spot axis.  This module is the deliberately small bridge from that
axis to raw calibration quotes.  The bridge does not differentiate through a
mutable QuantLib handle: the calibrated residual system is differentiated
once, factorised once, and each NPV/CVA/DVA gradient is projected through its
validated implicit adjoint.

FX spot factors are retained as physical, oriented ``BASE/QUOTE`` factors.
They are not silently converted into curve quotes.  A quote result therefore
contains both the original physical gradients and the quote-unit gradients;
this makes an omitted or unsupported FX risk factor visible to callers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from ingot.aad_lgm import LgmXvaAadResult, PreparedLgmXva, differentiate_lgm_xva, prepare_lgm_xva
from ingot.aad_lgm_cross_currency_plan import PreparedCrossCurrencyLgm
from ingot.aad_lgm_sparse_aad import differentiate_sparse_lgm_xva
from ingot.aad_lgm_sparse_plan import PreparedSparseLgmForward
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.market.quote_jacobian_source import market_identity
from ingot.numerical.implicit_calibration import IMPLICIT_METHOD, SOLVE_REL_TOL, ImplicitCalibrationAdjoint
from ingot.numerical.tensor_contracts import GradientResult
from ingot.scenario_identity import ScenarioIdentity


_PLAN_TYPES = (PreparedLgmXva, PreparedSparseLgmForward, PreparedCrossCurrencyLgm)


@dataclass(frozen=True, slots=True)
class LgmXvaQuoteAadResult:
    """Result of projecting fixed-CRN stochastic gradients into quote units.

    ``*_quote_values`` are derivatives per one decimal-rate quote unit.  The
    ``*_delta_per_bp`` properties multiply them by ``1e-4``.  The three
    ``*_gradient`` fields retain the physical graph result, including an
    oriented FX spot axis where the plan has one.  Consequently a caller can
    see exactly which physical factors were not represented by a calibration
    quote bridge instead of accidentally treating them as curve risk.
    """

    plan_identity: str
    scenario_identity: ScenarioIdentity
    npv: float
    cva: float
    dva: float
    npv_gradient: GradientResult
    cva_gradient: GradientResult
    dva_gradient: GradientResult
    quote_axis: RiskAxis
    npv_quote_values: tuple[float, ...]
    cva_quote_values: tuple[float, ...]
    dva_quote_values: tuple[float, ...]
    solve_residuals: tuple[tuple[float, ...], ...]
    calibration_node_keys: tuple = ()

    def __post_init__(self):
        values = (self.npv_gradient, self.cva_gradient, self.dva_gradient)
        if (not isinstance(self.plan_identity, str) or len(self.plan_identity) != 64
                or any(c not in "0123456789abcdef" for c in self.plan_identity)
                or not isinstance(self.scenario_identity, ScenarioIdentity)
                or any(not isinstance(x, GradientResult) for x in values)
                or any(g.axis != values[0].axis or g.backend != values[0].backend for g in values)
                or tuple(g.objective.name for g in values) != ("lgm_initial_npv", "lgm_cva", "lgm_dva")
                or any(g.objective.measure != "LGM" or g.objective.market_treatment != "frozen_market"
                       for g in values)
                or not isinstance(self.quote_axis, RiskAxis)
                or any(d.key.kind != "CURVE_QUOTE" for d in self.quote_axis.definitions)
                or any(not isfinite(float(x)) for x in (self.npv, self.cva, self.dva))
                or any(not isfinite(float(x))
                       for xs in (self.npv_quote_values, self.cva_quote_values, self.dva_quote_values)
                       for x in xs)):
            raise ValueError("verified stochastic LGM and quote identities are required")
        quote_values = tuple(tuple(float(x) for x in xs)
                             for xs in (self.npv_quote_values, self.cva_quote_values, self.dva_quote_values))
        if any(len(xs) != len(self.quote_axis.definitions) for xs in quote_values):
            raise ValueError("quote gradients must match the exact ordered calibration quote axis")
        residuals = tuple(tuple(float(x) for x in row) for row in self.solve_residuals)
        if (len(residuals) != 3
                or any(not isfinite(x) or x < 0 or x > SOLVE_REL_TOL for row in residuals for x in row)):
            raise ValueError("implicit quote solves must pass their residual gate")
        node_keys = tuple(self.calibration_node_keys)
        if not node_keys:
            # Direct construction remains useful for reports: all zero-rate
            # factors are the conventional implicit-calibration coverage;
            # oriented spot factors remain visibly unmapped.
            node_keys = tuple(k for k in self.npv_gradient.axis.keys if k.kind == "ZERO_RATE")
        if (len(node_keys) != len(set(node_keys))
                or any(k not in self.npv_gradient.axis.keys for k in node_keys)):
            raise ValueError("calibration node coverage must be a unique subset of the physical axis")
        object.__setattr__(self, "npv", float(self.npv))
        object.__setattr__(self, "cva", float(self.cva))
        object.__setattr__(self, "dva", float(self.dva))
        object.__setattr__(self, "npv_quote_values", quote_values[0])
        object.__setattr__(self, "cva_quote_values", quote_values[1])
        object.__setattr__(self, "dva_quote_values", quote_values[2])
        object.__setattr__(self, "solve_residuals", residuals)
        object.__setattr__(self, "calibration_node_keys", node_keys)

    @property
    def method(self):
        return IMPLICIT_METHOD

    @property
    def physical_axis(self):
        return self.npv_gradient.axis

    @property
    def physical_npv_values(self):
        return self.npv_gradient.values

    @property
    def physical_cva_values(self):
        return self.cva_gradient.values

    @property
    def physical_dva_values(self):
        return self.dva_gradient.values

    @property
    def quote_units(self):
        return tuple(f"currency_amount/{d.unit}" for d in self.quote_axis.definitions)

    @property
    def npv_delta_per_bp(self):
        return tuple(x * 1e-4 for x in self.npv_quote_values)

    @property
    def cva_delta_per_bp(self):
        return tuple(x * 1e-4 for x in self.cva_quote_values)

    @property
    def dva_delta_per_bp(self):
        return tuple(x * 1e-4 for x in self.dva_quote_values)

    # Explicit names make it hard to confuse physical zero-node risk with raw
    # calibration quote risk in notebooks and reports.
    npv_quote_delta_per_bp = npv_delta_per_bp
    cva_quote_delta_per_bp = cva_delta_per_bp
    dva_quote_delta_per_bp = dva_delta_per_bp

    @property
    def unmapped_physical_keys(self):
        covered = set(self.calibration_node_keys)
        return tuple(k for k in self.physical_axis.keys if k not in covered)

    @property
    def objectives(self):
        currency = self.npv_gradient.objective.value_currency
        return tuple(RiskObjective(name, "currency_amount", "LGM", "recalibrated_market",
                                   "implicit", currency)
                     for name in ("lgm_initial_npv", "lgm_cva", "lgm_dva"))


def _as_adjoint_tuple(adjoints):
    if isinstance(adjoints, ImplicitCalibrationAdjoint):
        return (adjoints,)
    try:
        rows = tuple(adjoints)
    except TypeError as exc:
        raise TypeError("one implicit calibration adjoint or a non-empty tuple is required") from exc
    if not rows or any(not isinstance(row, ImplicitCalibrationAdjoint) for row in rows):
        raise TypeError("one implicit calibration adjoint or a non-empty tuple is required")
    return rows


def _validate_sources(plan, adjoints):
    if not isinstance(plan, _PLAN_TYPES):
        raise TypeError("prepared LGM stochastic plan required")
    selected = dict(plan.selection.curve_sources)
    seen_nodes, seen_quotes = set(), set()
    for adjoint in adjoints:
        if plan.selection.asof != adjoint.plan.source_market.asof:
            raise ValueError("stochastic plan and calibration source as-of dates differ")
        for curve_id, digest in adjoint.plan.curve_sources:
            if selected.get(curve_id) != digest:
                raise ValueError("stochastic curve source differs from calibration closure")
        for definition in adjoint.plan.node_axis.definitions:
            if definition.key in seen_nodes:
                raise ValueError("implicit calibration closures overlap on a physical node")
            seen_nodes.add(definition.key)
        for definition in adjoint.plan.quote_axis.definitions:
            if definition.key in seen_quotes:
                raise ValueError("implicit calibration closures overlap on a raw quote")
            seen_quotes.add(definition.key)


def _align_gradient(adjoint, gradient):
    """Align a graph gradient by exact semantic definition, never position."""
    source = {definition.key: (i, definition)
              for i, definition in enumerate(gradient.axis.definitions)}
    result = np.zeros(len(adjoint.plan.node_axis.definitions), dtype=np.float64)
    for i, definition in enumerate(adjoint.plan.node_axis.definitions):
        found = source.get(definition.key)
        if found is None or found[1] != definition:
            raise ValueError("stochastic physical gradient does not cover the calibration closure")
        result[i] = gradient.values[found[0]]
    return result


def _quote_axis(adjoints):
    definitions = tuple(d for adjoint in adjoints for d in adjoint.plan.quote_axis.definitions)
    return RiskAxis(definitions)


def project_lgm_xva_quote_risk(plan, result: LgmXvaAadResult, adjoints) -> LgmXvaQuoteAadResult:
    """Project an independently computed stochastic XVA result to raw quotes.

    The result must come from ``plan`` and the adjoints must cover the exact
    source curves used by that plan.  Multiple adjoints are allowed for
    disjoint curve closures.  Overlapping closures are rejected because
    silently summing duplicate dependency paths is worse than a clear error.
    """
    if not isinstance(plan, _PLAN_TYPES):
        raise TypeError("prepared LGM stochastic plan required")
    rows = _as_adjoint_tuple(adjoints)
    if not isinstance(result, LgmXvaAadResult) or result.plan_identity != plan.identity:
        raise ValueError("stochastic quote risk requires the exact completed LGM result")
    if result.scenario_identity != plan.scenario_identity:
        raise ValueError("stochastic quote risk requires the exact scenario identity")
    _validate_sources(plan, rows)
    gradients = (result.npv_gradient, result.cva_gradient, result.dva_gradient)
    projected, residuals = [], []
    for gradient in gradients:
        values, checks = [], []
        for adjoint in rows:
            quote_values, residual = adjoint.solve(_align_gradient(adjoint, gradient))
            values.extend(quote_values)
            checks.append(residual)
        projected.append(tuple(values))
        residuals.append(tuple(checks))
    return LgmXvaQuoteAadResult(
        plan.identity, plan.scenario_identity, result.npv, result.cva, result.dva,
        result.npv_gradient, result.cva_gradient, result.dva_gradient, _quote_axis(rows),
        *projected, tuple(residuals),
        tuple(definition.key for adjoint in rows for definition in adjoint.plan.node_axis.definitions),
    )


def differentiate_lgm_xva_implicit_quotes(plan_or_request, adjoints, *, path_batch_size=128,
                                          device="cpu", workspace_bytes=64 * 1024**2,
                                          graph_workspace_bytes=128 * 1024**2):
    """Run fixed-CRN stochastic AAD and return recalibrated quote deltas.

    Passing a raw ``AnalyticsRequest`` performs one exact native curve
    resolution from the adjoint's source and then runs the stochastic graph
    on those resolved curves.  Passing a prepared sparse or cross-currency
    plan is useful when the caller has already authenticated the native
    multicurrency source.  Discrete collateral, exercise and model-parameter
    recalibration are intentionally outside this bridge.
    """
    rows = _as_adjoint_tuple(adjoints)
    if isinstance(plan_or_request, AnalyticsRequest):
        if any(market_identity(plan_or_request.market) != row.plan.source_identity for row in rows):
            raise ValueError("raw request market differs from implicit calibration source")
        dated = rows[0].plan.dated_market
        if any(row.plan.dated_market != dated for row in rows[1:]):
            raise ValueError("implicit calibration adjoints resolve different dated markets")
        plan = prepare_lgm_xva(replace(plan_or_request, market=dated))
    elif isinstance(plan_or_request, _PLAN_TYPES):
        plan = plan_or_request
    else:
        raise TypeError("AnalyticsRequest or prepared LGM stochastic plan required")
    result = (differentiate_lgm_xva(plan, path_batch_size=path_batch_size, device=device)
              if isinstance(plan, PreparedLgmXva)
              else differentiate_sparse_lgm_xva(plan, path_batch_size=path_batch_size,
                                                workspace_bytes=workspace_bytes,
                                                graph_workspace_bytes=graph_workspace_bytes))
    return project_lgm_xva_quote_risk(plan, result, rows)


# Short aliases are intentionally explicit and kept for notebook ergonomics.
project_stochastic_xva_quote_risk = project_lgm_xva_quote_risk
differentiate_stochastic_xva_implicit_quotes = differentiate_lgm_xva_implicit_quotes
project_lgm_xva_quotes = project_lgm_xva_quote_risk
differentiate_lgm_xva_quotes = differentiate_lgm_xva_implicit_quotes
QuoteXvaSensitivityResult = LgmXvaQuoteAadResult


__all__ = [
    "LgmXvaQuoteAadResult", "QuoteXvaSensitivityResult", "project_lgm_xva_quote_risk",
    "differentiate_lgm_xva_implicit_quotes", "differentiate_lgm_xva_quotes",
    "project_lgm_xva_quotes", "project_stochastic_xva_quote_risk",
    "differentiate_stochastic_xva_implicit_quotes",
]
