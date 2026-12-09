"""Implicit raw-quote AAD for fixed-CRN stochastic LGM XVA.

The stochastic graphs in :mod:`ingot.aad_lgm` and
:mod:`ingot.aad_lgm_sparse_aad` differentiate with respect to the physical
zero-node/spot axis.  This module is the deliberately small bridge from that
axis to raw calibration quotes.  The bridge does not differentiate through a
mutable QuantLib handle: the calibrated residual system is differentiated
once, factorised once, and each NPV/CVA/DVA gradient is projected through its
validated implicit adjoint. Only the market curves are rebuilt under raw quote
shifts; LGM parameters (alpha/kappa), FX volatility and correlations are frozen.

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
from ingot.errors import UnsupportedAnalyticsError
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.market.native_inputs import DatedCurve
from ingot.market.quote_jacobian_source import market_identity
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.numerical.implicit_calibration import IMPLICIT_METHOD, SOLVE_REL_TOL, ImplicitCalibrationAdjoint
from ingot.numerical.tensor_contracts import GradientResult
from ingot.risk_factors.types import RiskFactorKey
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
    calibration_node_keys: tuple[RiskFactorKey, ...]
    calibration_adjoint_identities: tuple[str, ...]
    raw_market_identity: str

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
        identities = tuple(self.calibration_adjoint_identities)
        if (not identities or len(identities) != len(set(identities))
                or any(len(row) != len(identities) for row in residuals)
                or any(not isinstance(x, str) or len(x) != 64
                       or any(c not in "0123456789abcdef" for c in x)
                       for x in (*identities, self.raw_market_identity))):
            raise ValueError("exact raw market and calibration adjoint identities required")
        if (len(node_keys) != len(set(node_keys))
                or any(not isinstance(k, RiskFactorKey) or k.kind != "ZERO_RATE"
                       or k not in self.npv_gradient.axis.keys for k in node_keys)):
            raise ValueError("calibration node coverage must be a unique subset of the physical axis")
        object.__setattr__(self, "npv", float(self.npv))
        object.__setattr__(self, "cva", float(self.cva))
        object.__setattr__(self, "dva", float(self.dva))
        object.__setattr__(self, "npv_quote_values", quote_values[0])
        object.__setattr__(self, "cva_quote_values", quote_values[1])
        object.__setattr__(self, "dva_quote_values", quote_values[2])
        object.__setattr__(self, "solve_residuals", residuals)
        object.__setattr__(self, "calibration_node_keys", node_keys)
        object.__setattr__(self, "calibration_adjoint_identities", identities)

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

    @staticmethod
    def _spot_delta(gradient):
        return tuple((key, value) for key, value in
                     zip(gradient.axis.keys, gradient.values, strict=True)
                     if key.kind == "FX_SPOT")

    @property
    def npv_spot_delta_per_unit(self):
        return self._spot_delta(self.npv_gradient)

    @property
    def cva_spot_delta_per_unit(self):
        return self._spot_delta(self.cva_gradient)

    @property
    def dva_spot_delta_per_unit(self):
        return self._spot_delta(self.dva_gradient)

    @property
    def objectives(self):
        currency = self.npv_gradient.objective.value_currency
        return tuple(RiskObjective(name, "currency_amount", "LGM", "rebuilt_market",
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
    if any(block.compounded_rates for block in getattr(plan,"blocks",())):
        raise UnsupportedAnalyticsError("stochastic quote adjoints do not yet support compounded overnight coupons")
    selected = dict(plan.selection.curve_sources)
    source = adjoints[0].plan.source_market
    identity = adjoints[0].plan.source_identity
    seen_nodes, seen_quotes, covered_curves = set(), set(), {}
    for adjoint in adjoints:
        if plan.selection.asof != adjoint.plan.source_market.asof:
            raise ValueError("stochastic plan and calibration source as-of dates differ")
        if adjoint.plan.source_identity != identity:
            raise ValueError("implicit calibration closures must share one raw source market")
        for curve_id, digest in adjoint.plan.curve_sources:
            if curve_id in selected and selected[curve_id] != digest:
                raise ValueError("stochastic curve source differs from calibration closure")
            covered_curves[curve_id] = digest
        for definition in adjoint.plan.node_axis.definitions:
            if definition.key in seen_nodes:
                raise ValueError("implicit calibration closures overlap on a physical node")
            seen_nodes.add(definition.key)
        for definition in adjoint.plan.quote_axis.definitions:
            if definition.key in seen_quotes:
                raise ValueError("implicit calibration closures overlap on a raw quote")
            seen_quotes.add(definition.key)
    # Missing priced raw recipe risk is not a valid partial quote answer.
    # Explicit dated curves can remain physical factors; their source is
    # authenticated even if they participate in no calibration equation.
    specs = {curve.curve_id: curve for curve in source.curves}
    for curve_id, digest in selected.items():
        if curve_id in covered_curves:
            continue
        spec = specs.get(curve_id)
        if not isinstance(spec, DatedCurve) or spec.resolve(source.asof).source_identity != digest:
            raise ValueError("stochastic curve source not covered by implicit calibration closure")


def _align_gradient(adjoint, gradient, selected_curve_ids):
    """Align by semantic definition, with zero direct risk for unpriced dependencies."""
    source = {definition.key: (i, definition)
              for i, definition in enumerate(gradient.axis.definitions)}
    result = np.zeros(len(adjoint.plan.node_axis.definitions), dtype=np.float64)
    for i, definition in enumerate(adjoint.plan.node_axis.definitions):
        found = source.get(definition.key)
        if found is None and definition.key.qualifier not in selected_curve_ids:
            continue
        if found is None or found[1] != definition:
            raise ValueError("stochastic physical gradient does not cover the calibration closure")
        result[i] = gradient.values[found[0]]
    return result


def resolved_lgm_xva_quote_market(adjoints):
    """Assemble one dated source from disjoint calibrated closures and explicit curves.

    Unselected raw recipes are left out, not implicitly rebuilt. A subsequent
    stochastic plan must explicitly bind every curve it prices, and the
    projection authenticates those bindings against these same closures.
    """
    rows = _as_adjoint_tuple(adjoints)
    source = rows[0].plan.source_market
    if any(row.plan.source_identity != rows[0].plan.source_identity for row in rows):
        raise ValueError("implicit calibration closures must share one raw source market")
    built = {}
    for row in rows:
        for curve in row.plan.built_curves:
            if curve.curve_id in built:
                raise ValueError("implicit calibration closures overlap on a physical curve")
            built[curve.curve_id] = curve
    return replace(source, curves=tuple(built.get(curve.curve_id, curve)
        for curve in source.curves if curve.curve_id in built or isinstance(curve, DatedCurve)))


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
    if (result.scenario_identity != plan.scenario_identity or result.dates != plan.dates
            or result.netting_sets != tuple(dict.fromkeys(plan.assignments.netting_sets))):
        raise ValueError("stochastic quote risk requires the exact scenario identity")
    _validate_sources(plan, rows)
    gradients = (result.npv_gradient, result.cva_gradient, result.dva_gradient)
    if any(g.axis != plan.risk_axis or g.objective.value_currency != plan.selection.valuation_currency
           or g.objective.value_unit != "currency_amount" for g in gradients):
        raise ValueError("stochastic gradient axis or objective differs from prepared plan")
    selected_curve_ids = dict(plan.selection.curve_sources).keys()
    projected, residuals = [], []
    for gradient in gradients:
        values, checks = [], []
        for adjoint in rows:
            quote_values, residual = adjoint.solve(_align_gradient(adjoint, gradient, selected_curve_ids))
            values.extend(quote_values)
            checks.append(residual)
        projected.append(tuple(values))
        residuals.append(tuple(checks))
    return LgmXvaQuoteAadResult(
        plan.identity, plan.scenario_identity, result.npv, result.cva, result.dva,
        result.npv_gradient, result.cva_gradient, result.dva_gradient, _quote_axis(rows),
        *projected, tuple(residuals),
        tuple(adjoint.plan.node_axis.keys[i] for adjoint in rows
              for i in adjoint.plan.calibrated_positions
              if adjoint.plan.node_axis.keys[i] in plan.risk_axis.keys),
        tuple(adjoint.identity for adjoint in rows), rows[0].plan.source_identity,
    )


def differentiate_lgm_xva_implicit_quotes(plan_or_request, adjoints, *, path_batch_size=128,
                                          device="cpu", workspace_bytes=64 * 1024**2,
                                          graph_workspace_bytes=128 * 1024**2):
    """Run fixed-model, fixed-CRN stochastic AAD and return rebuilt-market quote deltas.

    Passing a raw ``AnalyticsRequest`` reuses the actual native curve
    resolution from the adjoints, then runs the stochastic graph on those
    resolved curves. A typed dated ``CrossCurrencyLgmRequest`` is also accepted.  Passing a prepared sparse or cross-currency
    plan is useful when the caller has already authenticated the native
    multicurrency source.  Discrete collateral, exercise and model-parameter
    recalibration are intentionally outside this bridge.
    """
    rows = _as_adjoint_tuple(adjoints)
    if isinstance(plan_or_request, AnalyticsRequest):
        if any(market_identity(plan_or_request.market) != row.plan.source_identity for row in rows):
            raise ValueError("raw request market differs from implicit calibration source")
        plan = prepare_lgm_xva(replace(plan_or_request, market=resolved_lgm_xva_quote_market(rows)))
    elif isinstance(plan_or_request, CrossCurrencyLgmRequest):
        plan = PreparedCrossCurrencyLgm(plan_or_request)
    elif isinstance(plan_or_request, _PLAN_TYPES):
        plan = plan_or_request
    else:
        raise TypeError("AnalyticsRequest or prepared LGM stochastic plan required")
    _validate_sources(plan, rows)
    if not isinstance(plan, PreparedLgmXva) and device != "cpu":
        raise ValueError("sparse stochastic quote AAD currently requires CPU")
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
    "project_lgm_xva_quotes", "project_stochastic_xva_quote_risk", "resolved_lgm_xva_quote_market",
    "differentiate_stochastic_xva_implicit_quotes",
]
