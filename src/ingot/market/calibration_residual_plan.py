"""Immutable base market, calibration source axes and resolved helper residuals."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256

import numpy as np

from ingot.domain.risk_objective import RiskAxis
from ingot.market.calibration_residual_geometry import resolve_residual_geometry
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.market.native_recipe_types import DepositQuote, NativeCurveCalibration, NativeCurveRecipe, SwapRateQuote
from ingot.market.quote_jacobian_source import RESIDUAL_LIMIT, dependency_closure, market_identity, resolved_axes, selected_market
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.calibration_residuals import DepositResidual, SwapParResidual, evaluate_residuals
from ingot.numerical.log_discount import PhysicalCurveNodes


@dataclass(frozen=True, slots=True)
class CalibrationResidualPlan:
    """Exact QL primal receipts and pure numerical helper geometry, never QL handles."""

    source_market: MarketInputs
    requested_curve_ids: tuple[str, ...]
    built_curves: tuple[DatedCurve, ...]
    calibrations: tuple[NativeCurveCalibration, ...]
    residual_rows: tuple[DepositResidual | SwapParResidual, ...] = field(init=False)
    closure_curve_ids: tuple[str, ...] = field(init=False)
    curve_sources: tuple[tuple[str, str], ...] = field(init=False)
    node_axis: RiskAxis = field(init=False)
    quote_axis: RiskAxis = field(init=False)
    node_values: tuple[float, ...] = field(init=False)
    quote_values: tuple[float, ...] = field(init=False)
    node_times: tuple[float, ...] = field(init=False)
    calibrated_positions: tuple[int, ...] = field(init=False)
    source_identity: str = field(init=False)
    identity: str = field(init=False)
    max_native_residual: float = field(init=False)
    max_resolved_residual: float = field(init=False)

    def __post_init__(self):
        if not isinstance(self.source_market, MarketInputs):
            raise TypeError("typed raw market required")
        requested = tuple(self.requested_curve_ids)
        closure = dependency_closure(self.source_market, requested)
        raw = selected_market(self.source_market, closure)
        built = tuple(sorted(self.built_curves, key=lambda c: c.curve_id))
        calibrations = tuple(self.calibrations)
        nodes, values, sources, quotes, targets, pillars, native_residual = resolved_axes(raw, built, calibrations)
        geometry = physical_geometry(built)
        rows = resolve_residual_geometry(raw, {c.curve_id: c for c in built}, calibrations, geometry)
        if (any(not isinstance(row, (DepositResidual, SwapParResidual)) for row in rows)
                or tuple((row.key, row.pillar) for row in rows) != pillars):
            raise ValueError("resolved residual rows must match exact native helper quote and pillar axis")
        specs = {curve.curve_id: curve for curve in raw.curves}
        for row in rows:
            recipe = specs[row.key.qualifier]
            quote = next(q for q in recipe.quotes if q.quote_id == row.key.coordinate_value("quote"))
            if isinstance(row, DepositResidual):
                if not isinstance(quote, DepositQuote):
                    raise ValueError("deposit residual does not match actual helper type")
            elif (not isinstance(quote, SwapRateQuote) or row.index_name != quote.index_name
                  or row.at_par != recipe.use_at_par_coupons
                  or row.discount_curve_id != (recipe.discount_curve_id or recipe.curve_id)):
                raise ValueError("swap residual named index or discount dependency differs from helper source")
            row.validate(geometry, self.source_market.asof)
        times = tuple(t for curve in geometry.values() for t in curve.times)
        recipe_ids = {c.curve_id for c in raw.curves if isinstance(c, NativeCurveRecipe)}
        positions = tuple(i for i, key in enumerate(nodes.keys) if key.qualifier in recipe_ids)
        if len(positions) != len(quotes.keys):
            raise ValueError("implicit calibration requires one calibrated physical node per helper")
        # Every resolved equation must recover the actual calibrated quote
        # before any gradient or factorization is allowed.
        ops = NumericalBackend.numpy()
        residuals = evaluate_residuals(rows, times, ops.array(values), ops.array(targets), backend=ops)
        expected = np.asarray([p.implied_quote-p.quote for entry in calibrations for p in entry.pillars])
        max_resolved = float(np.max(np.abs(residuals)))
        if max_resolved > RESIDUAL_LIMIT or np.max(np.abs(residuals-expected)) > RESIDUAL_LIMIT:
            raise ValueError("resolved helper residuals differ from actual QL primal calibration")
        result = {
            "requested_curve_ids": tuple(sorted(requested)), "closure_curve_ids": closure,
            "built_curves": built, "calibrations": calibrations, "residual_rows": rows,
            "node_axis": nodes, "quote_axis": quotes, "node_values": values,
            "quote_values": targets, "curve_sources": sources, "node_times": times,
            "calibrated_positions": positions, "source_identity": market_identity(self.source_market),
            "max_native_residual": native_residual, "max_resolved_residual": max_resolved,
        }
        for name, value in result.items():
            object.__setattr__(self, name, value)
        payload = (self.source_identity, closure, sources, nodes.identity, quotes.identity, rows, values, targets)
        object.__setattr__(self, "identity", sha256(repr(payload).encode()).hexdigest())

    @property
    def dated_market(self) -> MarketInputs:
        built = {curve.curve_id: curve for curve in self.built_curves}
        return replace(self.source_market, curves=tuple(built.get(c.curve_id, c) for c in self.source_market.curves))

    def residuals(self, *, backend: NumericalBackend, zero_rates=None, quote_rates=None):
        z = backend.array(self.node_values) if zero_rates is None else zero_rates
        q = backend.array(self.quote_values) if quote_rates is None else quote_rates
        return evaluate_residuals(self.residual_rows, self.node_times, z, q, backend=backend)


def physical_geometry(curves: tuple[DatedCurve, ...]) -> dict[str, PhysicalCurveNodes]:
    """Map every physical source knot into the common zero-node axis order."""
    offset = 0
    result = {}
    for curve in sorted(curves, key=lambda c: c.curve_id):
        positions = (0, *range(offset + 1, offset + len(curve.knots)))
        result[curve.curve_id] = PhysicalCurveNodes(
            curve.curve_id, curve.currency, curve.day_count, curve.knots, positions,
            curve.extrapolate, curve.provenance)
        offset += len(curve.knots) - 1
    return result
