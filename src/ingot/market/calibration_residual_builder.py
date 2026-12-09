"""Existing QL primal bootstrap followed by serial helper geometry resolution."""
from ingot.market.calibration_residual_plan import CalibrationResidualPlan
from ingot.market.native_inputs import MarketInputs
from ingot.market.native_recipes import resolve_native_curves
from ingot.market.quote_jacobian_source import dependency_closure, selected_market


def prepare_calibration_residual_plan(market: MarketInputs, *, curve_ids: tuple[str, ...]) -> CalibrationResidualPlan:
    """One native bootstrap; the immutable plan resolves actual helper geometry."""
    if not isinstance(market, MarketInputs):
        raise TypeError("typed native market required")
    requested = tuple(curve_ids)
    closure = dependency_closure(market, requested)
    raw = selected_market(market, closure)
    built, evidence = resolve_native_curves(raw)
    return CalibrationResidualPlan(market, requested, tuple(built[c] for c in closure), evidence)
