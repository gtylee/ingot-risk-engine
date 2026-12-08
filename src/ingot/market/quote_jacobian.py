"""Existing QL primal bootstrap plus verified central quote-to-node Jacobian."""
from __future__ import annotations

from ingot.market.native_inputs import MarketInputs
from ingot.market.native_recipes import resolve_native_curves
from ingot.market.quote_jacobian_contracts import CalibrationJacobian, FD_STEPS, QuoteBumpReceipt
from ingot.market.quote_jacobian_source import (
    bump_recipe_quote, dependency_closure, resolved_axes, selected_market,
)


def prepare_quote_jacobian(market: MarketInputs, *, curve_ids: tuple[str, ...]) -> CalibrationJacobian:
    """Reusable market quote map from the exact existing QL primal builder.

    Every central quote bump rebuilds the full selected transitive closure.
    Richardson extrapolation of the coarse and middle derivatives is checked
    against the finer derivative. No pricing or Torch dependency here.
    """
    if not isinstance(market, MarketInputs):
        raise TypeError("typed native MarketInputs required")
    requested = tuple(curve_ids)
    closure = dependency_closure(market, requested)
    raw = selected_market(market, closure)
    built, evidence = resolve_native_curves(raw)
    built_curves = tuple(built[c] for c in closure)
    _, _, _, quotes, _, _, _ = resolved_axes(raw, built_curves, evidence)
    receipts = []
    for key in quotes.keys:
        for h in FD_STEPS:
            for sign in (1,-1):
                bumped_market = bump_recipe_quote(raw,key,sign*h)
                bumped,bumped_evidence = resolve_native_curves(bumped_market)
                receipts.append(QuoteBumpReceipt(key,sign*h,
                    tuple(bumped[c] for c in closure),bumped_evidence))
    return CalibrationJacobian(market,requested,built_curves,evidence,tuple(receipts))


__all__ = ["prepare_quote_jacobian", "CalibrationJacobian"]
