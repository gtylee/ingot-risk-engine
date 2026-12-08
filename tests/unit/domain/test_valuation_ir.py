"""Canonical ordered risk identities and named-index physical aliases."""
from dataclasses import replace
from datetime import date

import pytest

from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.domain.valuation_ir import CurveBinding, ValuationIR
from ingot.risk_factors.types import BuiltNodeKey, RiskFactorDefinition, RiskFactorKey


def _definition(curve):
    return RiskFactorDefinition(
        RiskFactorKey("ZERO_RATE", curve, {"date": date(2026, 1, 2)}),
        "continuous_zero_rate", "decimal_rate", "USD", "built_curve_node",
        BuiltNodeKey(f"{curve}/2026-01-02"))


def test_axis_identity_is_canonical_ordered_and_physical():
    a, b = (_definition("discount"), _definition("projection"))
    assert RiskAxis((a, b)).identity == RiskAxis((a, b)).identity
    assert RiskAxis((a, b)).identity != RiskAxis((b, a)).identity
    with pytest.raises(ValueError, match="unique"):
        RiskAxis((a, a))
    alias = replace(b, source_key=a.source_key)
    with pytest.raises(ValueError, match="unique"):
        RiskAxis((a, alias))


def test_valuation_ir_preserves_multiple_indices_and_shared_physical_curve():
    bindings = (
        CurveBinding("USD", "discount", "discount"),
        CurveBinding("USD", "projection", "projection", "USD-LIBOR-3M"),
        CurveBinding("USD", "projection", "discount", "USD-LIBOR-6M"),
    )
    axis = RiskAxis((_definition("discount"), _definition("projection")))
    ir = ValuationIR(date(2025, 1, 2), "usd", "deterministic_present_value",
                     "market-close", bindings, (("discount", "0"*64), ("projection", "1"*64)), axis)
    assert ir.valuation_currency == "USD"
    assert len(ir.curve_bindings) == 3
    assert len(ir.risk_axis.keys) == 2
    assert ir.curve_bindings[2].curve_id == ir.curve_bindings[0].curve_id
    assert replace(ir, curve_bindings=tuple(reversed(bindings)),
                   curve_sources=tuple(reversed(ir.curve_sources))).identity == ir.identity
    with pytest.raises(ValueError, match="duplicate"):
        replace(ir, curve_bindings=bindings + (bindings[1],))
    with pytest.raises(ValueError, match="exactly"):
        replace(ir, curve_sources=(("discount", "0"*64),))
    with pytest.raises(ValueError, match="named index"):
        CurveBinding("USD", "projection", "projection")


def test_risk_objective_units_and_treatment_are_explicit():
    objective = RiskObjective("npv", "currency_amount", "deterministic_present_value",
                              "frozen_market", "pathwise", "usd")
    assert objective.value_currency == "USD"
    with pytest.raises(ValueError, match="market treatment"):
        replace(objective, market_treatment="unspecified")
