"""Quote-unit stochastic XVA projection is source and axis authenticated."""
from dataclasses import replace

import numpy as np
import pytest

try:
    import ingot.aad_xva_quotes  # noqa: F401
except ImportError as exc:  # QuantLib wheels can omit optional product helpers.
    pytest.skip(f"INGOT numerical dependencies unavailable: {exc}", allow_module_level=True)


def _result(plan):
    from ingot.aad_lgm import LgmXvaAadResult
    from ingot.domain.risk_objective import RiskObjective
    from ingot.numerical.backend import NumericalBackend
    from ingot.numerical.tensor_contracts import GradientResult

    backend = NumericalBackend.torch().identity
    gradients = tuple(GradientResult(
        RiskObjective(name, "currency_amount", "LGM", "frozen_market", "pathwise",
                      plan.selection.valuation_currency), plan.risk_axis, backend,
        tuple(float(i + 1) for i in range(len(plan.risk_axis.keys))))
        for name in ("lgm_initial_npv", "lgm_cva", "lgm_dva"))
    return LgmXvaAadResult(plan.identity, plan.scenario_identity, plan.dates,
        len(plan.path_ids), 1, tuple(dict.fromkeys(plan.assignments.netting_sets)),
        1.0, (2.0,), (3.0,),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        tuple(tuple(0.0 for _ in plan.dates) for _ in plan.assignments.netting_sets),
        *gradients)


@pytest.mark.parametrize("currency", ["GBP"])
def test_stochastic_quote_bridge_aligns_physical_nodes_and_units(currency):
    pytest.importorskip("QuantLib")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint
    from ingot.aad_lgm import prepare_lgm_xva
    from ingot.aad_xva_quotes import project_lgm_xva_quote_risk
    from tests.unit.numerical.quote_calibration_fixtures import raw_request, DISCOUNT, PROJECTION
    from tests.unit.numerical.test_lgm_xva_aad import request as xva_request

    source = raw_request(currency)
    adjoint = prepare_implicit_calibration_adjoint(source.market,
                                                   curve_ids=(DISCOUNT, PROJECTION))
    built = replace(xva_request(currency), market=adjoint.plan.dated_market)
    plan = prepare_lgm_xva(built)
    result = _result(plan)
    projected = project_lgm_xva_quote_risk(plan, result, adjoint)
    assert projected.method == "implicit_calibration_adjoint"
    assert projected.quote_axis == adjoint.plan.quote_axis
    assert projected.quote_units == tuple(
        "currency_amount/decimal_rate" for _ in projected.quote_axis.definitions)
    assert projected.solve_residuals == ((0.0,), (0.0,), (0.0,))
    assert projected.npv_delta_per_bp == pytest.approx(
        np.asarray(projected.npv_quote_values) * 1e-4)
    # Every selected node is mapped by definition, never by an array offset.
    assert not projected.unmapped_physical_keys


def test_stochastic_quote_bridge_preserves_oriented_fx_factors():
    from datetime import date
    from ingot.aad_xva_quotes import LgmXvaQuoteAadResult
    from ingot.domain.risk_objective import RiskAxis, RiskObjective
    from ingot.numerical.tensor_contracts import BackendIdentity, GradientResult
    from ingot.risk_factors.native_keys import native_quote_definition, native_zero_node_definition
    from ingot.risk_factors.types import RiskFactorDefinition, RiskFactorKey, QuoteKey
    from ingot.scenario_identity import ScenarioIdentity

    day = date(2024, 2, 29)
    node = native_zero_node_definition("discount", "GBP", date(2025, 2, 28))
    spot = RiskFactorDefinition(RiskFactorKey("FX_SPOT", "USD/GBP"), "spot", "quote_currency_per_base",
                                "GBP", "fx_spot", QuoteKey("USD/GBP"))
    physical = RiskAxis((node, spot))
    quote = RiskAxis((native_quote_definition("discount", "GBP", "1Y"),))
    backend = BackendIdentity("torch", "cpu")
    gradients = tuple(GradientResult(
        RiskObjective(name, "currency_amount", "LGM", "frozen_market", "pathwise", "GBP"),
        physical, backend, (10.0, -2.0))
        for name in ("lgm_initial_npv", "lgm_cva", "lgm_dva"))
    result = LgmXvaQuoteAadResult("a" * 64,
        ScenarioIdentity("run", "GBP", "GBP", "LGM", day, "ACT/365F", (0,)),
        1.0, 2.0, 3.0, *gradients, quote, (4.0,), (5.0,), (6.0,), ((0.0,),) * 3)
    assert result.unmapped_physical_keys == (spot.key,)
    assert result.physical_npv_values == (10.0, -2.0)
    assert result.npv_delta_per_bp == (4e-4,)

