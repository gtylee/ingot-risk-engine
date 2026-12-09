"""Optional exact residual-system quote adjoint for deterministic native swaps."""
from dataclasses import replace

from ingot.aad import SwapNpvAadResult, differentiate_swap_npv, prepare_swap_npv
from ingot.aad_quotes import QuoteSensitivityResult, align_swap_node_gradient
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.risk_objective import RiskObjective
from ingot.market.calibration_residual_builder import prepare_calibration_residual_plan
from ingot.market.native_inputs import MarketInputs
from ingot.market.quote_jacobian_source import market_identity
from ingot.numerical.implicit_calibration import IMPLICIT_METHOD, ImplicitCalibrationAdjoint
from ingot.numerical.resolved_swap import ResolvedSwapNpv


def prepare_implicit_calibration_adjoint(market: MarketInputs, *, curve_ids: tuple[str, ...],
                                         device: str = "cpu") -> ImplicitCalibrationAdjoint:
    """Existing QL primal once; differentiate actual resolved helper residuals."""
    return ImplicitCalibrationAdjoint(prepare_calibration_residual_plan(market, curve_ids=curve_ids), device)


def project_implicit_swap_quote_risk(adjoint: ImplicitCalibrationAdjoint, plan: ResolvedSwapNpv,
                                     result: SwapNpvAadResult) -> QuoteSensitivityResult:
    """Solve the calibrated adjoint for an authenticated same-source valuation."""
    if not isinstance(adjoint, ImplicitCalibrationAdjoint):
        raise TypeError("typed implicit calibration adjoint required")
    g = align_swap_node_gradient(adjoint.plan, plan, result)
    values, residual = adjoint.solve(g)
    objective = RiskObjective("portfolio_npv", "currency_amount", plan.selection.measure,
                              "rebuilt_market", "implicit", plan.selection.valuation_currency)
    return QuoteSensitivityResult(adjoint.identity, plan.identity, sum(result.npvs), objective,
                                  adjoint.plan.quote_axis, values, IMPLICIT_METHOD, residual)


def differentiate_swap_implicit_quotes(request: AnalyticsRequest, adjoint: ImplicitCalibrationAdjoint,
                                        *, device: str = "cpu") -> QuoteSensitivityResult:
    """Reuse the exact market factorization for any supported same-market swap book."""
    if (not isinstance(request, AnalyticsRequest) or not isinstance(adjoint, ImplicitCalibrationAdjoint)
            or market_identity(request.market) != adjoint.plan.source_identity):
        raise ValueError("raw request market differs from implicit calibration snapshot")
    plan = prepare_swap_npv(replace(request, market=adjoint.plan.dated_market))
    return project_implicit_swap_quote_risk(adjoint, plan, differentiate_swap_npv(plan, device=device))


__all__ = ["prepare_calibration_residual_plan", "prepare_implicit_calibration_adjoint",
           "differentiate_swap_implicit_quotes", "project_implicit_swap_quote_risk", "ImplicitCalibrationAdjoint"]
