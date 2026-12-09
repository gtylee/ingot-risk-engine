"""Model-dynamics AAD, ordered CRNs and quote-adjoint gates."""
from dataclasses import replace

import numpy as np
import pytest

from ingot.numerical.model_risk_aad import (
    LgmModelRiskRequest,
    differentiate_lgm_model_risk,
    evaluate_lgm_model_risk,
    project_calibration_quote_adjoint,
)


def request():
    draws = np.arange(3 * 2 * 9, dtype=np.float64).reshape(3, 2, 9) / 17.0 - 1.0
    return LgmModelRiskRequest(
        model_times=(0.0, 0.5, 1.0, 1.5),
        alpha=((0.010, 0.011, 0.012), (0.018, 0.019, 0.020)),
        kappa=((0.030, 0.028, 0.025), (0.020, 0.022, 0.024)),
        correlation=((1.0, 0.25), (0.25, 1.0)),
        draws=draws,
        factor_order=("IR:DOMESTIC", "FX:FOREIGN/DOMESTIC"),
        path_ids=tuple(100 + i for i in range(draws.shape[2])),
        factor_weights=(1.2, -0.7),
        discount_factors=(1.0, 0.995, 0.985, 0.975),
        profile_weights=(0.0, 0.2, 0.3, 0.5),
    )


def bumped(req, *, alpha=None, kappa=None, correlation=None):
    return replace(req, alpha=alpha or req.alpha, kappa=kappa or req.kappa,
                   correlation=correlation or req.correlation)


def test_lgm_model_aad_matches_independent_parameter_bumps():
    pytest.importorskip("torch")
    req = request()
    result = differentiate_lgm_model_risk(req)
    assert result.factor_order == req.factor_order
    assert result.path_ids == req.path_ids
    assert result.crn_identity == req.crn_identity
    assert result.objective == pytest.approx(evaluate_lgm_model_risk(req)[0])

    step = 1.0e-6
    for factor in range(len(req.factor_order)):
        for interval in range(3):
            up = [list(row) for row in req.alpha]
            down = [list(row) for row in req.alpha]
            up[factor][interval] += step
            down[factor][interval] -= step
            finite = (evaluate_lgm_model_risk(bumped(req, alpha=tuple(map(tuple, up))))[0]
                      - evaluate_lgm_model_risk(bumped(req, alpha=tuple(map(tuple, down))))[0]) / (2 * step)
            assert result.alpha_gradient[factor][interval] == pytest.approx(finite, rel=2e-6, abs=1e-9)
            up = [list(row) for row in req.kappa]
            down = [list(row) for row in req.kappa]
            up[factor][interval] += step
            down[factor][interval] -= step
            finite = (evaluate_lgm_model_risk(bumped(req, kappa=tuple(map(tuple, up))))[0]
                      - evaluate_lgm_model_risk(bumped(req, kappa=tuple(map(tuple, down))))[0]) / (2 * step)
            assert result.kappa_gradient[factor][interval] == pytest.approx(finite, rel=2e-6, abs=1e-9)

    i, j = result.correlation_keys[0]
    up = [list(row) for row in req.correlation]
    down = [list(row) for row in req.correlation]
    up[i][j] += step
    up[j][i] += step
    down[i][j] -= step
    down[j][i] -= step
    finite = (evaluate_lgm_model_risk(bumped(req, correlation=tuple(map(tuple, up))))[0]
              - evaluate_lgm_model_risk(bumped(req, correlation=tuple(map(tuple, down))))[0]) / (2 * step)
    assert result.correlation_gradient[0] == pytest.approx(finite, rel=2e-6, abs=1e-9)


def test_ordered_crn_coordinate_identity_and_rank_failure():
    req = request()
    assert len(req.crn_identity) == 64
    with pytest.raises(ValueError, match="strictly PSD"):
        replace(req, correlation=((1.0, 1.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="unique path"):
        replace(req, path_ids=req.path_ids[:-1] + (req.path_ids[-2],))
    with pytest.raises(ValueError, match="factor order"):
        replace(req, factor_order=("IR:DOMESTIC", "IR:DOMESTIC"))


def test_calibration_quote_adjoint_keeps_model_and_quote_axes_separate():
    fz = np.array(((1.0, 0.2), (0.1, 1.2)))
    fq = np.array(((-1.0, 0.0), (0.3, -1.0)))
    model_gradient = np.array((2.0, -0.7))
    direct = np.array((0.4, -0.2))
    expected_adjoint = np.linalg.solve(fz.T, model_gradient)
    expected_quote = direct - fq.T @ expected_adjoint
    result = project_calibration_quote_adjoint(model_gradient, fz, fq,
                                               direct_quote_gradient=direct,
                                               model_identity="model-axis-v1",
                                               quote_identity="raw-quote-axis-v1")
    np.testing.assert_allclose(result.adjoint, expected_adjoint, atol=1e-13)
    np.testing.assert_allclose(result.quote_gradient, expected_quote, atol=1e-13)
    assert result.model_identity == "model-axis-v1"
    assert result.quote_identity == "raw-quote-axis-v1"
    assert result.solve_residual < 1e-14
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        project_calibration_quote_adjoint(model_gradient, ((1.0, 1.0), (1.0, 1.0)), fq)

