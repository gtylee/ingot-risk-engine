"""Actual helper residual adjoint, native rebootstrap, and QR reuse validation."""
from dataclasses import replace

import numpy as np
import pytest

from ingot import DepositQuote, NativeCurveRecipe, Portfolio, native_quote_factor, run
from ingot.aad import differentiate_swap_npv, prepare_swap_npv
from ingot.aad_quotes import differentiate_swap_market_quotes, prepare_quote_jacobian
from ingot.market.quote_jacobian_contracts import FD_STEPS
from tests.unit.numerical.quote_calibration_fixtures import (
    DISCOUNT, PROJECTION, raw_request, second_trade, independent_bump, independent_price,
)


@pytest.mark.parametrize("currency", ["GBP", "EUR"])
def test_resolved_calibration_residuals_reproduce_native_without_torch(currency):
    from ingot.aad_implicit import prepare_calibration_residual_plan
    from ingot.numerical.backend import NumericalBackend
    from ingot.numerical.calibration_residuals import DepositResidual, SwapParResidual

    req = raw_request(currency)
    plan = prepare_calibration_residual_plan(req.market, curve_ids=(PROJECTION,))
    ops = NumericalBackend.numpy()
    values = plan.residuals(backend=ops)
    assert np.max(np.abs(values)) < 1e-10
    assert sum(isinstance(row, DepositResidual) for row in plan.residual_rows) == 5
    assert sum(isinstance(row, SwapParResidual) for row in plan.residual_rows) == 2
    assert plan.closure_curve_ids == (DISCOUNT, PROJECTION)
    targets = ops.array(plan.quote_values)
    shifts = np.linspace(-1e-4, 1e-4, len(targets))
    assert plan.residuals(backend=ops, quote_rates=targets + shifts) == pytest.approx(values - shifts, abs=1e-17)
    hybrid = prepare_quote_jacobian(req.market, curve_ids=(PROJECTION,))
    assert hybrid.node_axis == plan.node_axis and hybrid.quote_axis == plan.quote_axis
    assert hybrid.built_curves == plan.built_curves and hybrid.calibrations == plan.calibrations
    # Geometry is derived from raw QL helper schedules, not caller-supplied.
    with pytest.raises((ValueError, TypeError), match="init=False"):
        replace(plan, residual_rows=tuple(reversed(plan.residual_rows)))


@pytest.mark.parametrize("currency", ["GBP", "EUR"])
def test_implicit_factorization_reuses_actual_market_and_matches_every_raw_quote(currency, monkeypatch):
    torch = pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint, differentiate_swap_implicit_quotes
    from ingot.numerical.backend import NumericalBackend
    from ingot.numerical.implicit_calibration import IMPLICIT_METHOD

    req = raw_request(currency)
    adjoint = prepare_implicit_calibration_adjoint(req.market, curve_ids=(DISCOUNT, PROJECTION))
    hybrid = prepare_quote_jacobian(req.market, curve_ids=(DISCOUNT, PROJECTION))
    plan = adjoint.plan
    fx = np.asarray(adjoint.calibrated_jacobian)
    j = np.asarray(hybrid.jacobian)[list(plan.calibrated_positions)]
    assert np.max(np.abs(fx @ j - np.eye(len(plan.quote_axis.keys)))) < 1e-7
    assert adjoint.condition_number < 2
    assert adjoint.max_base_residual < 1e-10
    assert adjoint.max_factorization_residual < 1e-12
    # Independently differentiate F wrt q; it must be exactly -I, not a
    # placeholder matrix guessed from quote convention.
    ops = NumericalBackend.torch()
    quotes = ops.array(plan.quote_values, requires_grad=True)
    fq = torch.autograd.functional.jacobian(lambda q: plan.residuals(backend=ops, quote_rates=q), quotes)
    assert np.array_equal(fq.detach().cpu().numpy(), -np.eye(len(plan.quote_values)))
    first = req.portfolio.trades[0]
    second = second_trade(first)
    two = replace(req, portfolio=Portfolio((first, second)))
    import ingot.market.calibration_residual_builder as builder
    def forbidden(*_args, **_kwargs):
        raise AssertionError("reused adjoint cannot rebootstrap or refactorize")
    monkeypatch.setattr(builder, "resolve_native_curves", forbidden)
    monkeypatch.setattr(np.linalg, "qr", forbidden)
    result = differentiate_swap_implicit_quotes(two, adjoint)
    a = differentiate_swap_implicit_quotes(req, adjoint)
    b = differentiate_swap_implicit_quotes(replace(req, portfolio=Portfolio((second,))), adjoint)
    reference = differentiate_swap_market_quotes(two, hybrid)
    assert result.method == IMPLICIT_METHOD and result.objective.derivative_method == "implicit"
    assert result.solve_residual is not None and result.solve_residual < 1e-12
    assert result.snapshot_identity == a.snapshot_identity == b.snapshot_identity == adjoint.identity
    assert result.npv == pytest.approx(a.npv + b.npv, abs=1e-7)
    assert result.delta_per_bp == pytest.approx(np.asarray(a.delta_per_bp) + np.asarray(b.delta_per_bp), abs=1e-8)
    assert result.delta_per_bp == pytest.approx(reference.delta_per_bp, rel=1e-6, abs=1e-5)
    assert result.npv == pytest.approx(independent_price(two, two.market), rel=1e-12, abs=1e-7)
    for key, ad in zip(result.quote_axis.keys, result.delta_per_bp, strict=True):
        deltas = []
        for h in FD_STEPS:
            up = independent_price(two, independent_bump(two.market, key, h))
            down = independent_price(two, independent_bump(two.market, key, -h))
            deltas.append((up - down) / (2*h) * 1e-4)
        for fd in (*deltas[1:], (100*deltas[1] - deltas[0]) / 99):
            assert abs(ad-fd) <= max(1e-5, 1e-6*abs(fd))
    # Actual public native run is another full rebootstrap path.
    key = native_quote_factor(DISCOUNT, "3y")
    h = 1e-6
    up, down = [sum(run(replace(two, market=independent_bump(two.market,key,s*h))).pricing.npvs.values())
                for s in (1,-1)]
    assert result.delta_per_bp[result.quote_axis.keys.index(key)] == pytest.approx((up-down)/(2*h)*1e-4, abs=1e-5)


@pytest.mark.parametrize("kind", ["at_par_negative", "self_discount", "explicit_dependency", "upstream_unpriced"])
def test_implicit_additional_native_helper_conventions_and_fixed_dependency(kind):
    pytest.importorskip("torch")
    from ingot.aad_implicit import prepare_implicit_calibration_adjoint, differentiate_swap_implicit_quotes

    req = raw_request("EUR", explicit_discount=kind=="explicit_dependency", extra_trade_discount=kind=="upstream_unpriced")
    if kind == "at_par_negative":
        curves = []
        for recipe in req.market.curves:
            if isinstance(recipe, NativeCurveRecipe):
                quotes = tuple(replace(q, rate=q.rate-.04, settlement_days=2) if isinstance(q,DepositQuote)
                               else replace(q,rate=q.rate-.04) for q in recipe.quotes)
                recipe = replace(recipe, quotes=quotes, use_at_par_coupons=True)
            curves.append(recipe)
        req = replace(req,market=replace(req.market,curves=tuple(curves)))
    elif kind == "self_discount":
        curves = tuple(replace(c,discount_curve_id=None) if c.curve_id==PROJECTION else c for c in req.market.curves)
        req = replace(req,market=replace(req.market,curves=curves))
    requested = (req.market_configuration.discount_curves[req.context.base_currency], PROJECTION)
    adjoint = prepare_implicit_calibration_adjoint(req.market,curve_ids=requested)
    hybrid = prepare_quote_jacobian(req.market,curve_ids=requested)
    actual = differentiate_swap_implicit_quotes(req,adjoint)
    expected = differentiate_swap_market_quotes(req,hybrid)
    assert actual.npv == pytest.approx(expected.npv,abs=1e-7)
    assert actual.delta_per_bp == pytest.approx(expected.delta_per_bp,rel=1e-6,abs=1e-5)
    assert adjoint.max_base_residual < 1e-10
    if kind == "explicit_dependency":
        assert len(adjoint.plan.calibrated_positions) == 3
        assert np.any(np.asarray(adjoint.full_residual_jacobian)[:, :2] != 0.0)
    elif kind == "upstream_unpriced":
        key = native_quote_factor(DISCOUNT,"3y")
        assert abs(actual.delta_per_bp[actual.quote_axis.keys.index(key)]) > .01
    if kind == "at_par_negative":
        assert min(adjoint.plan.quote_values) < 0
        assert all(row.at_par for row in adjoint.plan.residual_rows if hasattr(row,"at_par"))


def test_implicit_rejects_market_and_plan_mismatch_and_bad_solve():
    pytest.importorskip("torch")
    from ingot.aad_implicit import (
        prepare_implicit_calibration_adjoint, differentiate_swap_implicit_quotes, project_implicit_swap_quote_risk,
    )
    req = raw_request()
    adjoint = prepare_implicit_calibration_adjoint(req.market,curve_ids=(DISCOUNT,PROJECTION))
    key = adjoint.plan.quote_axis.keys[0]
    changed = replace(req, market=independent_bump(req.market,key,1e-4))
    with pytest.raises(ValueError,match="raw request market"):
        differentiate_swap_implicit_quotes(changed,adjoint)
    other = prepare_implicit_calibration_adjoint(changed.market,curve_ids=(DISCOUNT,PROJECTION))
    plan = prepare_swap_npv(replace(changed,market=other.plan.dated_market))
    with pytest.raises(ValueError,match="curve sources"):
        project_implicit_swap_quote_risk(adjoint,plan,differentiate_swap_npv(plan))
    with pytest.raises(ValueError,match="full node gradient"):
        adjoint.solve(np.ones(3))
    with pytest.raises(ValueError,match="full node gradient"):
        adjoint.solve(np.full(len(adjoint.plan.node_values),np.nan))
    result = differentiate_swap_implicit_quotes(req,adjoint)
    with pytest.raises(ValueError,match="verified quote sensitivity"):
        replace(result,solve_residual=.1)
