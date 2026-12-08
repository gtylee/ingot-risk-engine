"""Adversarial ordered covariance regression and parity-preserving fallback."""
from datetime import date, timedelta
from math import exp

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.simulation import cross_asset_paths as factor_path
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor, cross_asset_transition
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.sobol_bridge import SobolBridgeStream


ASOF = date(2026, 1, 2)
CCYS = ("CHF", "JPY", "USD", "GBP", "EUR")


def _spec(noise=0., *, long_interval=False):
    curves = tuple((code, ContinuousCurveView(ASOF,"ACT/365F","FlatForward",50.,
        f"test:{code}",lambda d:(d-ASOF).days/365,lambda t,r=r:exp(-r*t),
        ((0.,1.),(50.,exp(-r*50.)))))
        for code,r in zip(CCYS,(-.012,-.003,0.,.01,-.01),strict=True))
    if long_interval:
        alpha,sigma,kappa = (.15,1e-14,.05,.15,.15),(.01,1e-5,1e-14,1e-14),(0.,)*5
        signs = (1,1,1,1,1,-1,-1,-1,1)
    else:
        alpha,sigma,kappa = (1e-14,1e-14,.01,1e-5,.005),(0.,.1,.2,1e-5),(0.,.03,0.,.01,.03)
        signs = (-1,1,1,1,1,1,1,1,1)
    params = tuple((code,LGMParams.constant(vol,mean_reversion,model_reference_date=ASOF,
        model_day_counter="ACT/365F",provenance="ordered-factor-regression"))
        for code,vol,mean_reversion in zip(CCYS,alpha,kappa,strict=True))
    factors = tuple(FxLgmFactor(code,CCYS[0],(),(vol,))
                    for code,vol in zip(CCYS[1:],sigma,strict=True))
    corr = (1-noise)*np.outer(signs,signs)+noise*np.eye(9)
    return CrossAssetLgmSpec(CCYS[0],CCYS,params,curves,factors,tuple(map(tuple,corr)),"LGM","ACT/365F")


def _no_fallback(_):
    raise AssertionError("valid original native arithmetic must be retained")


@pytest.mark.parametrize("noise", [1e-10,1e-6,1e-3])
def test_near_singular_valid_factor_retains_exact_existing_order(noise, monkeypatch):
    covariance = np.asarray(cross_asset_transition(_spec(noise),0.,1/12).covariance)
    original = factor_path._python_ordered_covariance_factor(covariance)
    monkeypatch.setattr(factor_path,"_native_ordered_covariance_factor",_no_fallback)
    np.testing.assert_array_equal(factor_path._ore_exact_covariance_factor(covariance),original)
    np.testing.assert_allclose(original@original.T,covariance,rtol=1e-12,atol=1e-15)
    np.testing.assert_array_equal(factor_path._ore_exact_covariance_factor(np.zeros((9,9))),0.)


def _monthly_scenario(spec):
    dated = (ASOF, ASOF+timedelta(days=30))
    grid = SimulationGrid(dated,(0.,1/12),"ACT/365F")
    stream = SobolBridgeStream(17,grid.model_times,spec.factor_order,tuple(range(17)),"domestic_cross_asset")
    return grid, stream


def _simulate_monthly(spec, grid, stream):
    return factor_path.simulate_cross_asset_paths(spec,grid,stream,17,
        initial_rate_states=dict.fromkeys(CCYS,0.),initial_fx_spots=dict.fromkeys(
            (f.pair for f in spec.fx_factors),1.))


def _assert_monthly_paths_use_ordered_factor(spec, moments, exact):
    # Actual simulator consumes the entire unchanged Sobol coordinate order
    # and uses the validated factor without a spectral rotation or jitter.
    grid,stream = _monthly_scenario(spec)
    paths = _simulate_monthly(spec,grid,stream)
    expected = np.asarray(moments.mean)[:,None]+exact@stream.draws(path_count=17)[0]
    assert paths.factor_order == spec.factor_order
    assert paths.path_ids == tuple(range(17))
    for row, code in enumerate(CCYS):
        np.testing.assert_array_equal(paths.rate(code)[1],expected[row])
    for row, option in enumerate(spec.fx_factors,len(CCYS)):
        np.testing.assert_array_equal(paths.fx_log_spot(option.pair)[1],expected[row])


def test_exact_rank_one_monthly_no_artificial_fx_variance_or_path_rotation():
    spec = _spec()
    moments = cross_asset_transition(spec,0.,1/12)
    cov = np.asarray(moments.covariance)
    assert cov[7,7] == pytest.approx(.003333319452177337,rel=1e-12)
    assert np.linalg.eigvalsh(cov)[0]>=-1e-12*np.max(abs(cov))
    original = factor_path._python_ordered_covariance_factor(cov)
    # The mathematically singular transition is susceptible to last-bit
    # cancellations in the native ordered Cholesky on different platforms.
    # The source contract is a verified ordered factor OR explicit rejection;
    # never accept a factor which adds fictitious FX variance.
    if factor_path._factor_reconstructs_covariance(original,cov):
        expected = original
    else:
        try:
            native = factor_path._native_ordered_covariance_factor(cov)
        except (RuntimeError,ValueError):
            native = None
        if native is None or not factor_path._factor_reconstructs_covariance(native,cov):
            msg = "ORE ordered covariance reconstruction failed.*native ordered fallback"
            with pytest.raises(ValueError,match=msg):
                factor_path._ore_exact_covariance_factor(cov)
            grid,stream = _monthly_scenario(spec)
            with pytest.raises(ValueError,match=msg):
                _simulate_monthly(spec,grid,stream)
            return
        expected = native
    exact = factor_path._ore_exact_covariance_factor(cov)
    np.testing.assert_array_equal(exact,expected)
    np.testing.assert_array_equal(np.triu(exact,k=1),0.)
    assert (exact@exact.T)[7,7] == pytest.approx(cov[7,7],rel=1e-12)
    assert factor_path._factor_reconstructs_covariance(exact,cov)
    _assert_monthly_paths_use_ordered_factor(spec,moments,exact)


def test_near_singular_monthly_simulator_always_preserves_original_path_order(monkeypatch):
    # The exact rank-one case may legitimately reject on a given platform.
    # This full-rank control must always exercise the successful simulator
    # assertion above without any native fallback, jitter or rotation.
    spec = _spec(1e-10)
    moments = cross_asset_transition(spec,0.,1/12)
    cov = np.asarray(moments.covariance)
    original = factor_path._python_ordered_covariance_factor(cov)
    assert factor_path._factor_reconstructs_covariance(original,cov)
    monkeypatch.setattr(factor_path,"_native_ordered_covariance_factor",_no_fallback)
    _assert_monthly_paths_use_ordered_factor(spec,moments,original)


def test_monthly_simulator_rejects_unverified_native_fallback(monkeypatch):
    # Reproduce the platform-dependent failure deterministically without
    # depending on the installed QuantLib build or machine precision.
    spec = _spec()
    covariance = np.asarray(cross_asset_transition(spec,0.,1/12).covariance)
    bad = np.zeros_like(covariance)
    assert not factor_path._factor_reconstructs_covariance(bad,covariance)
    calls = []
    def native(matrix):
        np.testing.assert_array_equal(matrix,covariance)
        calls.append(matrix.copy())
        return bad
    monkeypatch.setattr(factor_path,"_python_ordered_covariance_factor",lambda _:bad)
    monkeypatch.setattr(factor_path,"_native_ordered_covariance_factor",native)
    grid,stream = _monthly_scenario(spec)
    with pytest.raises(ValueError,match="native ordered fallback also does not reconstruct"):
        _simulate_monthly(spec,grid,stream)
    assert len(calls)==1


def test_row_aware_guard_falls_back_for_small_marginal_despite_global_tolerance(monkeypatch):
    covariance = np.diag([1.,1e-12,0.])
    deliberately_bad = np.diag([1.,np.sqrt(1.5e-12),0.])
    # This would pass a global 1e-12 absolute/scale residual, but fabricates
    # 50% extra variance in the tiny marginal: row-aware guard rejects it.
    assert np.max(abs(deliberately_bad@deliberately_bad.T-covariance))<1e-12
    assert not factor_path._factor_reconstructs_covariance(deliberately_bad,covariance)
    actual_native = factor_path._native_ordered_covariance_factor
    calls=[]
    def track_native(matrix):
        calls.append(matrix.copy())
        return actual_native(matrix)
    monkeypatch.setattr(factor_path,"_python_ordered_covariance_factor",lambda _:deliberately_bad)
    monkeypatch.setattr(factor_path,"_native_ordered_covariance_factor",track_native)
    result = factor_path._ore_exact_covariance_factor(covariance)
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0],covariance)
    np.testing.assert_array_equal(result,actual_native(covariance))
    np.testing.assert_array_equal(result@result.T,covariance)


@pytest.mark.parametrize("ql_failure", ["rejected","bad_factor"])
def test_failed_native_fallback_rejects_instead_of_salvaging(monkeypatch, ql_failure):
    covariance = np.diag([1.,0.])
    bad = np.diag([1.,.01])
    monkeypatch.setattr(factor_path,"_python_ordered_covariance_factor",lambda _:bad)
    def native(matrix):
        np.testing.assert_array_equal(matrix,covariance)
        if ql_failure=="rejected":
            raise RuntimeError("native negative eigenvalue")
        return bad
    monkeypatch.setattr(factor_path,"_native_ordered_covariance_factor",native)
    with pytest.raises(ValueError,match="ORE ordered covariance reconstruction failed.*native ordered fallback"):
        factor_path._ore_exact_covariance_factor(covariance)


def test_irreducible_long_interval_rank_one_rejects_or_reconstructs_only():
    covariance = np.asarray(cross_asset_transition(_spec(long_interval=True),0.,5.).covariance)
    original = factor_path._python_ordered_covariance_factor(covariance)
    if factor_path._factor_reconstructs_covariance(original,covariance):
        np.testing.assert_array_equal(factor_path._ore_exact_covariance_factor(covariance),original)
        return
    try:
        native = factor_path._native_ordered_covariance_factor(covariance)
    except (RuntimeError,ValueError):
        native = None
    if native is None or not factor_path._factor_reconstructs_covariance(native,covariance):
        with pytest.raises(ValueError,match="ORE ordered covariance reconstruction failed"):
            factor_path._ore_exact_covariance_factor(covariance)
    else:
        np.testing.assert_array_equal(factor_path._ore_exact_covariance_factor(covariance),native)


def test_indefinite_covariance_does_not_become_implicit_psd_salvage():
    with pytest.raises(ValueError,match="ORE ordered covariance reconstruction failed"):
        factor_path._ore_exact_covariance_factor(np.array([[1.,1.2],[1.2,1.]]))
