"""Independent transition checks against the pinned ORE exact LGM process."""
from __future__ import annotations

from datetime import date, timedelta
from math import exp, expm1, log, sqrt

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.simulation.cross_asset_lgm import (
    CrossAssetLgmSpec,
    FxLgmFactor,
    cross_asset_transition,
)
from ingot.simulation.cross_asset_paths import (
    _ore_exact_covariance_factor,
    simulate_cross_asset_paths,
)
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha
from ingot.simulation.sobol_bridge import SobolBridgeStream


ASOF = date(2026, 1, 2)
CCYS = ("EUR", "USD", "GBP", "CHF", "JPY")
ORDER = tuple(f"IR:{ccy}" for ccy in CCYS) + tuple(
    f"FX:{ccy}EUR" for ccy in CCYS[1:])


def _curve(currency: str, rate: float) -> ContinuousCurveView:
    return ContinuousCurveView(
        ASOF,
        "ACT/365F",
        "LogLinear",
        3.0,
        f"source-check:{currency}",
        lambda value_date: (value_date - ASOF).days / 365.0,
        lambda time: exp(-rate * time),
        ((0.0, 1.0), (3.0, exp(-rate * 3.0))),
    )


def _spec(*, zero_fx_vol: bool = False) -> CrossAssetLgmSpec:
    params = []
    curves = []
    for index, currency in enumerate(CCYS):
        alpha_values = ((0.010 + 0.001 * index, 0.007 + 0.0007 * index,
                         0.012 + 0.0005 * index) if index == 0 or not zero_fx_vol
                        else (0.0, 0.0, 0.0))
        params.append((currency, LGMParams(
            (0.37 + 0.01 * index, 1.09 + 0.02 * index),
            alpha_values,
            (0.53 + 0.01 * index, 1.21 + 0.02 * index),
            (0.025 + 0.003 * index, 0.07 + 0.004 * index, 0.035 + 0.002 * index),
            scaling=1.0 + 0.05 * index,
            model_reference_date=ASOF,
            model_day_counter="ACT/365F",
            provenance=f"pinned-source-equation-check:{currency}",
        )))
        curves.append((currency, _curve(currency, 0.012 + 0.003 * index)))

    factors = tuple(FxLgmFactor(
        currency,
        "EUR",
        (0.61 + 0.01 * index, 1.36 + 0.02 * index),
        (0.0, 0.0, 0.0) if zero_fx_vol else
        (0.075 + 0.008 * index, 0.11 + 0.006 * index, 0.085 + 0.005 * index),
    ) for index, currency in enumerate(CCYS[1:]))

    dimension = len(CCYS) + len(factors)
    lower = np.eye(dimension)
    for row in range(dimension):
        for column in range(row):
            lower[row, column] = 0.0125 * ((row + 2 * column) % 5 - 2)
    raw_correlation = lower @ lower.T
    scales = np.sqrt(np.diag(raw_correlation))
    correlation = raw_correlation / np.outer(scales, scales)
    if zero_fx_vol:
        # An admissible semidefinite model: all FX shocks are rate-driven.
        correlation = np.eye(dimension)

    return CrossAssetLgmSpec(
        "EUR",
        CCYS,
        tuple(params),
        tuple(curves),
        factors,
        tuple(map(tuple, correlation)),
        "LGM",
        "ACT/365F",
    )


def _source_bucket(knots: tuple[float, ...], values: tuple[float, ...], time: float) -> float:
    return values[int(np.searchsorted(knots, time, side="right"))]


def _source_alpha(params: LGMParams, time: float) -> float:
    return _source_bucket(params.alpha_times, params.alpha_values, time) / params.scaling


def _source_zeta(params: LGMParams, time: float) -> float:
    edges = sorted({0.0, time, *(knot for knot in params.alpha_times if 0.0 < knot < time)})
    variance = 0.0
    for left, right in zip(edges, edges[1:]):
        alpha = _source_bucket(params.alpha_times, params.alpha_values, left)
        variance += alpha * alpha * (right - left)
    return variance / (params.scaling * params.scaling)


def _source_h(params: LGMParams, time: float) -> float:
    edges = sorted({0.0, time, *(knot for knot in params.kappa_times if 0.0 < knot < time)})
    integral_kappa = 0.0
    loading = 0.0
    for left, right in zip(edges, edges[1:]):
        kappa = _source_bucket(params.kappa_times, params.kappa_values, left)
        width = right - left
        unit_loading = width if abs(kappa) < 1e-14 else -expm1(-kappa * width) / kappa
        loading += exp(-integral_kappa) * unit_loading
        integral_kappa += kappa * width
    return params.shift + params.scaling * loading


def _integrate(spec: CrossAssetLgmSpec, start: float, end: float, function) -> float:
    if start == end:
        return 0.0
    edges = {start, end}
    for _, params in spec.rate_params:
        edges.update(knot for knot in (*params.alpha_times, *params.kappa_times)
                     if start < knot < end)
    for factor in spec.fx_factors:
        edges.update(knot for knot in factor.sigma_times if start < knot < end)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    total = 0.0
    ordered = sorted(edges)
    for left, right in zip(ordered, ordered[1:]):
        midpoint, half_width = 0.5 * (left + right), 0.5 * (right - left)
        total += half_width * sum(
            float(weight) * function(float(midpoint + half_width * node))
            for node, weight in zip(nodes, weights, strict=True)
        )
    return total


def _source_transition(spec: CrossAssetLgmSpec, start: float, end: float):
    """Evaluate CrossAssetAnalytics expectation and covariance equations."""
    currencies = spec.currencies
    params = dict(spec.rate_params)
    curves = dict(spec.rate_curves)
    correlation = np.asarray(spec.correlation)
    n_rates, n_fx = len(currencies), len(spec.fx_factors)
    dimension = n_rates + n_fx

    def h(currency: str, time: float) -> float:
        return _source_h(params[currency], time)

    def alpha(currency: str, time: float) -> float:
        return _source_alpha(params[currency], time)

    def sigma(index: int, time: float) -> float:
        factor = spec.fx_factors[index]
        return _source_bucket(factor.sigma_times, factor.sigma_values, time)

    covariance = np.zeros((dimension, dimension))
    ordered_edges = {start, end}
    for _, value in spec.rate_params:
        ordered_edges.update(knot for knot in (*value.alpha_times, *value.kappa_times)
                             if start < knot < end)
    for factor in spec.fx_factors:
        ordered_edges.update(knot for knot in factor.sigma_times if start < knot < end)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    ordered_edges = sorted(ordered_edges)
    for left, right in zip(ordered_edges, ordered_edges[1:]):
        midpoint, half_width = 0.5 * (left + right), 0.5 * (right - left)
        for node, weight in zip(nodes, weights, strict=True):
            time = float(midpoint + half_width * node)
            diffusion = np.zeros((dimension, dimension))
            for index, currency in enumerate(currencies):
                diffusion[index, index] = alpha(currency, time)
            for index, factor in enumerate(spec.fx_factors):
                foreign = currencies.index(factor.base_currency)
                row = n_rates + index
                diffusion[row, 0] = (h(currencies[0], end) - h(currencies[0], time)) * alpha(currencies[0], time)
                diffusion[row, foreign] = -(h(factor.base_currency, end) - h(factor.base_currency, time)) * alpha(factor.base_currency, time)
                diffusion[row, n_rates + index] = sigma(index, time)
            covariance += (half_width * float(weight)
                           * diffusion @ correlation @ diffusion.T)

    means = np.zeros(dimension)
    for index in range(1, n_rates):
        fx_index = index - 1
        foreign = currencies[index]
        means[index] = _integrate(spec, start, end, lambda time: (
            -h(foreign, time) * alpha(foreign, time) ** 2
            + correlation[0, index] * h(currencies[0], time)
              * alpha(currencies[0], time) * alpha(foreign, time)
            - correlation[index, n_rates + fx_index]
              * alpha(foreign, time) * sigma(fx_index, time)
        ))

    for index, factor in enumerate(spec.fx_factors):
        foreign = factor.base_currency
        foreign_index = currencies.index(foreign)
        domestic = currencies[0]
        h_dom_start, h_dom_end = h(domestic, start), h(domestic, end)
        h_for_start, h_for_end = h(foreign, start), h(foreign, end)
        rho_df = correlation[0, foreign_index]
        rho_dx = correlation[0, n_rates + index]
        rho_fx = correlation[foreign_index, n_rates + index]
        int_sigma2 = _integrate(spec, start, end, lambda time: sigma(index, time) ** 2)
        int_h2_dom = _integrate(spec, start, end, lambda time: (
            h(domestic, time) ** 2 * alpha(domestic, time) ** 2))
        int_h2_for = _integrate(spec, start, end, lambda time: (
            h(foreign, time) ** 2 * alpha(foreign, time) ** 2))
        int_h_self = _integrate(spec, start, end, lambda time: (
            h(foreign, time) * alpha(foreign, time) ** 2))
        int_h_rate_pair = _integrate(spec, start, end, lambda time: (
            h(domestic, time) * alpha(domestic, time) * alpha(foreign, time)))
        int_rate_sigma = _integrate(spec, start, end, lambda time: (
            alpha(foreign, time) * sigma(index, time)))
        int_h_pair = _integrate(spec, start, end, lambda time: (
            h(domestic, time) * h(foreign, time) * alpha(domestic, time) * alpha(foreign, time)))
        int_h_rate_sigma_for = _integrate(spec, start, end, lambda time: (
            h(foreign, time) * alpha(foreign, time) * sigma(index, time)))
        int_h_rate_sigma_dom = _integrate(spec, start, end, lambda time: (
            h(domestic, time) * alpha(domestic, time) * sigma(index, time)))
        carry = log(
            curves[foreign].discount(end) / curves[foreign].discount(start)
            * curves[domestic].discount(start) / curves[domestic].discount(end)
        )
        mean = carry - 0.5 * int_sigma2
        mean += 0.5 * (
            h_dom_end**2 * _source_zeta(params[domestic], end)
            - h_dom_start**2 * _source_zeta(params[domestic], start)
            - int_h2_dom
        )
        mean -= 0.5 * (
            h_for_end**2 * _source_zeta(params[foreign], end)
            - h_for_start**2 * _source_zeta(params[foreign], start)
            - int_h2_for
        )
        mean += rho_dx * int_h_rate_sigma_dom
        mean -= h_for_end * (
            -int_h_self + rho_df * int_h_rate_pair - rho_fx * int_rate_sigma)
        mean += (
            -int_h2_for + rho_df * int_h_pair - rho_fx * int_h_rate_sigma_for)
        means[n_rates + index] = mean

    return means, covariance


def _source_cholesky(matrix: np.ndarray) -> np.ndarray:
    """Literal lower-triangular algorithm in QuantLib CholeskyDecomposition."""
    size = matrix.shape[0]
    result = np.zeros((size, size))
    zero_tolerance = (42.0 * np.finfo(float).eps) ** 2
    for i in range(size):
        for j in range(i, size):
            value = float(matrix[i, j])
            for k in range(i):
                value -= result[i, k] * result[j, k]
            if i == j:
                result[i, i] = sqrt(max(value, 0.0))
            elif result[i, i] == 0.0 or abs(result[i, i]) < zero_tolerance:
                result[j, i] = 0.0
            else:
                result[j, i] = value / result[i, i]
    return result


def _path_reference(spec, grid, stream, path_count):
    draws = stream.draws(path_count=path_count)
    rate_states = np.zeros((len(CCYS), len(grid.model_times), path_count))
    fx_states = np.zeros((len(spec.fx_factors), len(grid.model_times), path_count))
    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        mean, covariance = _source_transition(spec, start, end)
        innovation = _source_cholesky(covariance) @ draws[step]
        rate_states[:, step + 1] = rate_states[:, step] + mean[:len(CCYS), None] + innovation[:len(CCYS)]
        for index, factor in enumerate(spec.fx_factors):
            domestic_change = (_source_h(dict(spec.rate_params)["EUR"], end)
                               - _source_h(dict(spec.rate_params)["EUR"], start))
            foreign_params = dict(spec.rate_params)[factor.base_currency]
            foreign_change = _source_h(foreign_params, end) - _source_h(foreign_params, start)
            row = len(CCYS) + index
            fx_states[index, step + 1] = (
                fx_states[index, step] + mean[row]
                + domestic_change * rate_states[0, step]
                - foreign_change * rate_states[CCYS.index(factor.base_currency), step]
                + innovation[row]
            )
    return rate_states, fx_states


def _path_with_source_factor(spec, grid, stream, path_count):
    """Hold kernel moments fixed and independently apply ORE's factor update."""
    draws = stream.draws(path_count=path_count)
    rate_states = np.zeros((len(CCYS), len(grid.model_times), path_count))
    fx_states = np.zeros((len(spec.fx_factors), len(grid.model_times), path_count))
    params = dict(spec.rate_params)
    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        moments = cross_asset_transition(spec, start, end)
        innovation = _source_cholesky(np.asarray(moments.covariance)) @ draws[step]
        mean = np.asarray(moments.mean)
        rate_states[:, step + 1] = rate_states[:, step] + mean[:len(CCYS), None] + innovation[:len(CCYS)]
        for index, factor in enumerate(spec.fx_factors):
            domestic_change = _source_h(params["EUR"], end) - _source_h(params["EUR"], start)
            foreign_params = params[factor.base_currency]
            foreign_change = _source_h(foreign_params, end) - _source_h(foreign_params, start)
            row = len(CCYS) + index
            fx_states[index, step + 1] = (
                fx_states[index, step] + mean[row]
                + domestic_change * rate_states[0, step]
                - foreign_change * rate_states[CCYS.index(factor.base_currency), step]
                + innovation[row]
            )
    return rate_states, fx_states


def test_five_currency_moments_and_states_follow_pinned_ore_exact_lgm_equations():
    spec = _spec()
    assert spec.factor_order == ORDER
    for currency, value in spec.rate_params:
        model = LGM1F(value)
        for time in (0.0, 0.21, 0.37, 0.91, 1.48, 2.15):
            assert model.H(time) == pytest.approx(_source_h(value, time), abs=2e-15)
            assert model.zeta(time) == pytest.approx(_source_zeta(value, time), abs=2e-15)
            assert effective_alpha(value, time) == pytest.approx(_source_alpha(value, time), abs=0.0)

    intervals = ((0.0, 0.21), (0.21, 0.91), (1.48, 2.15))
    for start, end in intervals:
        expected_mean, expected_covariance = _source_transition(spec, start, end)
        actual = cross_asset_transition(spec, start, end)
        np.testing.assert_allclose(actual.mean, expected_mean, rtol=0.0, atol=2e-12)
        np.testing.assert_allclose(actual.covariance, expected_covariance,
                                   rtol=0.0, atol=2e-12)
        factor = _ore_exact_covariance_factor(np.asarray(actual.covariance))
        source_factor = _source_cholesky(np.asarray(actual.covariance))
        np.testing.assert_array_equal(factor, source_factor)
        np.testing.assert_allclose(factor @ factor.T, actual.covariance,
                                   rtol=2e-13, atol=2e-15)

    dates = tuple(ASOF + timedelta(days=round(time * 365.0))
                  for time in (0.0, 0.21, 0.91, 2.15))
    grid = SimulationGrid(dates, (0.0, 0.21, 0.91, 2.15), "ACT/365F")
    stream = SobolBridgeStream(42, grid.model_times, spec.factor_order,
                               tuple(range(16)), "domestic_cross_asset")
    actual_paths = simulate_cross_asset_paths(
        spec, grid, stream, 8,
        initial_rate_states={currency: 0.0 for currency in spec.currencies},
        initial_fx_spots={factor.pair: 1.0 + 0.1 * index
                          for index, factor in enumerate(spec.fx_factors)},
    )
    source_rates, source_fx = _path_reference(spec, grid, stream, 8)
    for index, currency in enumerate(spec.currencies):
        np.testing.assert_allclose(actual_paths.rate(currency), source_rates[index],
                                   rtol=0.0, atol=4e-12)
    for index, factor in enumerate(spec.fx_factors):
        expected = source_fx[index] + log(1.0 + 0.1 * index)
        np.testing.assert_allclose(actual_paths.fx_log_spot(factor.pair), expected,
                                   rtol=0.0, atol=4e-12)


def test_flexible_cholesky_matches_ore_coordinates_on_singular_transitions():
    spec = _spec(zero_fx_vol=True)
    grid = SimulationGrid(
        (ASOF, ASOF + timedelta(days=91), ASOF + timedelta(days=365)),
        (0.0, 0.25, 1.0),
        "ACT/365F",
    )
    stream = SobolBridgeStream(19, grid.model_times, spec.factor_order,
                               tuple(range(8)), "domestic_cross_asset")
    _, source_covariance = _source_transition(spec, 0.0, 0.25)
    source_factor = _source_cholesky(source_covariance)
    actual_factor = _ore_exact_covariance_factor(source_covariance)
    np.testing.assert_array_equal(actual_factor, source_factor)
    assert actual_factor.shape == (len(ORDER), len(ORDER))
    assert np.count_nonzero(np.diag(actual_factor) == 0.0) >= len(spec.fx_factors)
    assert np.linalg.matrix_rank(source_covariance, tol=1e-14) < len(ORDER)
    eigenvalues, eigenvectors = np.linalg.eigh(source_covariance)
    active = eigenvalues > 1e-13 * max(float(np.max(np.abs(eigenvalues))), 1e-300)
    spectral_factor = eigenvectors[:, active] * np.sqrt(eigenvalues[active])
    draws = stream.draws(path_count=8)[0]
    old_spectral_innovations = spectral_factor @ draws[:np.count_nonzero(active)]
    source_innovations = source_factor @ draws
    assert np.max(np.abs(old_spectral_innovations - source_innovations)) > 1e-8

    paths = simulate_cross_asset_paths(
        spec, grid, stream, 8,
        initial_rate_states={currency: 0.0 for currency in spec.currencies},
        initial_fx_spots={factor.pair: 1.0 for factor in spec.fx_factors},
    )
    expected_rates, expected_fx = _path_with_source_factor(spec, grid, stream, 8)
    for index, currency in enumerate(spec.currencies):
        np.testing.assert_allclose(paths.rate(currency), expected_rates[index],
                                   rtol=0.0, atol=3e-12)
    for index, factor in enumerate(spec.fx_factors):
        np.testing.assert_allclose(paths.fx_log_spot(factor.pair), expected_fx[index],
                                   rtol=0.0, atol=3e-12)


def test_native_lgm_numeraire_formula_is_checked_separately_from_index_curves():
    spec = _spec()
    grid = SimulationGrid(
        (ASOF, ASOF + timedelta(days=77), ASOF + timedelta(days=332),
         ASOF + timedelta(days=785)),
        (0.0, 0.21, 0.91, 2.15),
        "ACT/365F",
    )
    stream = SobolBridgeStream(42, grid.model_times, spec.factor_order,
                               tuple(range(8)), "domestic_cross_asset")
    paths = simulate_cross_asset_paths(
        spec, grid, stream, 8,
        initial_rate_states={currency: 0.0 for currency in spec.currencies},
        initial_fx_spots={factor.pair: 1.0 for factor in spec.fx_factors},
    )
    params = dict(spec.rate_params)[spec.domestic_currency]
    curve = dict(spec.rate_curves)[spec.domestic_currency]
    model = LGM1F(params)
    for date_index in (1, 2, 3):
        time = grid.model_times[date_index]
        state = paths.rate(spec.domestic_currency)[date_index]
        expected = np.exp(
            _source_h(params, time) * state
            + 0.5 * _source_h(params, time) ** 2 * _source_zeta(params, time)
        ) / curve.discount(time)
        np.testing.assert_allclose(model.numeraire(time, state, curve), expected,
                                   rtol=2e-15, atol=0.0)



@pytest.mark.parametrize("count", [1025, 2048])
@pytest.mark.parametrize("width", [127, 256, 257])
def test_explicit_global_path_slab_preserves_factor_and_numeraire_bits(count, width):
    spec = _spec()
    dates = tuple(ASOF + timedelta(days=round(time * 365.0))
                  for time in (0.0, .21, .91, 2.15))
    grid = SimulationGrid(dates, (0.0, .21, .91, 2.15), "ACT/365F")
    stream = SobolBridgeStream(42, grid.model_times, spec.factor_order,
                               tuple(range(count)), "domestic_cross_asset")
    initial = dict(initial_rate_states={currency: 0.0 for currency in spec.currencies},
                   initial_fx_spots={factor.pair: 1.0 + .1 * index
                                     for index, factor in enumerate(spec.fx_factors)})
    full = simulate_cross_asset_paths(spec, grid, stream, count, **initial)
    models = {code: LGM1F(params) for code, params in spec.rate_params}
    curves = dict(spec.rate_curves)
    for start in range(0, count, width):
        size = min(width, count-start)
        part = simulate_cross_asset_paths(
            spec, grid, stream, size, path_start=start, global_path_count=count, **initial)
        ids = full.path_ids[start:start+size]
        assert part.path_ids == ids
        for code in spec.currencies:
            expected = full.rate(code)
            actual = part.rate(code)
            assert actual.tobytes() == expected[:, start:start+size].tobytes()
            for i, time in enumerate(grid.model_times):
                expected_n = models[code].numeraire(time, expected[i], curves[code])
                actual_n = models[code].numeraire(time, actual[i], curves[code])
                assert actual_n.tobytes() == expected_n[start:start+size].tobytes()
        for factor in spec.fx_factors:
            expected = full.fx_log_spot(factor.pair)
            actual = part.fx_log_spot(factor.pair)
            assert actual.tobytes() == expected[:, start:start+size].tobytes()
            assert np.exp(actual).tobytes() == np.exp(expected)[:, start:start+size].tobytes()


@pytest.mark.parametrize("width", [127, 256, 257])
def test_forward_path_slab_iterator_prepares_each_transition_once(width, monkeypatch):
    from ingot.simulation import cross_asset_paths as module
    spec = _spec()
    grid = SimulationGrid(
        (ASOF, ASOF + timedelta(days=77), ASOF + timedelta(days=332)),
        (0.0, .21, .91), "ACT/365F")
    count = 1025
    stream = SobolBridgeStream(42, grid.model_times, spec.factor_order,
                               tuple(range(count + 5)), "domestic_cross_asset")
    initial = dict(initial_rate_states={currency: 0.0 for currency in spec.currencies},
                   initial_fx_spots={factor.pair: 1.0 + .1 * index
                                     for index, factor in enumerate(spec.fx_factors)})
    full = module.simulate_cross_asset_paths(spec, grid, stream, count, **initial)
    calls = []
    original = module.cross_asset_transition
    def counted(*args, **kwargs):
        calls.append(args[1:])
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "cross_asset_transition", counted)
    start = 0
    for part in module.iter_cross_asset_path_slabs(spec, grid, stream, count, width, **initial):
        stop = min(count, start + width)
        assert part.path_ids == full.path_ids[start:stop]
        for code, state in part.rate_states:
            assert state.tobytes() == full.rate(code)[:, start:stop].tobytes()
        for pair, logs in part.fx_log_spots:
            assert logs.tobytes() == full.fx_log_spot(pair)[:, start:stop].tobytes()
        # A consumer changing the original mappings cannot change later slabs.
        initial["initial_rate_states"][spec.currencies[0]] = 7.0
        start = stop
    assert start == count
    assert calls == list(zip(grid.model_times, grid.model_times[1:]))
