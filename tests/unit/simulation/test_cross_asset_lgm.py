from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths
from ingot.simulation.cross_asset_lgm import (
    CrossAssetLgmSpec, FxLgmFactor, cross_asset_fx_variance,
    cross_asset_fx_variance_coefficients, cross_asset_transition,
)
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGMParams
from ingot.simulation.sobol_bridge import SobolBridgeStream


ASOF = date(2026, 1, 2)


def _curve(currency: str, day_counter: str, rate: float) -> ContinuousCurveView:
    basis = 360.0 if day_counter == "ACT/360" else 365.0
    return ContinuousCurveView(
        ASOF, day_counter, "FlatForward", 3.0, f"synthetic:{currency}",
        lambda day: (day - ASOF).days / basis,
        lambda time: exp(-rate * time),
        ((0.0, 1.0), (3.0, exp(-rate * 3.0))),
    )


def _spec(currencies: tuple[str, str]) -> CrossAssetLgmSpec:
    domestic, foreign = currencies
    params = (
        (domestic, LGMParams((0.6,), (0.012, 0.017), (0.8,), (0.03, 0.05),
            model_reference_date=ASOF, model_day_counter="ACT/360", provenance="synthetic")),
        (foreign, LGMParams((0.9,), (0.016, 0.011), (0.5,), (0.02, 0.04),
            model_reference_date=ASOF, model_day_counter="ACT/365F", provenance="synthetic")),
    )
    curves = (
        (domestic, _curve(domestic, "ACT/360", 0.031)),
        (foreign, _curve(foreign, "ACT/365F", 0.019)),
    )
    correlation = ((1.0, 0.25, -0.1), (0.25, 1.0, 0.15), (-0.1, 0.15, 1.0))
    return CrossAssetLgmSpec(
        domestic, currencies, params, curves,
        (FxLgmFactor(foreign, domestic, (0.7,), (0.13, 0.18)),),
        correlation, "LGM", "Actual/Actual (ISDA)",
    )


def _constant_spec(currencies: tuple[str, ...], alpha_by_currency: dict[str, float],
                   correlations: tuple[tuple[str, str, float], ...] = ()) -> CrossAssetLgmSpec:
    domestic = currencies[0]
    params = tuple((code, LGMParams.constant(alpha_by_currency[code], 0.0,
        model_reference_date=ASOF, model_day_counter="ACT/365F", provenance="manual-test"))
        for code in currencies)
    curves = tuple((code, _curve(code, "ACT/365F", 0.0)) for code in currencies)
    factors = tuple(FxLgmFactor(code, domestic, (), (.1,)) for code in currencies[1:])
    labels = tuple(f"IR:{code}" for code in currencies) + tuple(
        f"FX:{code}{domestic}" for code in currencies[1:])
    matrix = np.eye(len(labels))
    for left, right, rho in correlations:
        i, j = labels.index(left), labels.index(right)
        matrix[i, j] = matrix[j, i] = rho
    return CrossAssetLgmSpec(domestic, currencies, params, curves, factors,
        tuple(map(tuple, matrix)), "LGM", "ACT/365F")


def test_non_eur_fx_orientation_and_currency_relabel_preserve_transition():
    source_named = _spec(("USD", "CAD"))
    relabelled = _spec(("CHF", "AUD"))

    expected_order = ("IR:USD", "IR:CAD", "FX:CADUSD")
    assert source_named.factor_order == expected_order
    assert relabelled.factor_order == ("IR:CHF", "IR:AUD", "FX:AUDCHF")
    moments = cross_asset_transition(source_named, 0.2, 1.3)
    renamed = cross_asset_transition(relabelled, 0.2, 1.3)
    assert moments.mean == pytest.approx(renamed.mean, abs=1e-14)
    assert np.asarray(moments.covariance) == pytest.approx(
        np.asarray(renamed.covariance), abs=1e-14)
    assert np.linalg.eigvalsh(np.asarray(moments.covariance))[0] >= -1e-12
    full_interval = cross_asset_transition(source_named, 0.0, 1.3)
    assert full_interval.covariance[2][2] == pytest.approx(
        cross_asset_fx_variance(source_named, 1.3), abs=0.0)


def test_cross_asset_model_requires_curve_and_model_clocks_to_match_explicitly():
    spec = _spec(("USD", "CAD"))
    wrong_curves = (spec.rate_curves[0], ("CAD", _curve("CAD", "ACT/360", 0.019)))
    with pytest.raises(ValueError, match="clock differs"):
        CrossAssetLgmSpec(spec.domestic_currency, spec.currencies, spec.rate_params,
            wrong_curves, spec.fx_factors, spec.correlation, spec.measure, spec.process_clock)


def test_fx_mean_requires_dated_curves_while_variance_does_not():
    spec = _spec(("USD", "CAD"))
    variance_only = replace(spec, rate_curves=())
    with pytest.raises(ValueError, match="explicit dated curves"):
        cross_asset_transition(variance_only, 0.0, 1.3)
    assert cross_asset_fx_variance(variance_only, 1.3) > 0


def test_precomputed_fx_variance_quadratic_matches_full_kernel_with_irregular_knots():
    spec = _spec(("USD", "CAD"))
    changed_rates = (
        ("USD", replace(spec.rate_params[0][1], alpha_times=(0.27, 0.79),
            alpha_values=(0.011, 0.024, 0.016), kappa_times=(0.19, 0.83),
            kappa_values=(0.3, 0.7, 1.1))),
        ("CAD", replace(spec.rate_params[1][1], alpha_times=(0.41,),
            alpha_values=(0.018, 0.009), kappa_times=(0.31, 0.72),
            kappa_values=(0.2, 0.9, 0.4))),
    )
    for times, values in (
        ((0.23, 0.91), (0.0, 1e-12, 0.27)),
        ((0.23, 0.91), (0.08, 0.31, 0.19)),
    ):
        factor = FxLgmFactor("CAD", "USD", times, values)
        changed = replace(spec, rate_params=changed_rates, fx_factors=(factor,))
        assert changed.correlation[0][2] < 0
        for expiry in (0.05, 0.7, 1.3):
            terms = cross_asset_fx_variance_coefficients(changed, expiry)
            assert any(value < 0 for value in terms.linear)
            exact = cross_asset_fx_variance(changed, expiry)
            assert terms.evaluate(values) == pytest.approx(exact, rel=2e-14, abs=2e-17)
            assert terms.evaluate((0.0, 0.0, 0.0)) >= 0


def test_domestic_fx_drift_uses_h_weighted_ir_correlation():
    independent = _constant_spec(("USD", "CAD"), {"USD": .01, "CAD": .01})
    correlated = _constant_spec(("USD", "CAD"), {"USD": .01, "CAD": .01},
        (("IR:USD", "FX:CADUSD", .5),))
    base = cross_asset_transition(independent, 0.0, 1.0)
    actual = cross_asset_transition(correlated, 0.0, 1.0)
    # ORE integrates rho * H_0(t) * alpha_0 * sigma over [0, 1].
    assert actual.mean[2] - base.mean[2] == pytest.approx(.5 * .01 * .1 * .5, abs=1e-15)


def test_foreign_rate_drift_uses_only_its_ordered_fx_factor_and_reorders():
    def build(currencies):
        return _constant_spec(currencies, {"USD": .01, "CAD": .02, "JPY": .03},
            (("IR:CAD", "FX:JPYUSD", .4),))

    original = build(("USD", "CAD", "JPY"))
    reordered = build(("USD", "JPY", "CAD"))
    original_moments = cross_asset_transition(original, 0.0, 1.0)
    reordered_moments = cross_asset_transition(reordered, 0.0, 1.0)
    assert original_moments.mean[1] == pytest.approx(-.0002, abs=1e-14)
    assert reordered_moments.mean[2] == pytest.approx(-.0002, abs=1e-14)
    original_indices = {factor: i for i, factor in enumerate(original.factor_order)}
    reordered_indices = {factor: i for i, factor in enumerate(reordered.factor_order)}
    for factor in original.factor_order:
        assert original_moments.mean[original_indices[factor]] == pytest.approx(
            reordered_moments.mean[reordered_indices[factor]], abs=1e-14)
    for left in original.factor_order:
        for right in original.factor_order:
            assert original_moments.covariance[original_indices[left]][original_indices[right]] == pytest.approx(
                reordered_moments.covariance[reordered_indices[left]][reordered_indices[right]], abs=1e-14)


def test_seeded_three_currency_paths_are_repeatable_with_nonzero_fx_correlation():
    spec = _constant_spec(("USD", "CAD", "JPY"), {"USD": .01, "CAD": .02, "JPY": .03},
        (("IR:CAD", "FX:JPYUSD", .4), ("IR:USD", "FX:CADUSD", -.2)))
    grid = SimulationGrid((ASOF, date(2026, 7, 2), date(2027, 1, 2)),
        (0.0, .5, 1.0), "ACT/365F")
    def simulate():
        stream = SobolBridgeStream(37, grid.model_times, spec.factor_order,
            tuple(range(8)), "domestic_cross_asset")
        return simulate_cross_asset_paths(spec, grid, stream, 8,
            initial_rate_states={code: 0.0 for code in spec.currencies},
            initial_fx_spots={factor.pair: 1.0 for factor in spec.fx_factors})
    first, second = simulate(), simulate()
    for currency in spec.currencies:
        np.testing.assert_array_equal(first.rate(currency), second.rate(currency))
    for factor in spec.fx_factors:
        np.testing.assert_array_equal(first.fx_log_spot(factor.pair), second.fx_log_spot(factor.pair))
    np.testing.assert_allclose(first.rate("CAD")[:, 0],
        (0.0, -0.00005, -0.0002), rtol=0, atol=1e-16)
    np.testing.assert_allclose(first.fx_log_spot("CADUSD")[:, 0],
        (0.0, -0.00252916666666667, -0.00513333333333333), rtol=0, atol=1e-15)
    np.testing.assert_allclose(first.rate("CAD")[-1, 1:3],
        (-0.01368979500446845, 0.01328979500446845), rtol=0, atol=1e-14)


def test_generic_path_kernel_relabels_currencies_without_changing_seeded_paths():
    grid = SimulationGrid((ASOF, date(2026, 7, 2), date(2027, 4, 2)),
        (0.0, 0.5, 1.25), "Actual/Actual (ISDA)")

    def simulate(currencies):
        spec = _spec(currencies)
        stream = SobolBridgeStream(19, grid.model_times, spec.factor_order,
            tuple(range(8)), "domestic_cross_asset")
        paths = simulate_cross_asset_paths(spec, grid, stream, 6,
            initial_rate_states={code: 0.0 for code in currencies},
            initial_fx_spots={spec.fx_factors[0].pair: 1.37})
        return spec, paths

    source, source_paths = simulate(("USD", "CAD"))
    _, relabelled_paths = simulate(("CHF", "AUD"))
    np.testing.assert_array_equal(source_paths.rate("USD"), relabelled_paths.rate("CHF"))
    np.testing.assert_array_equal(source_paths.rate("CAD"), relabelled_paths.rate("AUD"))
    np.testing.assert_array_equal(source_paths.fx_log_spot("CADUSD"),
                                  relabelled_paths.fx_log_spot("AUDCHF"))
    np.testing.assert_array_equal(source_paths.fx_log_spot("CADUSD")[0],
                                  np.full(6, np.log(1.37)))
    with pytest.raises(ValueError, match="cover the model"):
        simulate_cross_asset_paths(source, source_paths.grid,
            SobolBridgeStream(19, grid.model_times, source.factor_order,
                tuple(range(8)), "domestic_cross_asset"), 4,
            initial_rate_states={"USD": 0.0, "CAD": 0.0}, initial_fx_spots={})


def test_quadrature_shares_only_identical_loading_coordinates(monkeypatch):
    from ingot.simulation.lgm import LGM1F

    spec = _spec(("USD", "CAD"))
    domestic, foreign = (value for _, value in spec.rate_params)
    shared = replace(foreign, kappa_times=domestic.kappa_times, kappa_values=domestic.kappa_values)
    observed = []
    original = LGM1F.H

    def record(self, time):
        if .1 < time < .2:
            observed.append(self.params)
        return original(self, time)

    monkeypatch.setattr(LGM1F, "H", record)

    def sample(other):
        observed.clear()
        model = replace(spec, rate_params=(("USD", domestic), ("CAD", other)))
        result = cross_asset_transition(model, .1, .2)
        return result, set(observed)

    first, seen = sample(shared)
    assert seen == {domestic} and shared.alpha_values != domestic.alpha_values
    for distinct in (foreign, replace(shared, shift=.1), replace(shared, scaling=1.2)):
        _, seen = sample(distinct)
        assert seen == {domestic, distinct}
    assert sample(shared)[0] == first


@pytest.mark.parametrize("size,width", [(5, 3), (6, 1), (9, 3), (10, 4), (19, 3), (9, 9), (7, 0)])
def test_outer_driver_compaction_is_bitwise_dense(size, width):
    from ingot.simulation.cross_asset_lgm import _instantaneous_covariances

    rng = np.random.default_rng(829)
    corr = rng.normal(size=(size, size))
    diffusion = np.zeros((64, size, size))
    for i in range(size):
        count = width if i % 3 else width // 2
        cols = rng.choice(size, count, replace=False)
        diffusion[:, i, cols] = rng.normal(size=(64, count))
    # Some drivers only contribute at the last integration point.
    diffusion[:-1, 1] = -0.0
    dense = np.einsum("nij,jk,nlk->nil", diffusion, corr, diffusion)
    assert _instantaneous_covariances(diffusion, corr).tobytes() == dense.tobytes()
