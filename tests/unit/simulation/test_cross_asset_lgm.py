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
    cross_asset_transition,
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
