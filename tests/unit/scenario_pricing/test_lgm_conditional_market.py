from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureScenarioMarket, _GridCurveView, generate_ore_exposure_paths,
)
from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint


_ROOT = Path(__file__).resolve().parents[3]
_ORE_MODEL = (_ROOT / "tests/fixtures/ore_exposure_model/Exposure/Input/"
              "ore_measure_lgm_fixed.xml")
ASOF = date(2024, 1, 1)
DATES = tuple(ASOF + timedelta(days=days) for days in (0, 36, 91, 182))
PROCESS_TIMES = tuple((day - ASOF).days / 360.0 for day in DATES)
PATH_IDS = (17, 23)


class _Curve:
    def __init__(self, rate, *, reference=ASOF, model_clock="ACT/365F"):
        self.reference_date = reference
        self.day_counter = model_clock
        self.interpolation = "flat-continuous"
        self.horizon = 2.0
        self.provenance = f"analytic:{rate}:{model_clock}"
        self.extrapolation_policy = "flat-continuous"
        self.rate = float(rate)

    def time_from_date(self, day):
        return (day - self.reference_date).days / 360.0

    def discount(self, time):
        return float(np.exp(-self.rate * float(time)))

    def instantaneous_forward(self, time):
        return self.rate


def _market():
    grid = SimulationGrid(DATES, PROCESS_TIMES, "ACT/360")
    eur = _Curve(0.021)
    usd = _Curve(0.034)
    usd_projection = _Curve(0.039, model_clock="ACT/360")
    params = {
        "EUR": LGMParams.constant(
            0.012, 0.025, model_reference_date=ASOF,
            model_day_counter="ACT/365F", provenance="manual-EUR-LGM"),
        "USD": LGMParams.constant(
            0.018, 0.031, model_reference_date=ASOF,
            model_day_counter="ACT/365F", provenance="manual-USD-LGM"),
    }
    factor = FxLgmFactor("USD", "EUR", (), (0.12,))
    spec = CrossAssetLgmSpec(
        "EUR", ("EUR", "USD"), tuple(params.items()),
        (("EUR", eur), ("USD", usd)), (factor,),
        ((1.0, 0.1, 0.05), (0.1, 1.0, -0.08), (0.05, -0.08, 1.0)),
        "LGM", "ACT/360")
    rates = {
        "EUR": np.array([[0.0, 0.0], [0.011, -0.008], [0.019, -0.014], [0.025, -0.02]]),
        "USD": np.array([[0.0, 0.0], [-0.009, 0.014], [-0.016, 0.024], [-0.022, 0.03]]),
    }
    fx = {"USDEUR": np.array([[0.91, 0.91], [0.925, 0.897], [0.94, 0.88], [0.95, 0.86]])}
    numeraires = {}
    for currency, curve in (("EUR", eur), ("USD", usd)):
        model = LGM1F(params[currency])
        values = np.vstack([model.numeraire(t, rates[currency][row], curve)
                            for row, t in enumerate(PROCESS_TIMES)])
        numeraires[currency] = values / values[0].copy()
    curve_ids = {
        "EUR": curve_fingerprint(eur, DATES, PROCESS_TIMES),
        "USD": curve_fingerprint(usd, DATES, PROCESS_TIMES),
        "Yield/USD/USD3M": curve_fingerprint(usd_projection, DATES, PROCESS_TIMES),
    }
    identity = ScenarioIdentity("lgm-market-test", "EUR", "EUR", "LGM", ASOF,
                                "ACT/360", PATH_IDS)
    paths = ScenarioPaths(
        rates, fx, numeraires, grid, PATH_IDS, "EUR", "EUR", "LGM", identity,
        {currency: parameter_fingerprint(value) for currency, value in params.items()},
        "analytic-cross-asset-spec", curve_ids, _grid_fingerprint(grid))
    market = LgmScenarioMarket(
        paths, spec,
        {"EUR": LgmCurveBinding("EUR", "EUR", eur),
         "USD": LgmCurveBinding("USD", "USD", usd)},
        {"USD-LIBOR-3M": LgmCurveBinding("USD", "Yield/USD/USD3M", usd_projection)})
    return market, params, (eur, usd, usd_projection)


def test_conditional_bond_uses_native_process_time_and_keeps_model_clock_separate():
    market, params, curves = _market()
    eur = LGM1F(params["EUR"])
    row, maturity_row = 1, 3
    t, maturity = PROCESS_TIMES[row], PROCESS_TIMES[maturity_row]
    state = market.paths.rate_states["EUR"][row]
    h_t, h_T = eur.H(t), eur.H(maturity)
    expected = (curves[0].discount(maturity) / curves[0].discount(t)
                * np.exp(-(h_T - h_t) * state
                         - 0.5 * (h_T**2 - h_t**2) * eur.zeta(t)))
    np.testing.assert_allclose(market.conditional_bond("EUR", DATES[row], DATES[maturity_row]),
                               expected, rtol=0, atol=1e-14)
    assert market.process_time(DATES[1]) == pytest.approx(36 / 360)
    assert market.model_time("EUR", DATES[1]) == pytest.approx(36 / 365)
    assert market.process_clock == "ACT/360"


def test_projection_forwards_fx_orientation_and_fx_forward_use_moved_curves():
    market, _params, _curves = _market()
    row, value_row, end_row = 1, 2, 3
    forward = market.forward_rate("USD-LIBOR-3M", DATES[row], DATES[value_row],
                                  DATES[end_row], 0.25)
    start = market.conditional_bond(
        "USD", DATES[row], DATES[value_row],
        curve=market.projection_curves["USD-LIBOR-3M"].curve)
    end = market.conditional_bond(
        "USD", DATES[row], DATES[end_row],
        curve=market.projection_curves["USD-LIBOR-3M"].curve)
    np.testing.assert_allclose(forward, (start / end - 1) / 0.25, rtol=0, atol=1e-14)
    spot = market.fx_spot("USD", "EUR", DATES[row])
    np.testing.assert_allclose(market.fx_spot("EUR", "USD", DATES[row]), 1 / spot,
                               rtol=0, atol=1e-14)
    expected_fx_forward = (spot * market.conditional_bond("USD", DATES[row], DATES[end_row])
                           / market.conditional_bond("EUR", DATES[row], DATES[end_row]))
    np.testing.assert_allclose(market.fx_forward("USD", "EUR", DATES[row], DATES[end_row]),
                               expected_fx_forward, rtol=0, atol=1e-14)


def test_raw_cashflow_mark_is_separate_from_single_native_lgm_deflation():
    market, _params, _curves = _market()
    amount = np.array([1_250_000.0, -875_000.0])
    row, pay = 1, 3
    bond = market.conditional_bond("USD", DATES[row], DATES[pay])
    conversion = market.fx_spot("USD", "EUR", DATES[row])
    raw = market.cashflow_mark("USD", amount, DATES[row], DATES[pay])
    np.testing.assert_allclose(raw, amount * bond * conversion, rtol=0, atol=1e-9)
    np.testing.assert_allclose(market.deflate(raw, DATES[row]),
                               raw / market.paths.numeraires["EUR"][row],
                               rtol=0, atol=1e-12)
    assert np.array_equal(market.cashflow_mark("USD", amount, DATES[pay], DATES[pay]),
                          np.zeros(2))


def test_lgm_market_rejects_ba_paths_changed_curves_and_missing_exact_dates():
    market, params, curves = _market()
    wrong_identity = replace(market.paths.identity, measure="DOMESTIC_BANK_ACCOUNT")
    wrong_paths = replace(market.paths, measure="DOMESTIC_BANK_ACCOUNT", identity=wrong_identity)
    with pytest.raises(ValueError, match="ordered LGM path/model identity"):
        LgmScenarioMarket(wrong_paths, market.spec, market.discount_curves,
                          market.projection_curves)

    altered_eur = _Curve(0.022)
    altered_spec = replace(market.spec, rate_curves=(("EUR", altered_eur), ("USD", curves[1])))
    with pytest.raises(ValueError, match="discount curve differs"):
        LgmScenarioMarket(market.paths, altered_spec, market.discount_curves,
                          market.projection_curves)

    with pytest.raises(ValueError, match="exact scenario grid"):
        market.conditional_bond("USD", DATES[1] + timedelta(days=1), DATES[3])
    assert params["EUR"].model_day_counter == "ACT/365F"


def test_native_ore_lgm_path_adapter_binds_to_conditional_market_views():
    source = load_ore_exposure_model(_ORE_MODEL)
    asof = ql.Date(source.asof.day, source.asof.month, source.asof.year)
    day_counter = ql.ActualActual(ql.ActualActual.ISDA)
    discount_refs = {reference for _, reference in (
        *source.model_discount_references, *source.scenario_discount_references)}
    forward_refs = {reference for _, reference in source.forward_references}
    all_refs = discount_refs | forward_refs
    source_curves = {
        reference: ql.FlatForward(asof, 0.02 + i * 0.001, day_counter, ql.Continuous)
        for i, reference in enumerate(sorted(all_refs))
    }
    spots = {binding.source_reference: value for binding, value in zip(
        source.fx_spot_bindings, (1.12, 0.82, 1.10, 130.0), strict=True)}
    references = all_refs | set(spots)
    role_configurations = {
        role: resolved.selected_configuration
        for role, resolved in source.market_roles.items()
    }
    object_provenance = {reference: f"analytic-source:{reference}" for reference in references}
    ore_market = OreExposureScenarioMarket(
        source.asof,
        {reference: source_curves[reference] for reference in discount_refs},
        {reference: source_curves[reference] for reference in forward_refs},
        spots, role_configurations, object_provenance,
        {"test_market": sha256(b"synthetic curves; source XML remains the fixture").hexdigest()},
    )
    generated = generate_ore_exposure_paths(source, ore_market, path_count=4)
    params = dict(source.rate_params)
    discount_views = {
        currency: _GridCurveView(
            reference, ore_market.discount_curves[reference], source,
            object_provenance[reference], model_day_counter=params[currency].model_day_counter)
        for currency, reference in source.model_discount_references
    }
    cross = source.model.cross_asset
    spec = CrossAssetLgmSpec(
        cross.domestic_currency, cross.currencies, source.rate_params,
        tuple((currency, discount_views[currency]) for currency in cross.currencies),
        source.fx_factors, cross.correlation, cross.measure, source.grid.model_clock,
    )
    index, projection_reference = source.forward_references[0]
    projection_view = _GridCurveView(
        projection_reference, ore_market.forward_curves[projection_reference], source,
        object_provenance[projection_reference])
    scenario_discount_views = {
        currency: (reference, _GridCurveView(reference, ore_market.discount_curves[reference], source,
            object_provenance[reference]))
        for currency, reference in source.scenario_discount_references
    }
    market = LgmScenarioMarket(
        generated.scenarios, spec,
        {currency: LgmCurveBinding(currency, reference, view)
         for currency, (reference, view) in scenario_discount_views.items()},
        {index: LgmCurveBinding("EUR", projection_reference, projection_view)},
    )
    value_date, maturity_date = source.grid.calendar_dates[1:3]
    bond = market.conditional_bond("EUR", value_date, maturity_date)
    assert bond.shape == (4,)
    assert np.isfinite(bond).all() and np.all(bond > 0)
    assert market.process_time(value_date) == source.grid.model_times[1]
    assert market.deflate(bond, value_date).shape == (4,)
