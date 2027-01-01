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
from ingot.market_builders.scenario_curve_grid import ScenarioCurveGrid
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_option
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.products.fx_option import FxOptionContract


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


def test_lgm_fx_option_preserves_position_and_unpaid_premium_lifecycle():
    market, _params, _curves = _market()
    expiry, premium_date = DATES[1], DATES[2]
    long = FxOptionContract(
        "long", expiry, "Call", "EUR", 1_000_000.0, "USD", 1_100_000.0,
    )
    short = replace(long, trade_id="short", position=-1)
    stddev = lambda today, exercise, _strike: 0.12 * np.sqrt(
        max(0.0, (exercise-today).days/365.0))
    long_marks = price_lgm_fx_option(long, market, stddev)
    short_marks = price_lgm_fx_option(short, market, stddev)
    assert np.allclose(short_marks, -long_marks, rtol=0, atol=1e-12)

    expired = FxOptionContract(
        "expired-premium", ASOF-timedelta(days=1), "Call", "EUR", 1_000_000.0,
        "USD", 1_000_000.0, premium_amount=10_000.0,
        premium_currency="EUR", premium_pay_date=premium_date,
    )
    assert expired.maturity == premium_date
    premium_marks = price_lgm_fx_option(expired, market, stddev)
    assert premium_marks[0, 0] == pytest.approx(
        market.cashflow_mark("EUR", -10_000.0, ASOF, premium_date)[0], abs=1e-12)
    assert np.count_nonzero(premium_marks[DATES.index(premium_date)]) == 0

    same_day = replace(expired, trade_id="same-day", premium_pay_date=ASOF)
    same_day_marks = price_lgm_fx_option(same_day, market, stddev)
    assert np.count_nonzero(same_day_marks) == 0


def test_lgm_fx_option_expiry_need_not_be_an_exact_path_date():
    market, _params, _curves = _market()
    expiry = ASOF + timedelta(days=30)  # between the first two path dates
    contract = FxOptionContract(
        "off-grid-expiry", expiry, "Call", "EUR", 1_000_000.0,
        "USD", 1_100_000.0,
    )
    stddev = lambda today, exercise, _strike: 0.12 * np.sqrt(
        max(0.0, (exercise-today).days/365.0))
    marks = price_lgm_fx_option(contract, market, stddev)
    assert np.all(np.isfinite(marks))
    assert np.count_nonzero(marks[0]) > 0
    assert np.count_nonzero(marks[1:]) == 0


class _QuantLibCurveView:
    """Small dated source-curve view for moving-grid acceptance tests."""

    def __init__(self, reference, term_structure):
        self.reference_date = ASOF
        self.day_counter = "ACT/365F"
        self.interpolation = f"{type(term_structure).__name__}:{term_structure.dayCounter().name()}"
        self.horizon = 10.0
        self.provenance = f"moving-grid-test:{reference}"
        self.extrapolation_policy = "source-curve-extrapolation"
        self.reference = reference
        self.term_structure = term_structure

    def time_from_date(self, value_date):
        return (value_date - self.reference_date).days / 360.0

    def discount(self, time):
        return float(self.term_structure.discount(
            time, self.term_structure.allowsExtrapolation()))

    def discount_at_date(self, value_date):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        return float(self.term_structure.discount(
            qdate, self.term_structure.allowsExtrapolation()))

    def instantaneous_forward(self, _time):
        return 0.02


def _nonflat_ql_curve(rate, day_counter):
    asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    dates = [asof + ql.Period(token)
             for token in ("3M", "6M", "1Y", "2Y", "5Y", "10Y")]
    dates.insert(0, asof)
    discounts = [1.0]
    for value_date in dates[1:]:
        t = day_counter.yearFraction(asof, value_date)
        discounts.append(float(np.exp(-rate * t - 0.0017 * t * t)))
    curve = ql.DiscountCurve(dates, discounts, day_counter)
    curve.enableExtrapolation()
    return curve


def _market_with_moving_grid(grid):
    base, params, _ = _market()
    raw_terms = {
        "EUR": _nonflat_ql_curve(0.019, ql.Actual365Fixed()),
        "USD": _nonflat_ql_curve(0.037, ql.Actual360()),
        "USD-LIBOR-3M": _nonflat_ql_curve(0.043, ql.Actual365Fixed()),
    }
    views = {key: _QuantLibCurveView(key, term)
             for key, term in raw_terms.items()}
    curve_fingerprints = dict(base.paths.curve_fingerprints)
    curve_fingerprints["EUR"] = curve_fingerprint(
        views["EUR"], DATES, PROCESS_TIMES)
    curve_fingerprints["USD"] = curve_fingerprint(
        views["USD"], DATES, PROCESS_TIMES)
    curve_fingerprints["Yield/USD/USD3M"] = curve_fingerprint(
        views["USD-LIBOR-3M"], DATES, PROCESS_TIMES)
    numeraires = {
        currency: np.vstack([
            LGM1F(params[currency]).numeraire(
                time, base.paths.rate_states[currency][row], views[currency])
            for row, time in enumerate(PROCESS_TIMES)
        ])
        for currency in ("EUR", "USD")
    }
    paths = replace(base.paths, numeraires=numeraires,
                    curve_fingerprints=curve_fingerprints)
    spec = replace(base.spec, rate_curves=(
        ("EUR", views["EUR"]), ("USD", views["USD"])))
    discount_bindings = {
        currency: LgmCurveBinding(currency, currency, views[currency])
        for currency in ("EUR", "USD")
    }
    projection_binding = LgmCurveBinding(
        "USD", "Yield/USD/USD3M", views["USD-LIBOR-3M"])

    def sampled_view(reference, view, fingerprint):
        sampled = _QuantLibCurveView(reference, grid.sample(view.term_structure, ASOF))
        sampled.source_curve_fingerprint = fingerprint
        sampled.scenario_curve_grid_sha256 = grid.digest
        return sampled

    sampled_discounts = {
        currency: sampled_view(
            currency, views[currency], curve_fingerprints[currency])
        for currency in ("EUR", "USD")
    }
    sampled_projection = sampled_view(
        "Yield/USD/USD3M", views["USD-LIBOR-3M"],
        curve_fingerprints["Yield/USD/USD3M"])
    market = LgmScenarioMarket(
        paths, spec, discount_bindings, {"USD-LIBOR-3M": projection_binding},
        sampled_discounts, {"USD-LIBOR-3M": sampled_projection}, grid)
    return market, params, views


def _expected_moving_nodes(market, params, view, currency, row, grid,
                           *, move_by_date=False):
    valuation_date = DATES[row]
    valuation = ql.Date(valuation_date.day, valuation_date.month, valuation_date.year)
    native_clock = market.discount_curves["EUR"].curve.term_structure.dayCounter()
    model = LGM1F(params[currency])
    time = PROCESS_TIMES[row]
    if move_by_date:
        time = native_clock.yearFraction(
            ql.Date(ASOF.day, ASOF.month, ASOF.year), valuation)
    state = market.paths.rate_states[currency][row]
    p0_t = view.term_structure.discount(
        time, view.term_structure.allowsExtrapolation())
    dates = tuple(ql.Date(day.day, day.month, day.year)
                  for day in grid.node_dates(valuation_date))
    nodes = [np.ones(len(state))]
    for maturity_date in dates[1:]:
        maturity = time + native_clock.yearFraction(valuation, maturity_date)
        p0_maturity = view.term_structure.discount(
            maturity, view.term_structure.allowsExtrapolation())
        nodes.append((p0_maturity / p0_t) * np.exp(
            -(model.H(maturity) - model.H(time)) * state
            - 0.5 * (model.H(maturity) ** 2 - model.H(time) ** 2)
            * model.zeta(time)))
    return dates, np.column_stack(nodes)


def _reconstructed_discount(view, dates, node_values, maturity_date, path, grid):
    dc = view.term_structure.dayCounter()
    asof_dates = [ql.Date.from_date(day) for day in grid.node_dates(ASOF)]
    times = np.array([dc.yearFraction(asof_dates[0], day) for day in asof_dates])
    target = dc.yearFraction(dates[0], ql.Date.from_date(maturity_date))
    upper = min(len(times) - 1, int(np.searchsorted(times, target, side="right")))
    lower = upper - 1
    weight = (target - times[lower]) / (times[upper] - times[lower])
    return float(np.exp((1 - weight) * np.log(node_values[path, lower])
                        + weight * np.log(node_values[path, upper])))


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


def test_conditional_bonds_rebuild_each_nonflat_curve_at_scenario_date():
    grid = ScenarioCurveGrid(
        ("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
        sha256(b"moving-grid-test-source").hexdigest())
    market, params, views = _market_with_moving_grid(grid)
    largest_noncommuting_difference = 0.0
    for currency in ("EUR", "USD"):
        selected = market.discount_curves[currency]
        for row in (1, 2, 3):
            valuation_date = DATES[row]
            node_dates, expected_nodes = _expected_moving_nodes(
                market, params, views[currency], currency, row, grid)
            actual_nodes = market.moving_curve_discount_nodes(currency, valuation_date)
            np.testing.assert_allclose(actual_nodes, expected_nodes,
                                       rtol=0.0, atol=1e-14)
            assert np.any(market.paths.rate_states[currency][row] > 0.0)
            assert np.any(market.paths.rate_states[currency][row] < 0.0)

            q_valuation = ql.Date(
                valuation_date.day, valuation_date.month, valuation_date.year)
            q_maturity = q_valuation + ql.Period("9M")
            maturity_date = date(q_maturity.year(), q_maturity.month(),
                                 q_maturity.dayOfMonth())
            expected = np.array([
                _reconstructed_discount(
                    views[currency], node_dates, expected_nodes,
                    maturity_date, path, grid)
                for path in range(len(market.paths.path_ids))
            ])
            actual = market.conditional_bond(
                currency, valuation_date, maturity_date)
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)

            # The previous operation order applied the conditional bond formula
            # to the as-of sampled curve at an off-grid maturity. Nonflat source
            # curves make that observably different from moving then rebuilding.
            static = grid.sample(views[currency].term_structure, ASOF)
            t = PROCESS_TIMES[row]
            maturity_time = t + (maturity_date - valuation_date).days / 360.0
            model = LGM1F(params[currency])
            state = market.paths.rate_states[currency][row]
            old = (static.discount(q_maturity) / static.discount(q_valuation)
                   * np.exp(-(model.H(maturity_time) - model.H(t)) * state
                            - 0.5 * (model.H(maturity_time) ** 2 - model.H(t) ** 2)
                            * model.zeta(t)))
            largest_noncommuting_difference = max(
                largest_noncommuting_difference, float(np.max(np.abs(actual - old))))

    assert largest_noncommuting_difference > 1e-7
    # ScenarioGenerator uses the domestic final curve clock for node times;
    # USD's selected source curve has a different day counter, which is used
    # only when ScenarioSimMarket reconstructs that pathwise curve.
    eur_nodes = market.moving_curve_discount_nodes("EUR", DATES[2])
    usd_nodes = market.moving_curve_discount_nodes("USD", DATES[2])
    assert not np.array_equal(eur_nodes, usd_nodes)
    assert market.discount_curves["EUR"].curve.term_structure.dayCounter().name() == "Actual/365 (Fixed)"
    assert market.discount_curves["USD"].curve.term_structure.dayCounter().name() == "Actual/360"


def test_projection_forward_uses_its_own_moving_curve_role():
    grid = ScenarioCurveGrid(
        ("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
        sha256(b"moving-projection-grid-source").hexdigest())
    market, params, views = _market_with_moving_grid(grid)
    row = 2
    valuation_date = DATES[row]
    q_valuation = ql.Date(
        valuation_date.day, valuation_date.month, valuation_date.year)
    q_value = q_valuation + ql.Period("3M")
    q_end = q_valuation + ql.Period("6M")
    value_date = date(q_value.year(), q_value.month(), q_value.dayOfMonth())
    end_date = date(q_end.year(), q_end.month(), q_end.dayOfMonth())
    forward = market.forward_rate(
        "USD-LIBOR-3M", valuation_date, value_date, end_date, 0.25)
    dates, nodes = _expected_moving_nodes(
        market, params, views["USD-LIBOR-3M"], "USD", row, grid,
        move_by_date=True)
    start = np.array([
        _reconstructed_discount(
            views["USD-LIBOR-3M"], dates, nodes, value_date, path, grid)
        for path in range(len(market.paths.path_ids))
    ])
    finish = np.array([
        _reconstructed_discount(
            views["USD-LIBOR-3M"], dates, nodes, end_date, path, grid)
        for path in range(len(market.paths.path_ids))
    ])
    np.testing.assert_allclose(forward, (start / finish - 1.0) / 0.25,
                               rtol=0.0, atol=1e-13)
    discount_curve_forward = (
        market.conditional_bond("USD", valuation_date, value_date)
        / market.conditional_bond("USD", valuation_date, end_date) - 1.0
    ) / 0.25
    assert np.max(np.abs(forward - discount_curve_forward)) > 1e-5


def test_shared_source_curve_caches_distinct_discount_and_projection_clocks():
    grid = ScenarioCurveGrid(
        ("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
        sha256(b"shared-curve-moving-grid-source").hexdigest())
    base, params, views = _market_with_moving_grid(grid)
    ref = "Yield/USD/USD3M"
    shared_view = views["USD"]
    projections = {
        "USD-LIBOR-3M": LgmCurveBinding("USD", ref, shared_view)
    }
    fingerprints = dict(base.paths.curve_fingerprints)
    fingerprints[ref] = curve_fingerprint(shared_view, DATES, PROCESS_TIMES)
    sampled = _QuantLibCurveView(ref, grid.sample(shared_view.term_structure, ASOF))
    sampled.source_curve_fingerprint = fingerprints[ref]
    sampled.scenario_curve_grid_sha256 = grid.digest
    market = replace(
        base, paths=replace(base.paths, curve_fingerprints=fingerprints),
        projection_curves=projections,
        conditional_projection_curves={"USD-LIBOR-3M": sampled})
    row = 2
    discount = market.moving_curve_discount_nodes("USD", DATES[row])
    projection = market.moving_curve_discount_nodes("USD", DATES[row], curve=sampled)
    _, expected = _expected_moving_nodes(
        market, params, shared_view, "USD", row, grid, move_by_date=True)
    np.testing.assert_allclose(projection, expected, rtol=0, atol=1e-14)
    assert not np.array_equal(discount, projection)
    with pytest.raises(ValueError, match="explicit conditional role"):
        market.moving_curve_discount_nodes("USD", DATES[row], curve=shared_view)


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


def test_moving_curve_cache_reuses_validated_geometry_and_is_scoped_to_market(monkeypatch):
    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"cache-reuse-test").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    calls = []
    original = ScenarioCurveGrid.node_dates
    def count_dates(self, day):
        calls.append(day)
        return original(self, day)
    monkeypatch.setattr(ScenarioCurveGrid, "node_dates", count_dates)
    row, maturity = DATES[2], DATES[3]
    want = market.conditional_bond("EUR", row, maturity)
    first = len(calls)
    for _ in range(3):
        np.testing.assert_array_equal(market.conditional_bond("EUR", row, maturity), want)
    assert first == 2 and len(calls) == first  # one moving axis, one as-of axis
    market.conditional_bond("USD", row, maturity)
    assert len(calls) == first + 1  # same moving tenor dates, separate curve day counter
    other, _, _ = _market_with_moving_grid(grid)
    before = len(calls)
    np.testing.assert_array_equal(other.conditional_bond("EUR", row, maturity), want)
    assert len(calls) == before + 2  # no cross-market QL state/cache reuse


def test_moving_node_cache_respects_bytes_and_reuses_scalar_geometry_after_eviction(monkeypatch):
    from ingot.scenario_pricing import lgm_moving_curve as module

    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"cache-eviction-test").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    cache = market._moving_curve
    # Fit exactly one path node matrix and its log matrix.
    limit = 2 * len(market.paths.path_ids) * (len(grid.tenors) + 1) * 8
    monkeypatch.setattr(module, "_NODE_CACHE_MAX_BYTES", limit)
    calls = []
    original = module.MovingLgmCurveGrid._node_recipe
    def count_recipe(self, *args, **kwargs):
        calls.append(args[1])
        return original(self, *args, **kwargs)
    monkeypatch.setattr(module.MovingLgmCurveGrid, "_node_recipe", count_recipe)
    first = market.conditional_bond("EUR", DATES[1], DATES[3])
    second = market.conditional_bond("USD", DATES[2], DATES[3])
    assert len(cache._cache) == 1 and cache._cache_bytes == limit and len(calls) == 2
    np.testing.assert_array_equal(market.conditional_bond("EUR", DATES[1], DATES[3]), first)
    np.testing.assert_array_equal(market.conditional_bond("USD", DATES[2], DATES[3]), second)
    assert len(cache._cache) == 1 and cache._cache_bytes == limit and len(calls) == 2
    assert len(cache._recipes) == 2  # immutable scalar recipes survive row eviction

    # A larger-than-budget row is still valid but not retained in memory.
    other, _, _ = _market_with_moving_grid(grid)
    monkeypatch.setattr(module, "_NODE_CACHE_MAX_BYTES", limit-1)
    np.testing.assert_array_equal(other.conditional_bond("EUR", DATES[1], DATES[3]), first)
    assert not other._moving_curve._cache and other._moving_curve._cache_bytes == 0


def test_moving_node_diagnostics_cannot_mutate_cached_geometry():
    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"cache-diagnostic-copy-test").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    valuation, maturity = DATES[1], DATES[3]
    expected_bond = market.conditional_bond("USD", valuation, maturity)
    exposed = market.moving_curve_discount_nodes("USD", valuation)
    assert not exposed.flags.writeable
    expected_nodes = exposed.copy()
    exposed.setflags(write=True)  # NumPy permits this on owning readonly arrays
    exposed[:, 1:] = 0.42
    np.testing.assert_array_equal(market.moving_curve_discount_nodes("USD", valuation), expected_nodes)
    np.testing.assert_array_equal(market.conditional_bond("USD", valuation, maturity), expected_bond)


def test_bond_reuse_session_compares_exact_roles_and_dates_without_aliasing(monkeypatch):
    from ingot.scenario_pricing import lgm_conditional_bonds as module

    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"row-bond-role-cache").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    projection = market.conditional_projection_curves["USD-LIBOR-3M"]
    valuation, maturity = DATES[1], DATES[3]
    expected_discount = market.conditional_bond("USD", valuation, maturity)
    expected_projection = market.conditional_bond("USD", valuation, maturity, curve=projection)
    assert not np.array_equal(expected_discount, expected_projection)
    # Count actual valuation work, not just equality on a cache hit.
    original = module.price_conditional_bond
    calls = []
    def observe(*args, **kwargs):
        calls.append((args[1], args[2], args[3], kwargs.get("curve")))
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "price_conditional_bond", observe)
    with market.reuse_bonds_by_row():
        first = market.conditional_bond("USD", valuation, maturity)
        second = market.conditional_bond("USD", valuation, maturity, curve=projection)
        np.testing.assert_array_equal(first, expected_discount)
        np.testing.assert_array_equal(second, expected_projection)
        first_hit = market.conditional_bond("USD", valuation, maturity)
        second_hit = market.conditional_bond("USD", valuation, maturity, curve=projection)
        assert first_hit is not first and np.shares_memory(first_hit, first)
        assert second_hit is not second and np.shares_memory(second_hit, second)
        assert len(calls) == 2
        with pytest.raises(ValueError):
            first.setflags(write=True)
        market.conditional_bond("EUR", valuation, maturity)
        assert len(calls) == 3  # separate currency source
        market.conditional_bond("USD", DATES[2], maturity)
        assert market._row_bonds._date == DATES[2] and len(market._row_bonds._entries) == 1
        another = market.conditional_bond("USD", valuation, maturity)
        np.testing.assert_array_equal(another, first)
        assert another is not first and len(calls) == 5  # old date was evicted
    assert market._row_bonds._bytes == 0 and not market._row_bonds._entries
    outside = market.conditional_bond("USD", valuation, maturity)
    np.testing.assert_array_equal(outside, expected_discount)
    assert len(calls) == 6


def test_bond_reuse_session_bounds_storage_and_clears_on_exception(monkeypatch):
    from ingot.scenario_pricing import lgm_conditional_bonds as module

    market, _, _ = _market()  # exact source-curve market, no moving grid
    one_vector_bytes = len(market.paths.path_ids) * 8
    monkeypatch.setattr(module, "_ROW_BOND_CACHE_MAX_BYTES", one_vector_bytes)
    with pytest.raises(RuntimeError, match="abort"):
        with market.reuse_bonds_by_row():
            first = market.conditional_bond("USD", DATES[1], DATES[3])
            market.conditional_bond("EUR", DATES[1], DATES[3])
            assert market._row_bonds._bytes == one_vector_bytes
            assert len(market._row_bonds._entries) == 1
            restored = market.conditional_bond("USD", DATES[1], DATES[3])
            np.testing.assert_array_equal(restored, first)
            assert restored is not first
            raise RuntimeError("abort")
    assert market._row_bonds._depth == 0 and market._row_bonds._bytes == 0
    monkeypatch.setattr(module, "_ROW_BOND_CACHE_MAX_BYTES", one_vector_bytes - 1)
    with market.reuse_bonds_by_row():
        np.testing.assert_array_equal(market.conditional_bond("USD", DATES[1], DATES[3]), first)
        assert not market._row_bonds._entries


def test_cached_bond_metadata_is_not_shared_across_calls():
    market, _, _ = _market()
    valuation, maturity = DATES[1], DATES[3]
    expected = market.conditional_bond("USD", valuation, maturity)
    with market.reuse_bonds_by_row():
        exposed = market.conditional_bond("USD", valuation, maturity)
        # Read-only prevents data writes but NumPy allows metadata mutation.
        exposed.shape = (1, len(market.paths.path_ids))
        exposed.dtype = np.uint8
        recovered = market.conditional_bond("USD", valuation, maturity)
        assert recovered.shape == expected.shape and recovered.dtype == expected.dtype
        np.testing.assert_array_equal(recovered, expected)
        assert np.shares_memory(recovered, exposed)
        with pytest.raises(ValueError):
            recovered.setflags(write=True)


def test_forward_and_fx_row_reuse_is_exact_bound_and_metadata_safe(monkeypatch):
    market, _, _ = _market()
    valuation, maturity = DATES[1], DATES[3]
    args = ("USD-LIBOR-3M", valuation, DATES[2], maturity, .25)
    forward = market.forward_rate(*args)
    spot = market.fx_spot("USD", "EUR", valuation)
    reverse = market.fx_spot("EUR", "USD", valuation)
    calls = []
    cls = type(market)
    for name in ("_forward_rate", "_fx_spot"):
        original = getattr(cls, name)
        def observe(self, *args, _original=original, _name=name):
            calls.append(_name)
            return _original(self, *args)
        monkeypatch.setattr(cls, name, observe)
    with market.reuse_bonds_by_row():
        exposed = market.forward_rate(*args)
        first_spot = market.fx_spot("USD", "EUR", valuation)
        exposed.shape = (1, len(market.paths.path_ids))
        exposed.dtype = np.uint8
        again = market.forward_rate(*args)
        np.testing.assert_array_equal(again, forward)
        np.testing.assert_array_equal(first_spot, spot)
        assert np.shares_memory(again, exposed)
        assert np.shares_memory(first_spot, market.fx_spot("USD", "EUR", valuation))
        with pytest.raises(ValueError):
            again.setflags(write=True)
        np.testing.assert_array_equal(market.fx_spot("EUR", "USD", valuation), reverse)
        assert calls == ["_forward_rate", "_fx_spot", "_fx_spot"]
        different = market.forward_rate(*args[:-1], .5)
        np.testing.assert_array_equal(different, forward / 2.)
        market.fx_spot("USD", "EUR", DATES[2])
        assert market._row_vectors._date == DATES[2]
        np.testing.assert_array_equal(market.forward_rate(*args), forward)
        assert calls.count("_forward_rate") == 3
    assert not market._row_vectors._entries and market._row_vectors._bytes == 0


def test_ore_torch_frozen_market_preserves_source_moving_curve_clocks():
    torch = pytest.importorskip('torch')
    from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket

    grid = ScenarioCurveGrid(('1M', '3M', '6M', '1Y', '2Y', '5Y', '10Y'),
                             'LogLinear', 'FlatFwd', 'a' * 64)
    market, _params, _views = _market_with_moving_grid(grid)
    bound = OreTorchScenarioMarket(market)
    assert bound.source_market is market and bound.paths is market.paths
    assert bound.path_count == len(market.paths.path_ids)
    with market.reuse_bonds_by_row(), bound.reuse_bonds_by_row(), torch.no_grad():
        for value in DATES:
            maturity = value + timedelta(days=95)
            for code in market.spec.currencies:
                expected = market.conditional_bond(code, value, maturity)
                actual = bound.conditional_bond(code, value, maturity)
                assert actual.dtype == torch.float64 and actual.device.type == 'cpu'
                np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-14, atol=2e-14)
            expected = market.forward_rate('USD-LIBOR-3M', value, value, maturity, .25)
            actual = bound.forward_rate('USD-LIBOR-3M', value, value, maturity, .25)
            np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-12, atol=2e-14)
            for base, quote in (('USD','EUR'), ('EUR','USD')):
                np.testing.assert_array_equal(bound.fx_spot(base, quote, value).numpy(),
                                              market.fx_spot(base, quote, value))
                np.testing.assert_allclose(bound.fx_forward(base, quote, value, maturity).numpy(),
                    market.fx_forward(base, quote, value, maturity), rtol=2e-14, atol=2e-14)
                np.testing.assert_allclose(bound.fx_index_forward(base, quote, value,
                    value + timedelta(days=2), maturity).numpy(), market.fx_index_forward(
                    base, quote, value, value + timedelta(days=2), maturity), rtol=2e-14, atol=2e-14)
            np.testing.assert_allclose(bound.cashflow_mark('USD', 123456., value, maturity).numpy(),
                market.cashflow_mark('USD', 123456., value, maturity), rtol=2e-14, atol=2e-9)
    assert not bound._vectors and not bound._nodes


def test_ore_torch_frozen_market_rejects_non_moving_curve_source():
    pytest.importorskip('torch')
    from ingot.errors import UnsupportedInputError
    from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket
    market, _params, _curves = _market()
    with pytest.raises(UnsupportedInputError, match='moving-tenor'):
        OreTorchScenarioMarket(market)


def test_ore_torch_row_prefetch_matches_scalar_source_queries_on_path_slice():
    torch = pytest.importorskip('torch')
    from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket

    grid = ScenarioCurveGrid(('1M', '3M', '6M', '1Y', '2Y', '5Y', '10Y'),
                             'LogLinear', 'FlatFwd', 'b' * 64)
    market, _params, _views = _market_with_moving_grid(grid)
    bound = OreTorchScenarioMarket(market, path_start=1, path_stop=2)
    assert bound.path_count == 1 and bound.paths is market.paths
    curve = market.conditional_projection_curves['USD-LIBOR-3M']
    day = DATES[1]
    maturity = day + timedelta(days=95)
    later = day + timedelta(days=190)
    bonds = [('EUR', maturity, None), ('USD', maturity, None),
             ('USD', maturity, curve), ('USD', later, curve), ('EUR', day, None)]
    forwards = [('USD-LIBOR-3M', day + timedelta(days=2), maturity, .25),
                ('USD-LIBOR-3M', maturity, later, .25)]
    with bound.reuse_bonds_by_row(), torch.no_grad():
        bound.prefetch_bonds(day, bonds)
        bound.prefetch_forwards(day, forwards)
        for currency, end, source in bonds:
            expected = market.conditional_bond(currency, day, end, curve=source)[1:2]
            actual = bound.conditional_bond(currency, day, end, curve=source)
            np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-14, atol=2e-14)
        for index, start, end, accrual in forwards:
            expected = market.forward_rate(index, day, start, end, accrual)[1:2]
            actual = bound.forward_rate(index, day, start, end, accrual)
            np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-12, atol=2e-14)
    assert not bound._vectors and not bound._nodes and not bound._coordinate_cache


def test_detached_source_geometry_shares_recipes_not_parent_path_nodes():
    from dataclasses import replace
    from ingot.simulation.path_slices import ParentBoundPathSlice
    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"detached-forward-slab").hexdigest())
    parent, _, _ = _market_with_moving_grid(grid)
    want = parent.conditional_bond("EUR", DATES[2], DATES[3])
    parent_geometry = parent._moving_curve.source_geometry()
    assert not hasattr(parent_geometry, "paths") and not hasattr(parent_geometry, "_cache")
    assert parent._moving_curve._cache
    child_paths = ParentBoundPathSlice.from_parent(parent.paths, 0, 1).paths
    child = replace(parent, paths=child_paths)
    child._moving_curve.reuse_source_geometry(parent_geometry)
    assert child._moving_curve._recipes is parent_geometry.recipes
    assert child._moving_curve._cache is not parent._moving_curve._cache
    assert not child._moving_curve._cache
    np.testing.assert_array_equal(child.conditional_bond("EUR", DATES[2], DATES[3]), want[:1])
    different, _, _ = _market_with_moving_grid(grid)
    with pytest.raises(ValueError, match="exact source market geometry"):
        different._moving_curve.reuse_source_geometry(parent_geometry)


def test_batched_moving_tenors_preserve_per_tenor_values_across_clocks():
    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                            sha256(b"batched-tenors").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    for code in ("EUR", "USD"):
        for row in (1, 2):
            nodes = market.moving_curve_discount_nodes(code, DATES[row])
            terms = market._moving_curve._node_recipe(
                market.discount_curves[code], row, DATES[row], PROCESS_TIMES[row], False)
            # The two backends consume opposite orientations. Neither may
            # retain caller-mutated shape or expose writable coefficients.
            args = (market.discount_curves[code], row, DATES[row], PROCESS_TIMES[row], False)
            coefficients = market._moving_curve._node_coefficients(*args)
            assert coefficients.T.tobytes() == np.asarray(terms).tobytes()
            with pytest.raises(ValueError):
                coefficients.setflags(write=True)
            again = market._moving_curve._node_coefficients(*args)
            assert again is not coefficients and np.shares_memory(again, coefficients)
            np.testing.assert_array_equal(again.T, terms)
            state = market.paths.rate_states[code][row]
            reference = np.column_stack([np.ones(len(state))] + [
                ratio * np.exp(-delta * state - drift) for ratio, delta, drift in terms
            ])
            np.testing.assert_array_equal(nodes, grid.apply_moving_discount_floor(reference))


def test_fx_index_row_reuse_separates_spot_settlement_orientation_and_reset():
    market, _, _ = _market()
    day, spot, pay = DATES[1:]
    queries = [("USD", "EUR", day, spot, pay), ("EUR", "USD", day, spot, pay),
               ("USD", "EUR", day, day, pay), ("USD", "EUR", day, spot, spot)]
    expected = [market.fx_index_forward(*args).tobytes() for args in queries]
    with pytest.raises(ValueError, match="ordered after valuation"), market.reuse_bonds_by_row():
        first = market.fx_index_forward(*queries[0])
        for args, raw in zip(queries, expected, strict=True):
            assert market.fx_index_forward(*args).tobytes() == raw
        with pytest.raises(ValueError):
            first.setflags(write=True)
        assert np.shares_memory(first, market.fx_index_forward(*queries[0]))
        market.fx_index_forward("USD", "EUR", day, pay, spot)
    assert not market._row_vectors._entries
    for amount in (0., -0., .032, -1000.):
        values = np.full(len(market.paths.path_ids), amount)
        assert (market.cashflow_mark("USD", amount, day, pay).tobytes()
                == market.cashflow_mark("USD", values, day, pay).tobytes())


def test_sequential_node_reads_bound_only_path_matrices_and_restore_after_failure():
    grid = ScenarioCurveGrid(("3M", "6M", "1Y", "2Y", "5Y"), "LogLinear", "FlatFwd",
                             sha256(b"sequential-node-read").hexdigest())
    market, _, _ = _market_with_moving_grid(grid)
    moving = market._moving_curve
    queries = (("EUR", DATES[1], DATES[3]), ("USD", DATES[2], DATES[3]))
    expected = [market.conditional_bond(*query).tobytes() for query in queries]
    recipes = dict(moving._recipes)
    size = 2 * len(market.paths.path_ids) * (len(grid.tenors) + 1) * 8
    assert moving._cache_bytes == 2 * size
    with pytest.raises(RuntimeError, match="stop"):
        with moving.sequential_node_reads():
            assert not moving._cache and moving._cache_bytes == 0
            for i in (0, 1, 0):
                assert market.conditional_bond(*queries[i]).tobytes() == expected[i]
                assert len(moving._cache) == 1 and moving._cache_bytes == size
                first = next(iter(moving._cache.values()))
                assert market.conditional_bond(*queries[i]).tobytes() == expected[i]
                assert next(iter(moving._cache.values())) is first
            raise RuntimeError("stop")
    assert not moving._cache and moving._cache_bytes == 0
    assert dict(moving._recipes) == recipes
    assert [market.conditional_bond(*query).tobytes() for query in queries] == expected
    assert moving._cache_bytes == 2 * size
