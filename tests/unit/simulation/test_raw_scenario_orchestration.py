from datetime import date
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.exposure import (CreditInputs, NettingAssignments, TradeMarkCube,
                            aggregate_exposures, compute_cva_dva, deflate_marks,
                            numeraire_paths_from_scenario)
from ingot.market import build_continuous_curve_view
from ingot.market.ql_conventions import _continuous_day_count_time
from ingot.scenario_pricing import CONTRACTUAL_PERIOD_FORWARD
from ingot.adapters.scenario_inputs.orchestration import price_raw_eur_swap_scenarios
from ingot.simulation import LGM1F, LGMParams


ROOT = Path(__file__).resolve().parents[3]
RAW_SINGLE_CURVE = ROOT / "tests/fixtures/scenario_eur_swap/Input/ore.xml"
RAW_DUAL_CURVE = ROOT / "tests/fixtures/minimal_eur_swap/Input/ore.xml"
ASOF = date(2026, 1, 5)
OBSERVATIONS = (ASOF, date(2026, 4, 5), date(2027, 1, 7),
                date(2028, 1, 7), date(2029, 1, 7), date(2030, 1, 7),
                date(2031, 1, 7))


def run(*, alpha=0.0, path_count=8, seed=31):
    return price_raw_eur_swap_scenarios(
        RAW_SINGLE_CURVE,
        model_params=LGMParams.constant(alpha, .03),
        observation_dates=OBSERVATIONS,
        path_count=path_count,
        seed=seed,
        run_id=f"raw-eur-{seed}-{alpha}",
    )


def _ql_date(value):
    return ql.Date(value.day, value.month, value.year)


def test_raw_adapter_unions_events_and_uses_raw_historical_today_fixings():
    result = run()
    asof = result.market_snapshot.asof
    fixing_dates = {spec.fixing_date for spec in result.specs if spec.index is not None}
    assert result.market_snapshot.currency_discount_curves == {"EUR": "EUR6M"}
    assert result.market_snapshot.index_forward_curves == {"EUR-EURIBOR-6M": "EUR6M"}
    assert len(result.specs) > 10
    assert any(spec.fixing_date < asof for spec in result.specs if spec.index)
    assert any(spec.fixing_date == asof for spec in result.specs if spec.index)
    assert any(spec.fixing_date > asof for spec in result.specs if spec.index)
    assert date(2025, 7, 7) not in result.paths.grid.calendar_dates
    assert asof in result.paths.grid.calendar_dates
    assert set(result.paths.grid.calendar_dates).issuperset(OBSERVATIONS)
    assert {d for d in fixing_dates if d and d >= asof}.issubset(result.paths.grid.calendar_dates)
    assert result.observed_fixings[("scenario_eur_swap", 1, 1)] == pytest.approx(.018)
    assert result.observed_fixings[("scenario_eur_swap", 1, 2)] == pytest.approx(.019)
    assert len(result.observed_fixings) == 2
    assert result.values.rate_projection_convention == CONTRACTUAL_PERIOD_FORWARD
    assert result.values.index_period_mismatches
    assert all(contract_end != index_maturity
               for _, contract_end, index_maturity in result.values.index_period_mismatches)
    assert not (RAW_SINGLE_CURVE.parents[1] / "Output").exists()


def test_zero_vol_t0_price_matches_independent_raw_curve_cashflow_sum():
    result = run()
    curve = result.built_market.discount_curves["EUR"]
    forward = result.built_market.forwarding_curves["EUR-EURIBOR-6M"]
    expected = 0.0
    for spec in result.specs:
        if spec.fixed_rate is not None:
            coupon = spec.fixed_rate
        else:
            key = (spec.trade_id, spec.leg_no, spec.cashflow_no)
            fixing = result.observed_fixings.get(key)
            if fixing is None:
                fixing = ((forward.discount(_ql_date(spec.accrual_start))
                           / forward.discount(_ql_date(spec.accrual_end)) - 1.0) / spec.accrual)
            coupon = fixing + spec.spread
        sign = -1.0 if spec.payer else 1.0
        amount = sign * spec.notional * spec.accrual * coupon
        expected += amount * curve.discount(_ql_date(spec.pay_date))
    np.testing.assert_allclose(result.values.values[0], expected, rtol=0.0, atol=1e-8)
    assert np.all(result.values.values[-1] == 0.0)
    assert np.any(result.values.paid_cashflows[-1] != 0.0)
    curve_view = result.curves["EUR"]
    one_year_forward = (curve_view.discount_time(0.0) / curve_view.discount_date(date(2027, 1, 7)) - 1.0)
    two_year_forward = (curve_view.discount_date(date(2027, 1, 7))
                        / curve_view.discount_date(date(2028, 1, 7)) - 1.0)
    assert abs(one_year_forward - two_year_forward) > 1e-4


def test_continuous_curve_view_preserves_original_knots_and_is_grid_invariant():
    result = run()
    source = result.built_market.discount_curves["EUR"]
    view = result.curves["EUR"]
    alternate = build_continuous_curve_view(
        result.built_market, "EUR", "EUR-EURIBOR-6M",
        (ASOF, date(2026, 6, 5), date(2029, 6, 5)),
    )
    assert view.horizon == pytest.approx(source.maxTime(), abs=0.0)
    assert view.interpolation == "LogLinearDiscount"
    assert view.interpolation_knots == alternate.interpolation_knots
    assert view.provenance == alternate.provenance
    assert len(view.interpolation_knots) == len(source.nodes())
    for (node_date, source_df), (node_time, view_df) in zip(source.nodes(), view.interpolation_knots):
        assert node_time == pytest.approx(source.dayCounter().yearFraction(
            _ql_date(ASOF), node_date), abs=1e-14)
        assert view_df == pytest.approx(source_df, abs=1e-14)
        assert view.discount_time(node_time) == pytest.approx(source.discount(node_time, False), abs=1e-12)
    probes = (0.0, .37, .91, 1.4, 2.3, 3.75, view.horizon)
    for time in probes:
        expected = source.discount(time, False)
        assert view.discount_time(time) == pytest.approx(expected, abs=1e-12)
        assert alternate.discount_time(time) == pytest.approx(expected, abs=1e-12)
    for value_date in (date(2027, 4, 3), date(2028, 1, 6), date(2028, 1, 7)):
        expected = source.discount(_ql_date(value_date), False)
        assert view.discount_date(value_date) == pytest.approx(expected, abs=1e-12)
        assert alternate.discount_date(value_date) == pytest.approx(expected, abs=1e-12)


def test_pure_scenario_date_clock_matches_supported_quantlib_day_counters():
    cases = (
        (date(2025, 1, 5), date(2028, 2, 29), ql.Actual360(), "Actual/360"),
        (date(2025, 1, 5), date(2028, 2, 29), ql.Actual365Fixed(), "ACT/365F"),
        (date(2025, 2, 28), date(2025, 3, 1),
         ql.Thirty360(ql.Thirty360.USA), "30/360 (US)"),
        (date(2024, 8, 31), date(2025, 2, 28),
         ql.Thirty360(ql.Thirty360.USA), "30/360 (US)"),
    )
    for reference, value_date, day_counter, name in cases:
        expected = day_counter.yearFraction(_ql_date(reference), _ql_date(value_date))
        assert _continuous_day_count_time(reference, value_date, name) == pytest.approx(expected, abs=1e-14)


def test_pathwise_bond_over_numeraire_and_cum_dividend_gain_are_martingales():
    result = run(alpha=.01, path_count=30_000, seed=93)
    paths, curve = result.paths, result.curves["EUR"]
    model = LGM1F(LGMParams.constant(.01, .03))
    numeraire = paths.numeraires["EUR"]
    maturity_index = len(paths.grid.calendar_dates) - 1
    maturity_time = paths.grid.model_times[maturity_index]
    p0_maturity = curve.discount_time(maturity_time)
    for observation_index in (0, 2, 8, 14, maturity_index - 1):
        t = paths.grid.model_times[observation_index]
        mark = model.conditional_bond(t, maturity_time, paths.rate_states["EUR"][observation_index], curve)
        discounted = mark / numeraire[observation_index]
        se = discounted.std(ddof=1) / np.sqrt(len(discounted))
        assert abs(discounted.mean() - p0_maturity) < 5 * se + 1e-8

    gains = (result.values.values / numeraire
             + np.cumsum(result.values.paid_cashflows / numeraire, axis=0))
    initial = result.npv_t0
    for observation_index in range(len(paths.grid.calendar_dates)):
        values = gains[observation_index]
        se = values.std(ddof=1) / np.sqrt(len(values))
        assert abs(values.mean() - initial) < 5 * se + 1e-8


def test_same_array_exposure_and_exact_cva_dva_endpoint_sum():
    result = run(alpha=.008, path_count=8_000, seed=94)
    paths = result.paths
    nums = numeraire_paths_from_scenario(paths, "EUR")
    cube = result.values
    from ingot.scenario_pricing import to_trade_mark_cube
    marks = to_trade_mark_cube(cube, result.trade_id)
    deflated = deflate_marks(marks, nums)
    profiles = aggregate_exposures(deflated, NettingAssignments((result.trade_id,), ("N",)))["N"]

    raw = cube.values.T
    npaths = np.asarray(nums.values)
    same_array = raw / npaths
    expected_epe = np.maximum(same_array, 0.0).mean(axis=0)
    expected_ene = np.maximum(-same_array, 0.0).mean(axis=0)
    np.testing.assert_allclose(profiles.epe, expected_epe, rtol=0.0, atol=2e-10)
    np.testing.assert_allclose(profiles.ene, expected_ene, rtol=0.0, atol=2e-10)

    times = np.asarray(paths.grid.model_times)
    cpty_survival = np.exp(-.025 * times)
    own_survival = np.exp(-.018 * times)
    credit = CreditInputs(paths.grid.calendar_dates, tuple(cpty_survival), tuple(own_survival),
                          .4, .35, paths.grid.model_clock, "synthetic-exponential-hazards")
    xva = compute_cva_dva(profiles, credit)
    expected_cva = sum(.6 * expected_epe[i] * (cpty_survival[i-1] - cpty_survival[i])
                       for i in range(1, len(times)))
    expected_dva = sum(.65 * expected_ene[i] * (own_survival[i-1] - own_survival[i])
                       for i in range(1, len(times)))
    assert xva.cva == pytest.approx(expected_cva, abs=1e-10)
    assert xva.dva == pytest.approx(expected_dva, abs=1e-10)

    no_hazard = CreditInputs(paths.grid.calendar_dates, (1.0,) * len(times), (1.0,) * len(times),
                             .4, .35, paths.grid.model_clock, "synthetic-exponential-hazards")
    assert compute_cva_dva(profiles, no_hazard).cva == 0.0
    assert compute_cva_dva(profiles, no_hazard).dva == 0.0
    full_recovery = CreditInputs(paths.grid.calendar_dates, tuple(cpty_survival), tuple(own_survival),
                                 1.0, 1.0, paths.grid.model_clock, "synthetic-full-recovery-hazards")
    assert compute_cva_dva(profiles, full_recovery).cva == 0.0
    assert compute_cva_dva(profiles, full_recovery).dva == 0.0

    one_trade = marks.marks[0]
    opposite = tuple(tuple(-value for value in path) for path in one_trade)
    offset_cube = TradeMarkCube((result.trade_id, "offset"), marks.dates,
                                (one_trade, opposite), marks.currency, marks.clock_id,
                                marks.path_ids, marks.identity)
    offset = aggregate_exposures(
        deflate_marks(offset_cube, nums),
        NettingAssignments((result.trade_id, "offset"), ("N", "N")),
    )["N"]
    assert offset.epe == (0.0,) * len(times)
    assert offset.ene == (0.0,) * len(times)


def test_raw_dual_curve_fixture_is_rejected_without_a_proxy():
    with pytest.raises(UnsupportedInputError, match="explicitly map"):
        price_raw_eur_swap_scenarios(
            RAW_DUAL_CURVE,
            model_params=LGMParams.constant(0.0, .03),
            observation_dates=(ASOF, date(2026, 1, 7)),
            path_count=2,
            seed=1,
            run_id="must-fail-dual-curve",
        )
