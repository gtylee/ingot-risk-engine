"""A stochastic held-out LGM policy against independent QuantLib GSR pricing."""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.lifecycle.exercise import (
    ExerciseFeeTerm, ExerciseLifecycleTerms, ExercisePeriod, ExerciseSettlement,
    ExerciseStyle, SettlementMethod,
)
from ingot.products.bermudan_swaption import (
    BermudanUnderlying, BermudanSwaptionSpec, ExerciseFee, price_bermudan_swaption,
)
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_exercise_paths import price_lgm_exercise_paths
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint

ASOF = date(2026, 12, 8)
INDEX_NAME = "GBP-LIBOR-6M"
PROJECTION = "GBP-LIBOR-6M/forecast"
CCY = "GBP"
RATE = 0.03
SIGMA = 0.01


def _qdate(d):
    return ql.Date(d.day, d.month, d.year)


def _pydate(d):
    return date(d.year(), d.month(), d.dayOfMonth())


class _Curve:
    reference_date = ASOF
    day_counter = "ACT/365F"
    interpolation = "flat-continuous"
    horizon = 40.0
    provenance = "stochastic-exercise/flat"
    extrapolation_policy = "flat-continuous"

    def time_from_date(self, value):
        return (value - ASOF).days / 365.0

    def discount(self, t):
        return float(np.exp(-RATE * t))

    def instantaneous_forward(self, _):
        return RATE


def _contract(*, with_fee=True):
    calendar = ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    start, maturity = date(2027, 12, 13), date(2030, 12, 13)
    index = ql.GBPLibor(ql.Period("6M"))
    fixed = ql.Schedule(_qdate(start), _qdate(maturity), ql.Period("1Y"), calendar,
                        ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    floating = ql.Schedule(_qdate(start), _qdate(maturity), ql.Period("6M"), calendar,
                           ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    notionals = 10_000_000.0
    underlying = BermudanUnderlying(
        start, maturity, True, 0.03, (notionals,) * (len(fixed) - 1),
        (notionals,) * (len(floating) - 1), index, calendar,
        fixed_schedule=fixed, floating_schedule=floating,
        fixed_day_counter=ql.Actual365Fixed(), floating_day_counter=ql.Actual365Fixed(),
        projection_index_id=INDEX_NAME,
    )
    # Exercise immediately before the first applicable fixing at each annual
    # reset so the benchmark has no already-accrued coupon ambiguity.
    notices = tuple(_pydate(calendar.advance(index.fixingDate(floating[i]), -1, ql.Days))
                    for i in (0, 2))
    terms = ExerciseLifecycleTerms(
        style=ExerciseStyle.BERMUDAN, exercise_dates=notices, effective_exercise_dates=notices,
        notice_dates=notices, notice_period=ExercisePeriod(0, "D"), notice_calendar=None,
        notice_convention="Unadjusted", settlement=ExerciseSettlement.PHYSICAL,
        settlement_method=SettlementMethod.PHYSICAL_OTC, option_payment_dates=notices,
        payoff_at_expiry=False, mid_coupon_exercise=False, automatic_exercise=False,
        exercise_fees=(ExerciseFeeTerm(1000.0),) if with_fee else (),
        fee_payment_dates=notices if with_fee else (),
    )
    return underlying, terms


def _market(underlying, terms, seed, count, *, run_id=None):
    fixed, floating = underlying.fixed_schedule, underlying.floating_schedule
    ql_swap = build_nonstandard_swap(underlying, fixed, floating)
    fixed_leg, floating_leg = coupon_legs(ql_swap)
    dates = {ASOF, *terms.notice_dates, *terms.fee_payment_dates}
    dates.update(_pydate(c.date()) for c in (*fixed_leg, *floating_leg))
    dates.update(_pydate(underlying.index.fixingDate(floating[i])) for i in range(len(floating) - 1))
    dates = tuple(sorted(dates))
    curve = _Curve()
    times = tuple(curve.time_from_date(day) for day in dates)
    grid = SimulationGrid(dates, times, curve.day_counter)
    params = LGMParams.constant(SIGMA, 0, model_reference_date=ASOF,
                                model_day_counter=curve.day_counter)
    model = LGM1F(params)
    # Exact independent integrated Gaussian increments under LGM measure.
    variances = np.diff([model.zeta(t) for t in times])
    innovations = np.random.default_rng(seed).normal(size=(len(variances), count))
    states = np.vstack((np.zeros(count), np.cumsum(np.sqrt(variances)[:, None] * innovations, axis=0)))
    numeraires = np.vstack([model.numeraire(t, states[row], curve) for row, t in enumerate(times)])
    identity = ScenarioIdentity(run_id or f"stochastic-exercise-{seed}", CCY, CCY, "LGM", ASOF,
                                curve.day_counter, tuple(range(count)))
    curve_hash = curve_fingerprint(curve, dates, times)
    paths = ScenarioPaths(
        {CCY: states}, {}, {CCY: numeraires}, grid, tuple(range(count)), CCY, CCY,
        "LGM", identity, {CCY: parameter_fingerprint(params)}, "stochastic-exercise-model",
        {CCY: curve_hash, PROJECTION: curve_hash}, _grid_fingerprint(grid),
    )
    spec = CrossAssetLgmSpec(CCY, (CCY,), ((CCY, params),), ((CCY, curve),), (),
                             ((1.0,),), "LGM", curve.day_counter)
    return LgmScenarioMarket(paths, spec, {CCY: LgmCurveBinding(CCY, CCY, curve)},
                             {INDEX_NAME: LgmCurveBinding(CCY, PROJECTION, curve)})


def _evaluate(underlying, terms, training, evaluation, *, long=True, trade_id="Option"):
    return price_lgm_exercise_paths(
        underlying, terms, trade_id=trade_id, long=long, market=evaluation,
        training_market=training, projection_index=INDEX_NAME,
        calendar_resolver=lambda _: underlying.schedule_calendar,
    )


def _gsr_price(underlying, terms):
    curve = ql.YieldTermStructureHandle(ql.FlatForward(_qdate(ASOF), RATE, ql.Actual365Fixed()))
    spec = BermudanSwaptionSpec(
        underlying, terms.exercise_dates,
        exercise_fees=(ExerciseFee(1000.0, currency=CCY),) if terms.exercise_fees else (),
    )
    return price_bermudan_swaption(spec, asof=ASOF, discount_curve=curve,
                                    forwarding_curve=curve, volatility=SIGMA, reversion=0,
                                    integration_points=128).option_pv


def test_heldout_stochastic_policy_and_gsr_benchmark():
    underlying, terms = _contract()
    training, evaluation = _market(underlying, terms, 17, 16_384), _market(underlying, terms, 91, 16_384)
    values = _evaluate(underlying, terms, training, evaluation)
    reference = _gsr_price(underlying, terms)
    payoffs = values.deflated_exercise_payoffs
    monte_carlo = float(np.mean(payoffs))
    se = float(np.std(payoffs, ddof=1) / np.sqrt(len(payoffs)))
    print(f"GSR {reference:.6f} - heldout {monte_carlo:.6f}, SE {se:.6f}; "
          f"fitted t0 {values.raw_marks[0,0]:.6f}")
    assert values.independent_policy
    assert values.policy_training_identity == training.paths.identity
    assert values.identity == evaluation.paths.identity
    assert values.policy_training_path_fingerprint != values.path_arrays_fingerprint
    assert np.all(payoffs >= 0)
    assert set(values.exercise_event_by_path) == {-1, 0, 1}
    assert abs(monte_carlo - reference) < 3.0 * se + .01 * reference
    assert abs(values.raw_marks[0, 0] - reference) < .04 * reference
    lapsed = np.array(values.exercise_event_by_path) == -1
    assert np.all(values.paid_fee_cashflows[:, lapsed] == 0)
    assert np.all(values.paid_coupon_cashflows[:, lapsed] == 0)
    for path, event in enumerate(values.exercise_event_by_path):
        if event >= 0:
            row = values.dates.index(terms.notice_dates[event])
            assert values.deflated_marks[row, path] > 0 or values.paid_fee_cashflows[row, path] < 0
        else:
            assert np.all(values.raw_marks[:, path] >= 0)


def test_independent_policy_rejects_reused_scenarios_and_mismatched_models():
    underlying, terms = _contract()
    evaluation = _market(underlying, terms, 3, 64)
    with pytest.raises(ValueError, match="distinct scenario runs"):
        _evaluate(underlying, terms, evaluation, evaluation)
    copied_prefix = _market(underlying, terms, 3, 64, run_id="relabeled")
    with pytest.raises(ValueError, match="same path prefix"):
        _evaluate(underlying, terms, copied_prefix, evaluation)
    independent = _market(underlying, terms, 7, 64)
    wrong = replace(independent.paths, model_spec_fingerprint="not-the-evaluation-model")
    with pytest.raises(ValueError, match="model, curves, and calendar grid"):
        _evaluate(underlying, terms, replace(independent, paths=wrong), evaluation)


def test_policy_conditions_on_observed_fixing_before_notice():
    underlying, terms = _contract(with_fee=False)
    lagged_index = ql.IborIndex("GBP-test-lagged", ql.Period("6M"), 2, ql.GBPCurrency(),
                               underlying.schedule_calendar, ql.ModifiedFollowing,
                               False, ql.Actual365Fixed())
    underlying = replace(underlying, index=lagged_index)
    # A retained coupon has already fixed, so the full Markov state must
    # include that fixing until notice. The policy has a bounded augmented state.
    first_fixing = _pydate(underlying.index.fixingDate(underlying.floating_schedule[0]))
    dates = (first_fixing + timedelta(days=1), terms.notice_dates[1])
    changed = replace(terms, exercise_dates=dates, effective_exercise_dates=dates,
                      notice_dates=dates, option_payment_dates=dates)
    train, test = _market(underlying, changed, 10, 128), _market(underlying, changed, 11, 128)
    values = _evaluate(underlying, changed, train, test)
    assert values.independent_policy and np.isfinite(values.raw_marks).all()
    assert set(values.exercise_event_by_path) >= {-1, 0, 1}


def test_exercise_ledger_and_unilateral_credit_integration():
    from ingot.adapters.scenario_inputs.exposure_exercise import exercise_exposure_xva
    from ingot.exposure import CreditInputs, NettingAssignments

    underlying, terms = _contract()
    training, evaluation = _market(underlying, terms, 31, 1024), _market(underlying, terms, 61, 512)
    buy = _evaluate(underlying, terms, training, evaluation, trade_id="Buy")
    sell = _evaluate(underlying, terms, training, evaluation, long=False, trade_id="Sell")
    np.testing.assert_array_equal(buy.deflated_exercise_payoffs, -sell.deflated_exercise_payoffs)
    np.testing.assert_array_equal(buy.raw_marks, -sell.raw_marks)
    np.testing.assert_array_equal(buy.paid_coupon_cashflows, -sell.paid_coupon_cashflows)
    np.testing.assert_array_equal(buy.paid_fee_cashflows, -sell.paid_fee_cashflows)
    dates = buy.dates
    years = np.array([(day - ASOF).days / 365.0 for day in dates])
    cp, own = np.exp(-0.02 * years), np.exp(-0.01 * years)
    credit = CreditInputs(dates, tuple(cp), tuple(own), .4, .4, "ACT/365F", "controlled-hazards")
    separate = NettingAssignments(("Buy", "Sell"), ("Long", "Short"))
    result = exercise_exposure_xva((buy, sell), separate, {"Long": credit, "Short": credit})
    for name, value in (("Long", buy), ("Short", sell)):
        marks = value.raw_marks
        expected_epe = np.maximum(marks, 0).mean(axis=1)
        expected_ene = np.maximum(-marks, 0).mean(axis=1)
        np.testing.assert_allclose(result.raw_exposure[name].epe, expected_epe, rtol=1e-12)
        np.testing.assert_allclose(result.raw_exposure[name].ene, expected_ene, rtol=1e-12)
        deflated = marks / value.numeraire_values
        expected_cva = .6 * np.dot(np.maximum(deflated, 0).mean(axis=1)[1:], -np.diff(cp))
        expected_dva = .6 * np.dot(np.maximum(-deflated, 0).mean(axis=1)[1:], -np.diff(own))
        assert result.xva[name].cva == pytest.approx(expected_cva, rel=1e-12)
        assert result.xva[name].dva == pytest.approx(expected_dva, rel=1e-12)
        ledger = result.closeout_inputs[name].payments
        reconstructed = np.zeros_like(marks)
        for day, row in zip(ledger.payment_dates, ledger.amounts):
            reconstructed[dates.index(day)] += row
        np.testing.assert_allclose(reconstructed, value.paid_fee_cashflows + value.paid_coupon_cashflows,
                                   rtol=0.0, atol=1e-10)
        assert any("exercise-fee" in row for row in ledger.payment_ids)
        assert any("exercise-coupon" in row for row in ledger.payment_ids)
    assert result.xva["Long"].cva > 0 and result.xva["Long"].dva > 0
    # The generated paid ledger also enters the existing closeout entrypoint.
    # This is an explicitly controlled numeraire-ratio gap policy, not native
    # CSA or collateral remuneration evidence.
    from ingot.adapters.scenario_inputs.exposure_product_closeout import closeout_with_selected_csa
    from ingot.collateral import CloseoutSchedule, CsaTerms, MarginEventSchedule
    from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
    second_notice = dates.index(terms.notice_dates[-1])
    default_row = second_notice - 1
    closeout_row = next(i for i in range(second_notice + 1, len(dates))
                        if np.any(buy.paid_coupon_cashflows[i] != 0))
    default, closeout = dates[default_row], dates[closeout_row]
    close = closeout_with_selected_csa(
        result.closeout_inputs["Long"], MarginEventSchedule(dates, ()),
        CloseoutSchedule((default,), (closeout,)), result.numeraire_paths,
        CsaTerms(currency=CCY), cashflow_mode="NonePay",
    )
    expected = buy.raw_marks[closeout_row].copy()
    for i in range(default_row + 1, closeout_row + 1):
        expected += (buy.paid_fee_cashflows[i] + buy.paid_coupon_cashflows[i]) * (
            buy.numeraire_values[closeout_row] / buy.numeraire_values[i])
    np.testing.assert_allclose(close.raw_exposure[0], expected, rtol=1e-12, atol=1e-9)
    assert any("exercise-fee" in row for row in close.gap_included_payment_ids[0])
    assert any("exercise-coupon" in row for row in close.gap_included_payment_ids[0])
    default_credit = CreditInputs((ASOF, default), (1.0, cp[default_row]), (1.0, own[default_row]),
                                  .4, .4, "ACT/365F", "controlled-hazards")
    xva_close = integrate_bound_closeout_credit(close, result.numeraire_paths,
        BoundNettingCredit("Long", CCY, buy.identity, "cp", "own", default_credit))
    discounted_gap = expected / buy.numeraire_values[closeout_row]
    assert xva_close.cva == pytest.approx(.6 * (1-cp[default_row]) * np.maximum(discounted_gap, 0).mean())
    assert xva_close.dva == pytest.approx(.6 * (1-own[default_row]) * np.maximum(-discounted_gap, 0).mean())
    cancelled = exercise_exposure_xva((buy, sell), NettingAssignments(("Buy", "Sell"), ("Both", "Both")),
                                       {"Both": credit})
    assert cancelled.xva["Both"].cva == cancelled.xva["Both"].dva == 0
    print(f"heldout standalone long CVA {result.xva['Long'].cva:.6f}, DVA {result.xva['Long'].dva:.6f}; "
          f"netted offset CVA/DVA {cancelled.xva['Both'].cva:.6f}/{cancelled.xva['Both'].dva:.6f}")
    with pytest.raises(ValueError, match="assignment axes"):
        exercise_exposure_xva((sell, buy), separate, {"Long": credit, "Short": credit})
    with pytest.raises(ValueError, match="held-out stochastic policy"):
        diagnostic = price_lgm_exercise_paths(
            underlying, terms, trade_id="Buy", long=True, market=evaluation,
            projection_index=INDEX_NAME, calendar_resolver=lambda _: underlying.schedule_calendar)
        exercise_exposure_xva((diagnostic, sell), separate, {"Long": credit, "Short": credit})


def test_known_fixing_augments_policy_mark_without_future_information():
    from ingot.scenario_pricing.lgm_exercise_policy import apply_exercise_policy
    train = np.zeros((3, 20))
    test = np.zeros((3, 4))
    training_rates = np.linspace(0.001, 0.02, 20)
    evaluation_rates = np.array([0.005, 0.01, 0.015, 0.019])
    train_intrinsic = (10000 * training_rates)[None, :]
    test_intrinsic = (10000 * evaluation_rates)[None, :]
    marks, events, payoffs = apply_exercise_policy(
        train, train_intrinsic, test, test_intrinsic, (2,),
        training_fixings={(1, 0): (training_rates,)},
        evaluation_fixings={(1, 0): (evaluation_rates,)},
    )
    # Before the fixing is known, all paths have the same Markov state; after
    # observation, the already-known coupon rate differentiates the option.
    np.testing.assert_allclose(marks[0], train_intrinsic.mean(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(marks[1], test_intrinsic[0], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(payoffs, test_intrinsic[0])
    assert (events == 0).all()
