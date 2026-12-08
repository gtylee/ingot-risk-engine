"""Bounded actual MinimalSetup swap on INGOT's identified domestic paths."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest
import QuantLib as ql

from ingot.exposure import numeraire_paths_from_date_path
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.adapters.scenario_inputs.minimal_setup_swap import price_minimal_setup_swap_paths
from ingot.adapters.scenario_inputs.minimal_setup_xva import _extended_gbp_curve, run_minimal_setup_swap_xva
from ingot.simulation import LGMParams, MultiCcyLgmParams
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.random_streams import RandomStreamSpec


NATIVE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


@pytest.fixture(scope="module")
def actual_run():
    if not NATIVE.is_dir() or not PYTHONORE.is_dir():
        pytest.skip("pinned MinimalSetup source trees unavailable")
    return run_minimal_setup_swap_xva(NATIVE, PYTHONORE,
                                      path_count=512, seed=42, run_id="minimal-source-512")


def test_source_model_grid_t0_and_all_date_gain(actual_run):
    run = actual_run
    assert len(run.observation_dates) == 81
    assert len(run.paths.grid.calendar_dates) > 81
    assert run.paths.grid.calendar_dates[0] == run.contract.asof
    assert run.cube.shape == (1, 512, len(run.paths.grid.calendar_dates) - 1, 1)
    assert run.cube.t0("Swap_20y", view="ordinary") == pytest.approx(1335.21417664428, abs=1e-8)
    assert run.cube.t0("Swap_20y", view="simulation") == pytest.approx(run.contract.npv, abs=1e-6)
    assert run.paths.identity.measure == "DOMESTIC_BANK_ACCOUNT"
    assert run.paths.identity.measure_currency == "EUR"
    assert run.fx_target.source_quote_vol == pytest.approx(.129775)
    assert len(run.fx_fit.sigma_values) == 6
    assert run.fx_fit.correlation == ((1., .3, 0.), (.3, 1., 0.), (0., 0., 1.))
    assert max(abs(x) for x in run.fx_fit.price_residuals) < 1e-8
    assert dict(run.fx_fit.curve_digests)["domestic"] == run.eur_fit.result.source_curve_digest
    assert dict(run.fx_fit.curve_digests)["foreign"] == run.gbp_fit.result.source_curve_digest
    assert run.eur_fit.result.success and run.gbp_fit.result.success
    assert max(abs(x) for x in run.eur_fit.repricing_residuals) < 1e-8
    assert max(abs(x) for x in run.gbp_fit.repricing_residuals) < 1e-8
    assert np.all(run.values.marks_eur[-1] == 0)
    gain = run.values.deflated_gain(run.paths)
    t0 = float(run.values.marks_eur[0, 0])
    for date in run.observation_dates:
        row = gain[run.paths.grid.calendar_dates.index(date)]
        se = np.std(row, ddof=1) / np.sqrt(row.size)
        assert abs(np.mean(row) - t0) <= 5 * se + 1e-5


def test_credit_funding_cube_and_seed_replay(actual_run):
    run = actual_run
    assert run.credit_adjustment.cva == pytest.approx(sum(run.credit_adjustment.cva_by_default), abs=1e-10)
    assert run.credit_adjustment.dva == pytest.approx(sum(run.credit_adjustment.dva_by_default), abs=1e-10)
    assert run.credit_adjustment.cva >= 0 and run.credit_adjustment.dva >= 0
    assert run.credit_adjustment.credit_provenance.startswith("source-MinimalSetup:")
    cva_expected = dva_expected = 0.0
    previous_cp = previous_own = 1.0
    for day in run.observation_dates:
        qday = ql.Date.from_date(day)
        cp = run.credit_market.cpty_a.survivalProbability(qday)
        own = run.credit_market.bank.survivalProbability(qday)
        index = run.paths.grid.calendar_dates.index(day)
        discounted = run.values.marks_eur[index] * np.exp(-run.paths.log_domestic_account[index])
        cva_expected += ((1.0 - run.credit_market.cpty_recovery)
                         * np.mean(np.maximum(discounted, 0.0)) * (previous_cp - cp))
        dva_expected += ((1.0 - run.credit_market.bank_recovery)
                         * np.mean(np.maximum(-discounted, 0.0)) * (previous_own - own))
        previous_cp, previous_own = cp, own
    assert run.credit_adjustment.cva == pytest.approx(cva_expected, abs=1e-8)
    assert run.credit_adjustment.dva == pytest.approx(dva_expected, abs=1e-8)
    assert run.funding.fca == run.funding.fba == run.funding.fva == 0
    assert run.cube.paid_flows("CPTY_A", run.contract.rows[0].payment_date, 0) == pytest.approx(
        run.values.paid_eur[run.paths.grid.calendar_dates.index(run.contract.rows[0].payment_date), 0],
        abs=1e-8)
    assert run.cube.deflated(
        numeraire_paths_from_date_path(
            run.paths.grid.calendar_dates, np.exp(run.paths.log_domestic_account),
            clock_id="ACT/365F", identity=run.paths.identity), view="simulation").identity == run.paths.identity
    replay = run_minimal_setup_swap_xva(NATIVE, PYTHONORE, path_count=512, seed=42,
        run_id="minimal-source-512", eur_fit=run.eur_fit, gbp_fit=run.gbp_fit)
    assert np.array_equal(replay.paths.rate_domestic, run.paths.rate_domestic)
    assert np.array_equal(replay.values.marks_eur, run.values.marks_eur)
    assert replay.computed_metrics == run.computed_metrics
    assert "diagnostic_not_requested" in " ".join(run.computed_metrics)
    with pytest.raises(ValueError, match="gain path identity, model, curves or dates"):
        run.values.deflated_gain(replace(run.paths, model_spec_fingerprint="different-model"))


def test_zero_volatility_source_npv_and_paid_gain(actual_run):
    run = actual_run
    gbp = build_minimal_gbp_swaption_basket(PYTHONORE)
    gbp_curve = _extended_gbp_curve(gbp, run.paths.grid.calendar_dates[-1])
    eur_param = LGMParams.constant(0, .03)
    gbp_param = LGMParams.constant(0, .03)
    model = MultiCcyLgmParams({"EUR": eur_param, "GBP": gbp_param},
        {"GBP/EUR": ((), (0.,))}, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    grid = run.paths.grid
    stream = RandomStreamSpec(42, len(grid.calendar_dates) - 1,
                              DOMESTIC_FACTOR_ORDER, (0, 1))
    paths = simulate_domestic(model, {"EUR": run.actual.discount, "GBP": gbp_curve},
        1.0 / run.contract.gbp_per_eur, grid, stream, "EUR", "GBP", run_id="zero-rate-zero-fx")
    values = price_minimal_setup_swap_paths(run.contract, run.actual, paths, eur_param)
    assert values.marks_eur[0, 0] == pytest.approx(run.contract.npv, abs=1e-7)
    assert np.all(values.marks_eur[-1] == 0)
    assert np.allclose(values.deflated_gain(paths), run.contract.npv, rtol=0, atol=1e-6)


def test_missing_source_inputs_rejected_even_when_entrypoint_bytes_change(tmp_path):
    if not NATIVE.is_dir():
        pytest.skip("pinned MinimalSetup source unavailable")
    (tmp_path / "ore.xml").write_bytes((NATIVE / "ore.xml").read_bytes() + b"\n<!-- changed -->\n")
    with pytest.raises(ValueError, match="source input must be a regular file"):
        run_minimal_setup_swap_xva(tmp_path, PYTHONORE, path_count=2, seed=42,
                                   run_id="changed-ore")
