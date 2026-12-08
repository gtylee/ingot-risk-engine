from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT

from dataclasses import replace
from datetime import date
from math import log
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.model_inputs.minimal_setup_joint import calibrate_minimal_setup_joint
from ingot.adapters.model_inputs.minimal_setup import (
    MinimalSetupRunModelContext, build_minimal_setup_joint_path_input,
    resolve_minimal_setup_lgm_calibration,
    resolve_minimal_setup_run_model_context,
)
from ingot.adapters.model_inputs.minimal_setup_fx import (
    resolve_minimal_setup_fx_calibration_input,
)
from ingot.calibration.minimal_setup.joint.fx import cross_cclgm_fx_variance
from ingot.adapters.model_inputs.minimal_setup_gbp import build_minimal_gbp_swaption_basket
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.adapters.scenario_inputs.minimal_setup_joint_paths import (
    _cross_asset_spec, simulate_minimal_setup_joint,
)
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha
from ingot.simulation.cross_asset_lgm import (
    CrossAssetLgmSpec, FxLgmFactor, cross_asset_transition,
)
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.adapters.report_inputs.minimal_setup_xva_joint import (
    postprocess_minimal_setup_joint,
    render_minimal_setup_joint_cubes,
)
from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import run_minimal_setup_joint_xva
from ingot.adapters.minimal_setup_request import resolve_minimal_setup_request


ENGINE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
GBP_PIN = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


@pytest.fixture(scope="module")
def joint():
    return calibrate_minimal_setup_joint(ENGINE, GBP_PIN,
                                         through_date=date(2080, 12, 31), max_alpha=0.2,
                                         max_sigma=0.5)


def test_pinned_minimalsetup_eur_gbp_and_cross_currency_baskets(joint):
    assert len(joint.eur_fit.market_prices) == 11
    assert len(joint.gbp_fit.market_prices) == 11
    assert len(joint.fx_fit.market_prices) == 6
    assert max(map(abs, joint.eur_fit.price_residuals)) <= 1e-8
    assert max(map(abs, joint.gbp_fit.price_residuals)) <= 1e-8
    assert max(map(abs, joint.fx_fit.price_residuals)) <= 1e-8
    assert joint.eur_fit.alpha_values[0] == pytest.approx(.002723325977822455, abs=1e-10)
    assert joint.eur_fit.alpha_values[-1] == pytest.approx(.004543448635407187, abs=1e-10)
    assert joint.gbp_fit.alpha_values[0] == pytest.approx(.0019592890950792105, abs=1e-10)
    assert joint.gbp_fit.alpha_values[-1] == pytest.approx(.0032972321233461317, abs=1e-10)
    assert joint.fx_fit.sigma_values[0] == pytest.approx(.12930888291915732, abs=1e-10)
    assert joint.fx_fit.sigma_values[-1] == pytest.approx(.12613327580079953, abs=1e-10)
    assert joint.eur_fit.alpha_values == pytest.approx((
        .002723325977822455, .002821865102614752, .0029708163857055324,
        .0031716879503729703, .00337020868594884, .003576500593891652,
        .0037759228564876674, .003978462290238479, .004191002063438632,
        .004387353639610937, .004543448635407187), abs=2e-14)
    assert joint.gbp_fit.alpha_values == pytest.approx((
        .0019592890950791897, .002032363436916846, .0021428141504455916,
        .0022912808494749814, .0024392328486366865, .0025889914722894763,
        .002740225611080363, .002889051780343114, .003040341914021925,
        .00319217111711996, .0032972321233504425), abs=2e-14)
    assert joint.fx_fit.sigma_values == pytest.approx((
        .12930888291915732, .128843192871324, .12844566254958795,
        .1280391541339369, .1276101279153094, .12613327580079975), abs=2e-14)
    assert joint.eur_fit.model_clock == "ACT/360"
    assert joint.gbp_fit.model_clock == "ACT/365F"
    assert joint.fx_fit.eur_model_clock == "ACT/360"
    assert joint.fx_fit.gbp_model_clock == "ACT/365F"
    assert joint.fx_fit.process_clock == "Actual/Actual (ISDA)"
    assert joint.process_clock == "Actual/Actual (ISDA)"
    assert joint.measure == "LGM"
    gbp = build_minimal_gbp_swaption_basket(GBP_PIN)
    for target, instrument in zip(gbp.targets, gbp.instruments):
        expected_index, expected_tenor = (
            ("GBP-CMS-1Y", "3M") if target.swap_tenor == "1Y"
            else ("GBP-CMS-30Y", "6M"))
        assert target.swap_index == expected_index
        assert instrument.convention.floating_frequency == expected_tenor
        assert target.price == pytest.approx(target.independent_price, abs=1e-12)
        assert target.price == pytest.approx(instrument.target_price, abs=1e-15)


def test_joint_fit_source_hashes_namespace_and_reject_duplicate_identities(joint):
    hashes = dict(joint.source_hashes)
    assert len(hashes) == len(joint.source_hashes)
    assert joint.fx_fit.source_hashes == joint.source_hashes
    assert hashes["eur-calibration/ore.xml"] != hashes["gbp-calibration/ore.xml"]
    assert hashes["eur-calibration/simulation.xml"] == hashes["gbp-calibration/simulation.xml"]
    assert all("/" in name for name in hashes)

    duplicate_joint_hashes = joint.source_hashes + (joint.source_hashes[0],)
    with pytest.raises(ValueError, match="source identities"):
        replace(joint, source_hashes=duplicate_joint_hashes)

    duplicate_fx_hashes = joint.fx_fit.source_hashes + (joint.fx_fit.source_hashes[0],)
    with pytest.raises(ValueError, match="source identities"):
        replace(joint.fx_fit, source_hashes=duplicate_fx_hashes)


def test_resolved_request_joint_calibration_preserves_market_numerics(joint):
    request = resolve_minimal_setup_request(
        ENGINE / "ore.xml", working_directory=ENGINE.parent)
    resolved = calibrate_minimal_setup_joint(
        request, through_date=date(2080, 12, 31), max_alpha=0.2, max_sigma=0.5)
    for left, right in (
        (resolved.eur_fit.alpha_values, joint.eur_fit.alpha_values),
        (resolved.gbp_fit.alpha_values, joint.gbp_fit.alpha_values),
        (resolved.fx_fit.sigma_values, joint.fx_fit.sigma_values),
        (resolved.eur_fit.model_prices, joint.eur_fit.model_prices),
        (resolved.gbp_fit.model_prices, joint.gbp_fit.model_prices),
        (resolved.fx_fit.model_prices, joint.fx_fit.model_prices),
    ):
        assert left == pytest.approx(right, rel=1e-12, abs=1e-14)
    hashes = dict(resolved.source_hashes)
    assert hashes["eur-calibration/ore.xml"] == hashes["gbp-calibration/ore.xml"]


def test_run_model_context_is_shared_by_ir_fx_and_path_inputs(monkeypatch):
    if not (ENGINE / "simulation.xml").is_file():
        pytest.skip("pinned MinimalSetup simulation source unavailable")
    import ingot.adapters.model_inputs.minimal_setup as model_module
    import ingot.adapters.market_inputs.minimal_setup_fx_vol as fx_module

    parse = model_module.parse_ore_simulation_model
    calls = []

    def count_parse(contents):
        calls.append(contents)
        return parse(contents)

    monkeypatch.setattr(model_module, "parse_ore_simulation_model", count_parse)
    context = resolve_minimal_setup_run_model_context(ENGINE)
    assert len(calls) == 1

    def unexpected_parse(*_args, **_kwargs):
        raise AssertionError("run model context consumer reparsed simulation.xml")

    monkeypatch.setattr(model_module, "parse_ore_simulation_model", unexpected_parse)
    monkeypatch.setattr(fx_module, "parse_ore_simulation_model", unexpected_parse)
    assert context.model.process.resolved_calendar_name == "TARGET,UK"
    with pytest.raises(TypeError, match="unexpected keyword"):
        MinimalSetupRunModelContext(context.source, resolved_calendar_name="NullCalendar")
    eur = resolve_minimal_setup_lgm_calibration(
        ENGINE, "EUR", "ACT/360", model_context=context)
    gbp = resolve_minimal_setup_lgm_calibration(
        GBP_PIN, "GBP", "ACT/365F", model_context=context)
    fx_targets = build_minimal_setup_eurgbp_fx_vol(
        ENGINE, GBP_PIN, model_context=context)
    factors = ("IR:EUR", "IR:GBP", "FX:GBPEUR")
    fx_input = resolve_minimal_setup_fx_calibration_input(
        context, fx_targets, domestic_rate_factor=factors[0],
        foreign_rate_factor=factors[1], fx_factor=factors[2],
        model_day_counter="ACT/365F", domestic_curve_digest="b" * 64,
        foreign_curve_digest="c" * 64)
    path_input = build_minimal_setup_joint_path_input(
        ENGINE, asof=date(2016, 2, 5), path_count=4,
        expected_simulation_sha256=context.source_simulation_sha256,
        model_context=context)

    assert eur.source_simulation_sha256 == gbp.source_simulation_sha256
    assert fx_input.correlation == context.correlation_for(
        factors, require_explicit_pairs=True)
    assert path_input.model_context is context
    assert path_input.model is context.model
    assert path_input.stream.factor_order == context.factor_order
    ql_asof = ql.Date(5, 2, 2016)
    source_calendar = ql.JointCalendar(
        ql.TARGET(), ql.UnitedKingdom(ql.UnitedKingdom.Settlement), ql.JoinHolidays)
    to_date = lambda value: date(value.year(), value.month(), value.dayOfMonth())
    expected_dates = (date(2016, 2, 5),) + tuple(
        to_date(source_calendar.advance(
            ql_asof, ql.Period(6 * index, ql.Months), ql.Following, False))
        for index in range(1, 82))
    assert path_input.grid.calendar_dates == expected_dates
    assert len(calls) == 1


def test_run_model_context_rejects_changed_simulation_source(tmp_path):
    source = ENGINE / "simulation.xml"
    if not source.is_file():
        pytest.skip("pinned MinimalSetup simulation source unavailable")
    import shutil

    shutil.copytree(ENGINE, tmp_path / "input")
    root = tmp_path / "input"
    context = resolve_minimal_setup_run_model_context(root)
    simulation = root / "simulation.xml"
    simulation.write_bytes(simulation.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="simulation source differs"):
        resolve_minimal_setup_lgm_calibration(
            root, "EUR", "ACT/360", model_context=context)


def test_run_model_context_cannot_accept_forged_model_economics():
    if not (ENGINE / "simulation.xml").is_file():
        pytest.skip("pinned MinimalSetup simulation source unavailable")
    context = resolve_minimal_setup_run_model_context(ENGINE)
    assert context.factor_order[:2] == ("IR:EUR", "IR:GBP")
    assert context.correlation_for(("IR:EUR", "IR:GBP"))[0][1] == pytest.approx(.30)

    forged_matrix = [list(row) for row in context.model.cross_asset.correlation]
    forged_matrix[0][1] = forged_matrix[1][0] = .25
    forged_cross_asset = replace(
        context.model.cross_asset,
        correlation=tuple(tuple(row) for row in forged_matrix),
    )
    forged_model = replace(context.model, cross_asset=forged_cross_asset)
    assert forged_model.source_sha256 == context.model.source_sha256
    assert forged_model.cross_asset.correlation[0][1] == .25
    with pytest.raises((ValueError, TypeError), match="init=False"):
        replace(context, model=forged_model)
    with pytest.raises(TypeError):
        type(context)(context.source, forged_model)


def test_pinned_crosscclgm_target_prices_independent_black_reprice(joint):
    targets = build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN).targets
    assert len(targets) == 6
    for i, target in enumerate(targets):
        assert target.target_eur_per_gbp == pytest.approx(joint.fx_fit.market_prices[i], abs=1e-15)
        assert target.helper_forward == pytest.approx(joint.fx_fit.target_forwards[i], abs=1e-15)
        assert target.date_forward == pytest.approx(joint.fx_fit.date_forwards[i], abs=1e-15)
        assert joint.fx_fit.model_forwards[i] == pytest.approx(target.date_forward, abs=1e-12)
        variance = cross_cclgm_fx_variance(target.eur_time, joint.eur_params,
            joint.gbp_params, joint.fx_fit.sigma_times, joint.fx_fit.sigma_values,
            joint.model_correlation)
        assert variance == pytest.approx(joint.fx_fit.model_variances[i], abs=1e-12)
        independent_process_covariance = cross_asset_transition(
            _cross_asset_spec(joint), 0.0, target.eur_time).covariance
        independent_process_covariance = np.asarray(independent_process_covariance)
        assert independent_process_covariance[2, 2] == pytest.approx(variance, abs=2e-12)
        option = ql.Option.Call if joint.fx_fit.option_types[i] == "Call" else ql.Option.Put
        price = ql.blackFormula(option, joint.fx_fit.strikes[i],
            joint.fx_fit.model_forwards[i], np.sqrt(variance),
            joint.fx_fit.domestic_discounts[i])
        assert price == pytest.approx(joint.fx_fit.model_prices[i], abs=1e-12)
    # FxEqOptionHelper discounts both currencies at its EUR time, whereas
    # AnalyticCcLgmFxOptionEngine uses dated discount factors for its forward.
    # Preserve and expose this source convention difference; it is not fitted away.
    gaps = tuple(abs(a - b) for a, b in zip(joint.fx_fit.target_forwards,
                                            joint.fx_fit.date_forwards))
    assert max(gaps) > 0.004
    assert gaps[-1] == pytest.approx(0.004066944325841204, abs=1e-12)


def _independent_process_moments(joint, start: float, end: float):
    """Direct high-order quadrature of the pinned CrossAssetStateProcess rows."""
    eur, gbp = joint.eur_params, joint.gbp_params
    me, mg = LGM1F(eur), LGM1F(gbp)
    he_b, hg_b = me.H(end), mg.H(end)
    edges = sorted({start, end,
        *(t for p in (eur, gbp) for t in (*p.alpha_times, *p.kappa_times)
          if start < t < end),
        *(t for t in joint.fx_fit.sigma_times if start < t < end)})
    nodes, weights = np.polynomial.legendre.leggauss(256)
    rho = np.asarray(joint.model_correlation)
    covariance = np.zeros((3, 3))
    drift_gbp = 0.0
    for left, right in zip(edges, edges[1:]):
        us = 0.5 * (right + left) + 0.5 * (right - left) * nodes
        ws = 0.5 * (right - left) * weights
        for t, w in zip(us, ws):
            t = float(t)
            ae, ag = effective_alpha(eur, t), effective_alpha(gbp, t)
            sigma = joint.fx_fit.sigma_values[
                int(np.searchsorted(joint.fx_fit.sigma_times, t, side="right"))]
            diffusion = np.asarray([
                [ae, 0.0, 0.0],
                [0.0, ag, 0.0],
                [(he_b - me.H(t)) * ae, -(hg_b - mg.H(t)) * ag, sigma],
            ])
            covariance += w * diffusion @ rho @ diffusion.T
            drift_gbp += w * (-mg.H(t) * ag * ag + me.H(t) * ae * ag * rho[0, 1])
    carry = log(joint.gbp_curve.discount(end) / joint.gbp_curve.discount(start)
                * joint.eur_curve.discount(start) / joint.eur_curve.discount(end))
    # Evaluate the exact source fx_expectation_1 equation independently.
    int_he2, int_hg2, int_h_ehg = 0.0, 0.0, 0.0
    int_he_ag, int_hg_ag2, int_sigma2 = 0.0, 0.0, 0.0
    for left, right in zip(edges, edges[1:]):
        us = 0.5 * (right + left) + 0.5 * (right - left) * nodes
        ws = 0.5 * (right - left) * weights
        for t, w in zip(us, ws):
            t = float(t)
            ae, ag = effective_alpha(eur, t), effective_alpha(gbp, t)
            sigma = joint.fx_fit.sigma_values[
                int(np.searchsorted(joint.fx_fit.sigma_times, t, side="right"))]
            int_he2 += w * me.H(t)**2 * ae * ae
            int_hg2 += w * mg.H(t)**2 * ag * ag
            int_h_ehg += w * me.H(t) * mg.H(t) * ae * ag
            int_he_ag += w * me.H(t) * ae * ag
            int_hg_ag2 += w * mg.H(t) * ag * ag
            int_sigma2 += w * sigma * sigma
    drift_fx = carry - 0.5 * int_sigma2
    drift_fx += 0.5 * (he_b**2 * me.zeta(end) - me.H(start)**2 * me.zeta(start) - int_he2)
    drift_fx -= 0.5 * (hg_b**2 * mg.zeta(end) - mg.H(start)**2 * mg.zeta(start) - int_hg2)
    drift_fx -= hg_b * (-int_hg_ag2 + int_he_ag * rho[0, 1])
    drift_fx += -int_hg2 + int_h_ehg * rho[0, 1]
    means = np.asarray((0.0, drift_gbp, drift_fx))
    return means, covariance


def test_exact_transition_matches_independent_native_formula_and_fx_carry(joint):
    start, end = 0.9, 1.2  # crosses the EUR ACT/360 calibration knot in process time
    moments = cross_asset_transition(_cross_asset_spec(joint), start, end)
    mean, covariance = np.asarray(moments.mean), np.asarray(moments.covariance)
    expected_mean, expected_covariance = _independent_process_moments(joint, start, end)
    assert mean == pytest.approx(expected_mean, abs=2e-12, rel=2e-12)
    assert covariance == pytest.approx(expected_covariance, abs=2e-12, rel=2e-12)
    assert covariance[0, 0] == pytest.approx(
        LGM1F(joint.eur_params).zeta(end) - LGM1F(joint.eur_params).zeta(start), abs=0)
    assert covariance[1, 1] == pytest.approx(
        LGM1F(joint.gbp_params).zeta(end) - LGM1F(joint.gbp_params).zeta(start), abs=0)

    zero_params_eur = LGMParams.constant(0.0, 0.03,
        model_reference_date=joint.eur_params.model_reference_date,
        model_day_counter="ACT/360", provenance="manual-zero-vol")
    zero_params_gbp = LGMParams.constant(0.0, 0.03,
        model_reference_date=joint.gbp_params.model_reference_date,
        model_day_counter="ACT/365F", provenance="manual-zero-vol")
    deterministic = CrossAssetLgmSpec("EUR", ("EUR", "GBP"),
        (("EUR", zero_params_eur), ("GBP", zero_params_gbp)),
        (("EUR", joint.eur_curve), ("GBP", joint.gbp_curve)),
        (FxLgmFactor("GBP", "EUR", (), (0.0,)),), joint.model_correlation,
        "LGM", "Actual/Actual (ISDA)")
    carry_moments = cross_asset_transition(deterministic, start, end)
    carry_mean = np.asarray(carry_moments.mean)
    carry_covariance = np.asarray(carry_moments.covariance)
    expected_carry = log(joint.gbp_curve.discount(end) / joint.gbp_curve.discount(start)
                         * joint.eur_curve.discount(start) / joint.eur_curve.discount(end))
    assert carry_mean == pytest.approx((0.0, 0.0, expected_carry), abs=1e-14)
    assert carry_covariance == pytest.approx(np.zeros((3, 3)), abs=1e-16)


def test_joint_paths_use_exact_source_actual_actual_sobol_eur_prefix(joint):
    path_input = build_minimal_setup_joint_path_input(ENGINE,
        asof=joint.eur_fit.model_reference_date, path_count=1000,
        expected_simulation_sha256=dict(joint.source_hashes)["eur-calibration/simulation.xml"])
    paths = simulate_minimal_setup_joint(joint, path_input, path_count=50)
    assert len(paths.grid.calendar_dates) == 82
    assert paths.grid.calendar_dates[-1] == date(2056, 8, 7)
    assert paths.grid.model_clock == "Actual/Actual (ISDA)"
    assert paths.identity.measure == "LGM"
    assert joint.eur_params.model_day_counter == "ACT/360"
    assert joint.gbp_params.model_day_counter == "ACT/365F"
    assert joint.eur_curve.day_counter == "ACT/360"
    assert joint.gbp_curve.day_counter == "ACT/365F"

    stream = SobolBridgeStream(42, paths.grid.model_times,
        ("IR:EUR", "IR:GBP", "FX:GBPEUR"), tuple(range(1000)),
        "domestic_cross_asset")
    draws = stream.draws(path_count=50)
    model = LGM1F(joint.eur_params)
    expected = np.zeros_like(paths.eur_state)
    for step, (left, right) in enumerate(zip(paths.grid.model_times,
                                             paths.grid.model_times[1:])):
        expected[step + 1] = expected[step] + np.sqrt(
            model.zeta(right) - model.zeta(left)) * draws[step, 0]
    assert np.array_equal(paths.eur_state, expected)
    assert paths.fx_spot[0] == pytest.approx(np.full(50, joint.gbpeur_spot), abs=1e-15)
    assert paths.stream_seed == 42
    assert paths.source_factor_order == ("IR:EUR", "IR:GBP", "FX:GBPEUR")


def test_joint_paths_reject_different_source_process_xml(joint, tmp_path):
    modified = tmp_path / "source"
    modified.mkdir()
    raw = (ENGINE / "simulation.xml").read_text()
    (modified / "simulation.xml").write_text(raw.replace("<Seed>42</Seed>", "<Seed>43</Seed>"))
    with pytest.raises(ValueError, match="process/model configuration differs"):
        bad_input = build_minimal_setup_joint_path_input(modified,
            asof=joint.eur_fit.model_reference_date, path_count=8,
            expected_simulation_sha256=dict(joint.source_hashes)["eur-calibration/simulation.xml"])
        simulate_minimal_setup_joint(joint, bad_input, path_count=8)


def test_joint_pathwise_swap_xva_binds_source_and_emits_ore_cube_schema(joint):
    run = run_minimal_setup_joint_xva(
        ENGINE, GBP_PIN, path_count=4, run_id="joint-xva-test", calibration=joint)
    reports = postprocess_minimal_setup_joint(run)
    # Retain the exact numerical source/cube lineage gate after switching to
    # compact storage: change one future path mark while keeping all axes,
    # identity, time-zero NPV and credit/calibration fields unchanged.
    changed = np.asarray(run.portfolio_cube.marks.marks).copy()
    changed[0, 1, 1] = np.nextafter(changed[0, 1, 1], np.inf)
    altered = replace(run.portfolio_cube,
                      marks=replace(run.portfolio_cube.marks, marks=changed))
    with pytest.raises(ValueError, match="raw marks or one-trade netting cube were altered"):
        postprocess_minimal_setup_joint(replace(run, portfolio_cube=altered))
    assert run.paths.identity.measure == "LGM"
    assert run.paths.grid.model_clock == "Actual/Actual (ISDA)"
    assert run.paths.source_factor_order == ("IR:EUR", "IR:GBP", "FX:GBPEUR")
    assert run.raw_marks_eur.shape == (82, 4)
    assert np.allclose(run.raw_marks_eur[0], run.contract.npv, rtol=0, atol=0)
    assert reports.requested_samples == 1000
    assert reports.actual_samples == 4
    assert reports.sample_count_status == "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH"
    assert reports.simulation_t0_npv == pytest.approx(run.contract.npv, abs=1e-8)
    assert reports.xva_report.columns[0] == "#TradeId"

    from ingot.exposure.kernels import numeraire_paths_from_date_path
    discounted = run.portfolio_cube.deflated(
        numeraire_paths_from_date_path(
            run.paths.grid.calendar_dates, run.numeraires_eur,
            clock_id=run.paths.grid.model_clock, identity=run.paths.identity),
        view="ordinary_overlay")
    raw_csv, net_csv = render_minimal_setup_joint_cubes(discounted)
    assert raw_csv.splitlines()[0] == "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value"
    assert net_csv.splitlines()[0] == raw_csv.splitlines()[0]
    assert len(raw_csv.splitlines()) == 1 + 1 + 81 * 4
    assert len(net_csv.splitlines()) == len(raw_csv.splitlines())
    assert raw_csv.splitlines()[1].startswith("Swap_20y,CPTY_A,0,2016-02-05,0,0,")
    assert raw_csv.splitlines()[-1].startswith("Swap_20y,CPTY_A,81,2056-08-07,4,0,")

    request = resolve_minimal_setup_request(
        ENGINE / "ore.xml", working_directory=ENGINE.parent)
    resolved_run = run_minimal_setup_joint_xva(
        request, path_count=4, run_id="joint-xva-test")
    resolved_reports = postprocess_minimal_setup_joint(resolved_run)
    assert np.allclose(resolved_run.paths.eur_state, run.paths.eur_state,
                       rtol=1e-12, atol=1e-14)
    assert np.allclose(resolved_run.paths.gbp_state, run.paths.gbp_state,
                       rtol=1e-12, atol=1e-14)
    assert np.allclose(resolved_run.raw_marks_eur, run.raw_marks_eur,
                       rtol=1e-12, atol=1e-10)
    assert resolved_reports.netting_exposure_report.to_csv() == reports.netting_exposure_report.to_csv()
    assert resolved_reports.xva_report.to_csv() == reports.xva_report.to_csv()

