"""Raw original source LGM marginal integration and full Sobol dimension checks."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
from datetime import date, timedelta
from dataclasses import replace
import os
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
    build_original_exposure_linear_lgm_xva,
)
from ingot.adapters.report_inputs.exposure_linear_xva_sensitivity_base import (
    build_classic_xva_sensitivity_base,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_market import (
    apply_xva_offset_scenario_to_assembly, build_xva_offset_scenario_state,
    build_xva_sensitivity_market,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity_par import (
    build_xva_par_jacobian_diagnostic,
)
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_curve_identity import exposure_curve_fingerprints
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    build_exposure_linear_calibrated_run,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs,
)
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import (
    price_exposure_heterogeneous_marks,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_reports import render_original_exposure_linear_lgm_reports
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError
from ingot.curve_views import ContinuousCurveView
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.simulation.cross_asset_paths import _ore_exact_covariance_factor

SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input'
CLASSIC_XVA_SOURCE = Path(os.environ.get(
    "INGOT_PINNED_ENGINE_SOURCE", str(NATIVE_ROOT.parent / "ore-git"),
)) / "Examples/XvaRisk/Input"


def test_role_curve_fingerprints_keep_same_reference_structures_distinct():
    asof = date(2016, 2, 5)
    dates = (asof, asof + timedelta(days=365))
    times = (0.0, 1.0)

    def curve(rate, provenance):
        return ContinuousCurveView(
            asof, "ACT/365F", "FlatForward", 2.0, provenance,
            lambda day: (day - asof).days / 365.0,
            lambda time: np.exp(-rate * time),
        )

    discount = curve(0.01, "discount-role")
    forwarding = curve(0.02, "index-role")
    fingerprints = exposure_curve_fingerprints(
        ("shared/reference",), ("shared/reference",),
        {"shared/reference": discount}, {"shared/reference": forwarding},
        lambda _reference, selected: selected, dates, times,
    )
    assert fingerprints["ore-scenario-role:discount:shared/reference"] != fingerprints[
        "ore-scenario-role:projection:shared/reference"]
    assert fingerprints["shared/reference"] == fingerprints[
        "ore-scenario-role:discount:shared/reference"]


def test_sobol_prefix_is_full_dimensional_not_reduced_stream():
    retained = ("IR:CAD", "IR:AUD", "FX:AUDCAD")
    full = retained + ("EQ:equity", "COM:commodity")
    times = (0.0, 0.25, 0.5, 1.0)
    ids = tuple(range(8))
    stream = SobolBridgeStream(7, times, retained, ids, "domestic_cross_asset",
                               full_factor_order=full)
    oracle = SobolBridgeStream(7, times, full, ids, "domestic_cross_asset")
    reduced = SobolBridgeStream(7, times, retained, ids, "domestic_cross_asset")
    draws = stream.draws()
    assert np.array_equal(draws, oracle.draws()[:, :len(retained), :])
    assert not np.array_equal(draws, reduced.draws())

    matrix = np.array([[2, .2, -.1, 0, 0], [.2, 1, .3, .4, 0],
                       [-.1, .3, 2, .2, -.1], [0, .4, .2, 1, .15],
                       [0, 0, -.1, .15, 1]])
    full_factor = _ore_exact_covariance_factor(matrix)
    prefix_factor = _ore_exact_covariance_factor(matrix[:3,:3])
    np.testing.assert_array_equal(full_factor[:3,:3], prefix_factor)
    np.testing.assert_array_equal(full_factor[:3,3:], 0.0)
    np.testing.assert_allclose((full_factor @ oracle.draws()[0])[:3],
                               prefix_factor @ draws[0], atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="prefix"):
        SobolBridgeStream(7, times, retained, ids, "domestic_cross_asset",
                          full_factor_order=full[::-1])


@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original source unavailable")
def test_original_model_projection_retains_full_dimensions_and_rejects_unsupported():
    raw = (SOURCE / "simulation.xml").read_bytes()
    projection = resolve_rates_fx_marginal(raw)
    assert len(projection.model.cross_asset.factor_order) == 9
    assert len(projection.full_factor_order) == 12
    assert len(projection.ignored_inactive_correlations) == 2
    assert len(projection.omitted_factors) == 3
    with pytest.raises(UnsupportedInputError, match="unsupported factor"):
        load_ore_exposure_model(SOURCE / "ore_fx.xml")

    root = ET.fromstring(raw)
    node = ET.SubElement(root.find("./CrossAssetModel"), "CreditNames")
    ET.SubElement(node, "CreditName").text = "BANK"
    with pytest.raises(ValueError, match="active CreditNames"):
        resolve_rates_fx_marginal(ET.tostring(root))


@pytest.mark.skipif(not (CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml").is_file(),
                    reason="pinned classic XVA raw source unavailable")
def test_classic_xva_swap_source_calibrates_and_prices_common_draw_marks(tmp_path):
    run = build_exposure_linear_calibrated_run(
        CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml", path_count=100,
    )
    generated = run.calibrated_run.generated_paths
    scenario = generated.scenarios
    assert generated.stream_seed == 42
    assert len(scenario.path_ids) == 100
    assert len(scenario.grid.calendar_dates) == 177
    assert len(generated.closeout_grid.valuation_dates) == 88
    assert len(generated.closeout_grid.valuation_to_close_out) == 88
    assert run.assembly.product_types == ("Swap",)
    marks = price_exposure_heterogeneous_marks(run)
    assert tuple(marks) == ("Swap_EUR", "Swap_USD")
    assert marks.dates == scenario.grid.calendar_dates
    assert marks.identity == scenario.identity
    assert all(np.isfinite(value).all() for value in marks.values_by_trade.values())
    sensitivity_request = run.assembly.report_request.active_by_name["xvaSensitivity"]
    assert run.assembly.source_files["xvaSensitivityMarketConfigFile"].name == (
        sensitivity_request.parameter("marketConfigFile"))
    sensitivity_path = run.assembly.source_files["xvaSensitivityConfigFile"]
    assert sensitivity_path.name == sensitivity_request.parameter("sensitivityConfigFile")
    run.assembly.assert_sources_unchanged()
    for key in ("xvaSensitivityMarketConfigFile", "xvaSensitivityConfigFile"):
        copied = tmp_path / run.assembly.source_files[key].name
        copied.write_bytes(run.assembly.source_files[key].read_bytes() + b"\n")
        changed_sources = dict(run.assembly.source_files)
        changed_sources[key] = copied
        changed_assembly = replace(run.assembly, source_files=changed_sources)
        with pytest.raises(ExposureMarketAssemblyError, match="resolved Exposure source changed"):
            changed_assembly.assert_sources_unchanged()
    sensitivity = resolve_xva_sensitivity(
        parse_sensitivity_xml(sensitivity_path), run.assembly,
        base_currency=run.assembly.report_request.base_currency,
    )
    assert len(sensitivity.shifts) == 14
    assert 1 + sum(2 if shift.scheme == "central" else 1
                   for shift in sensitivity.shifts) == 16
    sensitivity_market = build_xva_sensitivity_market(run.assembly, sensitivity)
    assert set(sensitivity_market.base_values) == {shift.key for shift in sensitivity.shifts}
    assert all(np.isfinite(value) for value in sensitivity_market.base_values.values())
    discount_node = next(shift.key for shift in sensitivity.shifts
                         if shift.key.kind == "DISCOUNT_CURVE"
                         and shift.key.qualifier == "EUR"
                         and shift.key.coordinate_value("pillar") == "1Y")
    base_state = build_xva_offset_scenario_state(
        run.assembly, sensitivity, sensitivity_market, sensitivity_market.base_values,
        fine_dates=(run.assembly.asof, *scenario.grid.calendar_dates[1:]),
    )
    assert base_state.offsets is None
    bumped_values = dict(sensitivity_market.base_values)
    bumped_values[discount_node] += 0.0001
    bumped_state = build_xva_offset_scenario_state(
        run.assembly, sensitivity, sensitivity_market, bumped_values,
        fine_dates=(run.assembly.asof, *scenario.grid.calendar_dates[1:]),
    )
    assert bumped_state.offsets is not None
    assert bumped_state.role_curve_objects
    bound_reference = run.assembly.roles["pricing"].selector.objects["DiscountingCurves"].values["EUR"]
    offset = bumped_state.offsets.curve(
        role="DiscountingCurves", market_key="EUR", object_reference=bound_reference)
    coarse_grid = sensitivity_market.market.curve_grids["EUR"]
    node_index = coarse_grid.tenors.index("1Y")
    assert offset.log_ratio_at(coarse_grid.times[node_index]) == pytest.approx(
        -0.0001 * coarse_grid.times[node_index], abs=1e-10)
    fine_curve = bumped_state.role_curve_objects[(
        "pricing", "DiscountingCurves", "EUR", bound_reference)]
    source_curve = run.assembly.roles["pricing"].discount_curves["EUR"]
    one_year = ql.Date.from_date(run.assembly.asof) + ql.Period("1Y")
    source_time = source_curve.dayCounter().yearFraction(source_curve.referenceDate(), one_year)
    assert fine_curve.discount(one_year) / source_curve.discount(one_year) == pytest.approx(
        offset.ratio_at(source_time), abs=1e-10)
    assert build_xva_offset_scenario_state(
        run.assembly, sensitivity, sensitivity_market, sensitivity_market.base_values,
        fine_dates=(run.assembly.asof, *scenario.grid.calendar_dates[1:]),
    ).offsets is None
    applied = apply_xva_offset_scenario_to_assembly(run.assembly, bumped_state)
    assert applied.roles["pricing"].discount_curves["EUR"].discount(one_year) == pytest.approx(
        fine_curve.discount(one_year), abs=1e-12)
    xva = build_classic_xva_sensitivity_base(
        CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml", path_count=100,
        calibrated_source=run)
    assert xva.raw_cube.dates == (scenario.grid.calendar_dates[0],
                                  *generated.closeout_grid.valuation_dates)
    assert set(xva.adjustments_by_netting_set) == {"CPTY_A"}
    assert xva.adjustments_by_netting_set["CPTY_A"].cva == pytest.approx(
        60903.11458061968, abs=0.01)


@pytest.mark.skipif(not (CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml").is_file(),
                    reason="pinned classic XVA raw source unavailable")
def test_classic_xva_discount_bump_preserves_grid_and_base_bump_base_identity():
    entrypoint = CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml"
    base = build_exposure_linear_calibrated_run(entrypoint, path_count=100)
    assert base.assembly.roles["lgmcalibration"].selector.requested_configuration == "collateral_inccy"
    assert base.assembly.roles["lgmcalibration"].selector.selected_configuration == "collateral_inccy"
    assert base.assembly.roles["lgmcalibration"].selector.objects[
        "IndexForwardingCurves"].selected_id == "default"
    active = base.assembly.report_request.active_by_name["xvaSensitivity"]
    sensitivity = resolve_xva_sensitivity(
        parse_sensitivity_xml(base.assembly.source_files["xvaSensitivityConfigFile"]),
        base.assembly, base_currency=base.assembly.report_request.base_currency,
    )
    coarse = build_xva_sensitivity_market(base.assembly, sensitivity)
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=base.assembly.ccs_calibration_market,
        role=base.assembly.roles["lgmcalibration"].selector,
        source_files=base.assembly.source_files,
    )
    assert all(basket.discount_curve_role == "IndexForwardingCurves"
               for basket in ir_inputs.baskets.values())
    assert coarse.market.curve_grids["EUR"].tenors == ("1Y", "5Y")
    key = next(shift.key for shift in sensitivity.shifts
               if shift.key.kind == "DISCOUNT_CURVE" and shift.key.qualifier == "EUR"
               and shift.key.coordinate_value("pillar") == "1Y")
    fine_dates = (base.assembly.asof,
                  *base.calibrated_run.generated_paths.scenarios.grid.calendar_dates[1:])

    def recalibrate(values):
        state = build_xva_offset_scenario_state(
            base.assembly, sensitivity, coarse, values, fine_dates=fine_dates)
        shocked_assembly = apply_xva_offset_scenario_to_assembly(base.assembly, state)
        return build_exposure_linear_calibrated_run(
            entrypoint, path_count=100, assembly_override=shocked_assembly)

    base_again = recalibrate(dict(coarse.base_values))
    bumped_values = dict(coarse.base_values)
    bumped_values[key] += 0.0001
    bumped = recalibrate(bumped_values)
    base_paths = base.calibrated_run.generated_paths
    bumped_paths = bumped.calibrated_run.generated_paths
    reset_paths = base_again.calibrated_run.generated_paths
    assert base_paths.stream_seed == bumped_paths.stream_seed == reset_paths.stream_seed == 42
    assert base_paths.stream_algorithm == bumped_paths.stream_algorithm == reset_paths.stream_algorithm
    assert base_paths.full_factor_order == bumped_paths.full_factor_order == reset_paths.full_factor_order
    assert base_paths.scenarios.path_ids == bumped_paths.scenarios.path_ids == reset_paths.scenarios.path_ids
    assert base_paths.scenarios.grid.calendar_dates == bumped_paths.scenarios.grid.calendar_dates
    assert base_paths.scenarios.grid.model_times == bumped_paths.scenarios.grid.model_times
    assert base_paths.scenarios.grid.calendar_dates == reset_paths.scenarios.grid.calendar_dates
    assert base_paths.scenarios.grid.model_times == reset_paths.scenarios.grid.model_times
    base_xva = build_classic_xva_sensitivity_base(
        entrypoint, path_count=100, calibrated_source=base)
    bump_xva = build_classic_xva_sensitivity_base(
        entrypoint, path_count=100, calibrated_source=bumped)
    reset_xva = build_classic_xva_sensitivity_base(
        entrypoint, path_count=100, calibrated_source=base_again)
    base_cva = base_xva.adjustments_by_netting_set["CPTY_A"].cva
    bump_cva = bump_xva.adjustments_by_netting_set["CPTY_A"].cva
    reset_cva = reset_xva.adjustments_by_netting_set["CPTY_A"].cva
    assert base_cva == pytest.approx(60903.11458061968, abs=0.01)
    assert reset_cva == pytest.approx(base_cva, abs=1e-10)
    assert bump_cva != pytest.approx(base_cva, abs=1e-5)


@pytest.mark.skipif(not (CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml").is_file(),
                    reason="pinned classic XVA raw source unavailable")
def test_classic_xva_par_jacobian_uses_source_helpers_and_adjusted_credit_pillars():
    entrypoint = CLASSIC_XVA_SOURCE / "ore_sensi_classic.xml"
    run = build_exposure_linear_calibrated_run(entrypoint, path_count=100)
    active = run.assembly.report_request.active_by_name["xvaSensitivity"]
    sensitivity = resolve_xva_sensitivity(
        parse_sensitivity_xml(run.assembly.source_files["xvaSensitivityConfigFile"]),
        run.assembly, base_currency=run.assembly.report_request.base_currency,
    )
    coarse = build_xva_sensitivity_market(run.assembly, sensitivity)
    diagnostic = build_xva_par_jacobian_diagnostic(
        run.assembly, sensitivity, coarse,
        fine_dates=run.calibrated_run.generated_paths.scenarios.grid.calendar_dates,
        base_currency=run.assembly.report_request.base_currency,
    )
    position = {key: index for index, key in enumerate(diagnostic.keys)}
    eur_5y = next(k for k in diagnostic.keys if k.kind == "DISCOUNT_CURVE"
                  and k.qualifier == "EUR" and k.coordinate_value("pillar") == "5Y")
    usd_5y = next(k for k in diagnostic.keys if k.kind == "DISCOUNT_CURVE"
                  and k.qualifier == "USD" and k.coordinate_value("pillar") == "5Y")
    credit_1y = next(k for k in diagnostic.keys if k.kind == "SURVIVAL_PROBABILITY"
                     and k.coordinate_value("pillar") == "1Y")
    credit_5y = next(k for k in diagnostic.keys if k.kind == "SURVIVAL_PROBABILITY"
                     and k.coordinate_value("pillar") == "5Y")
    assert diagnostic.values[position[eur_5y]][position[usd_5y]] == pytest.approx(
        0.907310360693, abs=5e-11)
    assert diagnostic.values[position[credit_1y]][position[credit_5y]] == pytest.approx(
        -0.001575524273, abs=5e-12)
    assert diagnostic.par_pillars[credit_1y] == "2016-12-20"
    assert diagnostic.par_pillars[credit_5y] == "2020-12-21"
    assert diagnostic.base_quotes == pytest.approx((
        0.02, 0.02, 2.6299828056, -0.006536,
        0.019465591511, 0.02, 0.009141, 0.012404,
        0.006690429884, 0.005976423284,
    ), abs=1e-10)


@pytest.mark.parametrize("case,trade_count,net_count", [
    ("fx", 3, 1), ("capfloor", 3, 2), ("fra", 4, 1),
])
@pytest.mark.skipif(not SOURCE.is_dir(), reason="pinned original source unavailable")
def test_original_rates_fx_calibrates_and_integrates_static_credit(case, trade_count, net_count):
    run = build_original_exposure_linear_lgm_xva(SOURCE / f"ore_{case}.xml", path_count=8)
    generated = run.source.calibrated_run.generated_paths
    assert len(generated.full_factor_order) == 12
    assert len(generated.factor_order) == 9
    assert generated.stream_seed == 42
    assert len(run.raw_cube.dates) == 82
    assert len(run.raw_cube.trade_ids) == trade_count
    assert len(run.profiles_by_netting_set) == net_count
    assert len(run.raw_cube.path_ids) == 8
    assert np.allclose(np.asarray(run.raw_cube.marks)[:, :, 0],
                       np.asarray(run.raw_cube.marks)[:, 0:1, 0], rtol=0, atol=1e-9)
    assert all(v.cva >= 0 and v.dva >= 0 for v in run.adjustments_by_netting_set.values())
    assert run.requested_adjustments == ("CVA",)
    if case == "fra":
        assert run.computed_adjustments == (
            "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP",
            "FBAexAllSP", "FCAexAllSP")
        assert any(value["FBA"] > 0 for value in run.funding_by_netting_set.values())
    else:
        assert run.computed_adjustments == ("CVA",)
        assert all(value["FBA"] == 0 for value in run.funding_by_netting_set.values())
    reports = render_original_exposure_linear_lgm_reports(run)
    assert "xva.csv" in reports
    assert all(f"exposure_trade_{key}.csv" in reports for key in run.raw_cube.trade_ids)
    if case == "fx":
        assert len(run.excluded_expired_trades) == 2
    else:
        assert not run.excluded_expired_trades
