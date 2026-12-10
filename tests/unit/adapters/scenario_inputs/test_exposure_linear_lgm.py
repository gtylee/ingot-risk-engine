"""Raw original source LGM marginal integration and full Sobol dimension checks."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from pathlib import Path
import os
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
    build_original_exposure_linear_lgm_xva, build_classic_xva_sensitivity_base,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_market import (
    apply_xva_offset_scenario_to_assembly, build_xva_offset_scenario_state,
    build_xva_sensitivity_market,
)
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    build_exposure_linear_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import (
    price_exposure_heterogeneous_marks,
)
from ingot.adapters.report_inputs.exposure_linear_lgm_reports import render_original_exposure_linear_lgm_reports
from ingot.errors import UnsupportedInputError
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.simulation.cross_asset_paths import _ore_exact_covariance_factor

SOURCE = NATIVE_ROOT / 'Examples/Exposure/Input'
CLASSIC_XVA_SOURCE = Path(os.environ.get(
    "INGOT_PINNED_ENGINE_SOURCE", str(NATIVE_ROOT.parent / "ore-git"),
)) / "Examples/XvaRisk/Input"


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
def test_classic_xva_swap_source_calibrates_and_prices_common_draw_marks():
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
    sensitivity_path = (run.assembly.entrypoint.parent /
                        sensitivity_request.parameter("sensitivityConfigFile"))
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
