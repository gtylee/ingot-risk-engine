from __future__ import annotations

from hashlib import sha256
from datetime import date
from dataclasses import replace
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_model_config import transform_lgm_parameters
from ingot.adapters.scenario_inputs.ore_exposure_calendar import resolve_process_calendar
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureScenarioMarket, _GridCurveView, generate_ore_exposure_paths,
)
from ingot.errors import UnsupportedInputError
from ingot.simulation.lgm import LGM1F


_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _ROOT / "tests/fixtures/ore_exposure_model/Exposure/Input/ore_measure_lgm_fixed.xml"
_FACTOR_ORDER = (
    "IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY",
    "FX:USDEUR", "FX:GBPEUR", "FX:CHFEUR", "FX:JPYEUR",
)


def _market(source):
    asof = ql.Date(source.asof.day, source.asof.month, source.asof.year)
    day_counter = ql.ActualActual(ql.ActualActual.ISDA)
    discount_refs = {ref for _, ref in (*source.model_discount_references,
                                         *source.scenario_discount_references)}
    forward_refs = {ref for _, ref in source.forward_references}
    all_refs = discount_refs | forward_refs
    curves = {
        ref: ql.FlatForward(asof, 0.02 + i * 0.001, day_counter, ql.Continuous)
        for i, ref in enumerate(sorted(all_refs))
    }
    fx_spots = {
        binding.source_reference: value
        for binding, value in zip(source.fx_spot_bindings, (1.12, 0.82, 1.10, 130.0))
    }
    references = all_refs | set(fx_spots)
    return OreExposureScenarioMarket(
        source.asof,
        {ref: curves[ref] for ref in discount_refs},
        {ref: curves[ref] for ref in forward_refs},
        fx_spots,
        {name: role.selected_configuration for name, role in source.market_roles.items()},
        {ref: f"test-source:{ref}" for ref in references},
        {"test_market": sha256(b"explicit synthetic market used only by this test").hexdigest()},
    ), curves


def test_original_fixed_exposure_input_resolves_full_model_and_clocks():
    source = load_ore_exposure_model(_SOURCE)

    assert source.asof.isoformat() == "2016-02-05"
    assert source.model.cross_asset.currencies == ("EUR", "USD", "GBP", "CHF", "JPY")
    assert source.model.cross_asset.factor_order == _FACTOR_ORDER
    assert source.model.process.seed == 42
    assert source.model.process.samples == 1000
    assert source.model.process.ordering == "Steps"
    assert source.model.process.direction_integers == "JoeKuoD7"
    assert source.model.process.day_counter == "Actual/Actual (ISDA)"
    assert source.grid.model_clock == "Actual/Actual (ISDA)"
    assert len(source.grid.calendar_dates) == 243
    assert source.stream.factor_order == _FACTOR_ORDER
    assert len(source.model_discount_references) == 5
    assert len(source.scenario_discount_references) == 5
    assert len(source.forward_references) == 8
    assert source.model_discount_references == (
        ("EUR", "Yield/EUR/EUR6M"), ("USD", "Yield/USD/USD3M"),
        ("GBP", "Yield/GBP/GBP6M"), ("CHF", "Yield/CHF/CHF6M"),
        ("JPY", "Yield/JPY/JPY6M"),
    )
    assert source.scenario_discount_references == source.model_discount_references
    assert source.forward_references == (
        ("EUR-EURIBOR-6M", "Yield/EUR/EUR6M"),
        ("EUR-EURIBOR-3M", "Yield/EUR/EUR3M"),
        ("EUR-EONIA", "Yield/EUR/EUR1D"),
        ("USD-LIBOR-3M", "Yield/USD/USD3M"),
        ("GBP-LIBOR-6M", "Yield/GBP/GBP6M"),
        ("GBP-LIBOR-3M", "Yield/GBP/GBP3M"),
        ("CHF-LIBOR-6M", "Yield/CHF/CHF6M"),
        ("JPY-LIBOR-6M", "Yield/JPY/JPY6M"),
    )
    assert tuple(item.source_reference for item in source.fx_spot_bindings) == (
        "FX/EUR/USD", "FX/EUR/GBP", "FX/EUR/CHF", "FX/EUR/JPY",
    )
    assert all(item.invert_source_quote for item in source.fx_spot_bindings)
    assert all(not item.active for item in source.calibration_inputs)
    assert len(source.calibration_inputs) == 9
    assert all(len(item.expiries) == 11 for item in source.calibration_inputs[:5])
    assert all(len(item.expiries) == 6 for item in source.calibration_inputs[5:])
    chf_holidays = dict((name, holidays) for name, holidays, _ in source.calendar_adjustments)["CHF"]
    assert chf_holidays == tuple(
        date.fromisoformat(value) for value in ("2019-12-24", "2019-12-31", "2020-12-24", "2020-12-31")
    )
    calendar = resolve_process_calendar(
        source.model.process.calendar, source.asof, source.model.process.grid_input,
        source.calendar_adjustments,
    )
    assert calendar.isHoliday(ql.Date(24, 12, 2019))
    assert {name for name, _ in source.source_sha256} == {
        "ore_xml", "simulation_xml", "market_config_xml", "calendar_adjustments_xml",
    }


def test_omitted_scenario_and_default_sobol_options_reach_live_exposure_stream(tmp_path):
    """Exercise the entrypoint loader and stream builder, not just XML parsing."""
    case = tmp_path / "ore_exposure_model"
    shutil.copytree(_ROOT / "tests/fixtures/ore_exposure_model", case)
    entry = case / "Exposure/Input/ore_measure_lgm_fixed.xml"
    simulation = case / "Exposure/Input/simulation_lgm_fixed.xml"
    tree = ET.parse(simulation)
    params = tree.find("./Parameters")
    assert params is not None
    for name in ("Scenario", "Ordering", "DirectionIntegers"):
        node = params.find(name)
        assert node is not None
        params.remove(node)
    tree.write(simulation)

    implicit = load_ore_exposure_model(entry)
    assert implicit.model.process.scenario == "Simple"
    assert (implicit.model.process.ordering,
            implicit.model.process.direction_integers) == ("Steps", "JoeKuoD7")
    assert implicit.stream.seed == implicit.model.process.seed == 42
    assert implicit.stream.path_ids == tuple(range(implicit.model.process.samples))
    assert implicit.stream.factor_order == implicit.model.cross_asset.factor_order

    params.append(ET.Element("Scenario"))
    params[-1].text = "Simple"
    params.append(ET.Element("Ordering"))
    params[-1].text = "Steps"
    params.append(ET.Element("DirectionIntegers"))
    params[-1].text = "JoeKuoD7"
    tree.write(simulation)
    explicit = load_ore_exposure_model(entry)
    assert np.array_equal(implicit.stream.draws(path_count=4),
                          explicit.stream.draws(path_count=4))


def test_live_exposure_loader_refuses_valid_nondefault_sobol_stream(tmp_path):
    """Do not map a valid but unverified native stream onto the default QL stream."""
    case = tmp_path / "ore_exposure_model"
    shutil.copytree(_ROOT / "tests/fixtures/ore_exposure_model", case)
    entry = case / "Exposure/Input/ore_measure_lgm_fixed.xml"
    simulation = case / "Exposure/Input/simulation_lgm_fixed.xml"
    tree = ET.parse(simulation)
    params = tree.find("./Parameters")
    assert params is not None
    params.find("Ordering").text = "Factors"
    tree.write(simulation)

    with pytest.raises(UnsupportedInputError,
                       match="Exposure path generation supports SobolBrownianBridge Steps JoeKuoD7"):
        load_ore_exposure_model(entry)


def test_calibrated_lgm_parameter_transform_supports_zero_shift_and_nonunit_scaling():
    source = load_ore_exposure_model(_SOURCE)
    config = source.model.cross_asset.rate_models[0]
    fields = dict(config.fields)
    fields["ParameterTransformation/ShiftHorizon"] = "0.0"
    fields["ParameterTransformation/Scaling"] = "1.35"
    config = replace(config, fields=tuple(fields.items()))
    params = replace(dict(source.rate_params)["EUR"], shift=0.0, scaling=1.0)

    transformed = transform_lgm_parameters(params, config)

    assert transformed.shift == 0.0
    assert transformed.scaling == 1.35
    assert transformed.alpha_times == params.alpha_times
    assert transformed.alpha_values == params.alpha_values
    assert transformed.kappa_values == params.kappa_values
    fields["ParameterTransformation/ShiftHorizon"] = "5.0"
    shifted = transform_lgm_parameters(params, replace(config, fields=tuple(fields.items())))
    assert shifted.shift == pytest.approx(-LGM1F(params).H(5.0), abs=1e-14)
    assert shifted.scaling == 1.35


def test_grid_curve_view_records_native_source_extrapolation_and_grid_bound():
    source = load_ore_exposure_model(_SOURCE)
    market, curves = _market(source)
    reference = source.model_discount_references[0][1]
    curve = curves[reference]
    bounded = _GridCurveView(reference, curve, source, market.object_provenance[reference])
    assert "event-grid-bounded" in bounded.extrapolation_policy
    assert "source-extrapolation-disabled" in bounded.extrapolation_policy
    with pytest.raises(ValueError, match="configured ORE event dates"):
        bounded.discount(source.grid.model_times[0] + 1e-6)

    curve.enableExtrapolation()
    enabled = _GridCurveView(reference, curve, source, market.object_provenance[reference])
    assert "source-extrapolation-enabled" in enabled.extrapolation_policy


def test_grid_curve_view_uses_only_explicit_source_extrapolation_beyond_curve_horizon():
    source = load_ore_exposure_model(_SOURCE)
    market, _curves = _market(source)
    reference = source.model_discount_references[0][1]
    asof = ql.Date(source.asof.day, source.asof.month, source.asof.year)
    short_end = ql.Date(source.asof.day, source.asof.month, source.asof.year + 1)
    short_curve = ql.DiscountCurve(
        [asof, short_end], [1.0, 0.98], ql.ActualActual(ql.ActualActual.ISDA))
    with pytest.raises(UnsupportedInputError, match="does not cover the ORE simulation grid"):
        _GridCurveView(reference, short_curve, source, market.object_provenance[reference])

    short_curve.enableExtrapolation()
    view = _GridCurveView(reference, short_curve, source, market.object_provenance[reference])
    last_time = source.grid.model_times[-1]
    last_date = source.grid.calendar_dates[-1]
    expected = short_curve.discount(last_time, True)
    assert "event-grid-uses-source-extrapolation" in view.extrapolation_policy
    assert view.discount(last_time) == pytest.approx(expected, abs=1e-14)
    assert view.discount_at_date(last_date) == pytest.approx(
        short_curve.discount(ql.Date.from_date(last_date), True), abs=1e-14)
    with pytest.raises(ValueError, match="configured ORE event dates"):
        view.discount(last_time - 1e-6)


def test_original_input_paths_preserve_full_factor_axis_and_reproduce():
    source = load_ore_exposure_model(_SOURCE)
    market, curves = _market(source)

    generated = generate_ore_exposure_paths(source, market)
    repeated = generate_ore_exposure_paths(source, market)
    with pytest.raises(ValueError, match="run_id must be nonempty"):
        generate_ore_exposure_paths(source, market, path_count=4, run_id=" ")
    paths = generated.scenarios

    assert generated.factor_order == _FACTOR_ORDER
    assert generated.stream_seed == 42
    assert generated.stream_algorithm == source.stream.algorithm
    assert generated.market_references == tuple(sorted(set(market.object_provenance)))
    assert generated.model_discount_references == source.model_discount_references
    assert generated.scenario_discount_references == source.scenario_discount_references
    assert generated.forward_references == source.forward_references
    assert generated.fx_spot_bindings == source.fx_spot_bindings
    assert dict(generated.market_role_configurations) == {
        key: value.selected_configuration for key, value in source.market_roles.items()
    }
    assert len(generated.source_sha256) == len(source.source_sha256) + 1
    assert paths.path_ids == tuple(range(1000))
    assert tuple(paths.rate_states) == ("EUR", "USD", "GBP", "CHF", "JPY")
    assert tuple(paths.fx_spots) == ("USDEUR", "GBPEUR", "CHFEUR", "JPYEUR")
    assert tuple(paths.numeraires) == ("EUR", "USD", "GBP", "CHF", "JPY")
    assert all(np.allclose(value[0], 0.0, atol=0.0, rtol=0.0)
               for value in paths.rate_states.values())
    assert all(np.allclose(value[0], value[0, 0], atol=1e-14, rtol=0.0)
               for value in paths.fx_spots.values())
    assert all(np.allclose(value[0], 1.0, atol=1e-12, rtol=0.0)
               for value in paths.numeraires.values())
    for field in ("rate_states", "fx_spots", "numeraires"):
        first, second = getattr(paths, field), getattr(repeated.scenarios, field)
        for key in first:
            assert np.array_equal(first[key], second[key])

    # Under the EUR LGM numeraire, a one-year zero-coupon bond is a martingale.
    eur_params = dict(source.rate_params)["EUR"]
    eur_curve = curves[dict(source.model_discount_references)["EUR"]]
    model = LGM1F(eur_params)
    t_index, maturity_index = 1, 12
    t, maturity = paths.grid.model_times[t_index], paths.grid.model_times[maturity_index]
    conditional = model.conditional_bond(
        t, maturity, paths.rate_states["EUR"][t_index], eur_curve)
    discounted = conditional / paths.numeraires["EUR"][t_index]
    standard_error = discounted.std(ddof=1) / np.sqrt(len(paths.path_ids))
    assert abs(discounted.mean() - eur_curve.discount(maturity)) <= 5 * standard_error

    # EUR/USD is quoted USD per EUR in the source file, while ORE's model
    # factor is USD/EUR (EUR per USD); its one-month forward mean is analytic.
    binding = source.fx_spot_bindings[0]
    pair = binding.model_pair
    initial = 1.0 / market.fx_spots[binding.source_reference]
    model_refs = dict(source.model_discount_references)
    event_date = paths.grid.calendar_dates[1]
    qevent = ql.Date(event_date.day, event_date.month, event_date.year)
    expected = initial * curves[model_refs["USD"]].discount(qevent) / curves[model_refs["EUR"]].discount(qevent)
    sample = paths.fx_spots[pair][1]
    standard_error = sample.std(ddof=1) / np.sqrt(len(paths.path_ids))
    assert abs(sample.mean() - expected) <= 5 * standard_error


def test_role_selected_curve_contexts_preserve_shared_reference_and_a_b_a(tmp_path):
    """Role maps keep calibration/simulation objects distinct for shared IDs."""
    fixture = tmp_path / "ore"
    shutil.copytree(_ROOT / "tests/fixtures/ore_exposure_model", fixture)
    entry = fixture / "Exposure/Input/ore_measure_lgm_fixed.xml"
    tree = ET.parse(entry)
    selectors = {node.get("name"): node for node in tree.findall("./Markets/Parameter")}
    selectors["pricing"].text = "xois_usd"
    selectors["lgmcalibration"].text = "libor"
    selectors["fxcalibration"].text = "xois_usd"
    selectors["simulation"].text = "xois_eur"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    source = load_ore_exposure_model(entry)
    assert {role: resolved.selected_configuration
            for role, resolved in source.market_roles.items()} == {
                "lgmcalibration": "libor", "fxcalibration": "xois_usd",
                "eqcalibration": "libor", "pricing": "xois_usd",
                "simulation": "xois_eur",
            }
    calibration_refs = dict(source.model_discount_references)
    simulation_refs = dict(source.scenario_discount_references)
    shared = set(calibration_refs.values()) & set(simulation_refs.values())
    assert shared == {"Yield/JPY/JPY6M"}

    market, _ = _market(source)
    shared_ref = next(iter(shared))
    asof = ql.Date.from_date(source.asof)
    clock = ql.ActualActual(ql.ActualActual.ISDA)
    # Identical text IDs have separate selected objects and source-role maps.
    sim_curve = market.discount_curves[shared_ref]
    cal_curve = ql.FlatForward(asof, 0.045, clock, ql.Continuous)
    cal_curves = {
        reference: (cal_curve if reference == shared_ref else market.discount_curves[reference])
        for reference in calibration_refs.values()
    }
    market = replace(market, calibration_discount_curves=cal_curves)
    assert market.discount_curves[shared_ref] is sim_curve
    assert market.calibration_discount_curves[shared_ref] is cal_curve
    assert market.discount_curves[shared_ref] is not market.calibration_discount_curves[shared_ref]

    def paths(selected_market):
        return generate_ore_exposure_paths(source, selected_market, path_count=64).scenarios

    cal_a_generated = generate_ore_exposure_paths(source, market, path_count=64)
    cal_a = cal_a_generated.scenarios
    assert dict(cal_a_generated.market_role_configurations)["pricing"] == "xois_usd"
    sim_role_fingerprint = cal_a.curve_fingerprints[
        f"ore-scenario-role:discount:{shared_ref}"]
    assert cal_a.curve_fingerprints["JPY"] != sim_role_fingerprint
    cal_b_curve = ql.ZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(cal_curve),
        ql.QuoteHandle(ql.SimpleQuote(0.001)),
    )
    cal_b = replace(market, calibration_discount_curves={
        **market.calibration_discount_curves, shared_ref: cal_b_curve,
    })
    cal_b_paths = paths(cal_b)
    cal_a_again = paths(market)
    assert market.discount_curves[shared_ref] is cal_b.discount_curves[shared_ref]
    assert cal_a.curve_fingerprints != cal_b_paths.curve_fingerprints
    assert not np.array_equal(cal_a.numeraires["JPY"], cal_b_paths.numeraires["JPY"])
    assert not np.array_equal(cal_a.fx_spots["JPYEUR"], cal_b_paths.fx_spots["JPYEUR"])
    for field in ("rate_states", "fx_spots", "numeraires"):
        for key in getattr(cal_a, field):
            np.testing.assert_array_equal(getattr(cal_a, field)[key],
                                          getattr(cal_a_again, field)[key])

    # Reverse the selected curve role: keep calibration fixed and put the
    # shared ID in the simulation binding used by the model context.
    sim_source = replace(
        source,
        model_discount_references=source.scenario_discount_references,
        model_discount_role="simulation",
    )
    sim_a = generate_ore_exposure_paths(sim_source, market, path_count=64).scenarios
    sim_b_curve = ql.ZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(sim_curve),
        ql.QuoteHandle(ql.SimpleQuote(0.001)),
    )
    sim_b = replace(market, discount_curves={
        **market.discount_curves, shared_ref: sim_b_curve,
    })
    sim_b_paths = generate_ore_exposure_paths(sim_source, sim_b, path_count=64).scenarios
    sim_a_again = generate_ore_exposure_paths(sim_source, market, path_count=64).scenarios
    assert sim_b.calibration_discount_curves[shared_ref] is market.calibration_discount_curves[shared_ref]
    assert sim_a.curve_fingerprints != sim_b_paths.curve_fingerprints
    assert not np.array_equal(sim_a.numeraires["JPY"], sim_b_paths.numeraires["JPY"])
    assert not np.array_equal(sim_a.fx_spots["JPYEUR"], sim_b_paths.fx_spots["JPYEUR"])
    for field in ("rate_states", "fx_spots", "numeraires"):
        for key in getattr(sim_a, field):
            np.testing.assert_array_equal(getattr(sim_a, field)[key],
                                          getattr(sim_a_again, field)[key])

    # A pricing selector change is part of the resolved request/source receipt,
    # even when the scenario market roles and numerical path inputs are held fixed.
    pricing_entry = fixture / "Exposure/Input/ore_measure_lgm_fixed.xml"
    pricing_tree = ET.parse(pricing_entry)
    pricing_tree.find("./Markets/Parameter[@name='pricing']").text = "xois_eur"
    pricing_tree.write(pricing_entry, encoding="utf-8", xml_declaration=True)
    pricing_source = load_ore_exposure_model(pricing_entry)
    assert pricing_source.market_roles["pricing"].selected_configuration == "xois_eur"
    pricing_paths = generate_ore_exposure_paths(pricing_source, market, path_count=64)
    assert dict(pricing_paths.market_role_configurations)["pricing"] == "xois_eur"
    assert pricing_paths.source_sha256 != cal_a_generated.source_sha256


def test_extra_active_factor_family_is_reported_and_rejected(tmp_path):
    fixture = tmp_path / "ore"
    shutil.copytree(_ROOT / "tests/fixtures/ore_exposure_model", fixture)
    simulation = fixture / "Exposure/Input/simulation_lgm_fixed.xml"
    raw = simulation.read_text(encoding="utf-8")
    raw = raw.replace(
        "</Currencies>",
        "</Currencies>\n    <Equities><Equity>SP5</Equity></Equities>",
        1,
    )
    assert "<Equities><Equity>SP5</Equity></Equities>" in raw
    simulation.write_text(raw, encoding="utf-8")

    with pytest.raises(UnsupportedInputError, match="EQ:SP5"):
        load_ore_exposure_model(fixture / "Exposure/Input/ore_measure_lgm_fixed.xml")


def test_active_lgm_calibration_does_not_reuse_fixed_initial_values(tmp_path):
    fixture = tmp_path / "ore"
    shutil.copytree(_ROOT / "tests/fixtures/ore_exposure_model", fixture)
    simulation = fixture / "Exposure/Input/simulation_lgm_fixed.xml"
    tree = ET.parse(simulation)
    node = tree.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']/Volatility/Calibrate")
    assert node is not None
    node.text = "Y"
    tree.write(simulation, encoding="utf-8", xml_declaration=True)

    with pytest.raises(UnsupportedInputError, match="active LGM calibration"):
        load_ore_exposure_model(fixture / "Exposure/Input/ore_measure_lgm_fixed.xml")


def test_missing_selected_curve_or_role_fails_before_sobol_generation():
    source = load_ore_exposure_model(_SOURCE)
    market, _ = _market(source)
    missing = dict(market.discount_curves)
    missing.pop(dict(source.model_discount_references)["EUR"])
    broken = OreExposureScenarioMarket(
        market.asof, missing, market.forward_curves, market.fx_spots,
        market.role_configurations, market.object_provenance, market.source_sha256,
    )
    with pytest.raises(UnsupportedInputError, match="missing selected discount curve"):
        generate_ore_exposure_paths(source, broken, path_count=4)


def test_market_configuration_must_match_original_ore_role():
    source = load_ore_exposure_model(_SOURCE)
    market, _ = _market(source)
    roles = dict(market.role_configurations)
    roles["simulation"] = "default"
    wrong = OreExposureScenarioMarket(
        market.asof, market.discount_curves, market.forward_curves,
        market.fx_spots, roles, market.object_provenance, market.source_sha256,
    )
    with pytest.raises(UnsupportedInputError, match="simulation role differs"):
        generate_ore_exposure_paths(source, wrong, path_count=4)


def test_source_forward_slabs_retain_global_fingerprint_and_exact_bits():
    from ingot.adapters.scenario_inputs.ore_exposure_paths import iter_ore_exposure_path_slabs
    from ingot.adapters.scenario_inputs.ore_exposure_generated_paths import OreExposurePopulation
    source = load_ore_exposure_model(_SOURCE)
    process = replace(source.model.process, samples=7)
    source = replace(source, model=replace(source.model, process=process,
                     cross_asset=replace(source.model.cross_asset, process=process)),
                     stream=replace(source.stream, path_ids=tuple(range(7))))
    market, curves = _market(source)
    full = generate_ore_exposure_paths(source, market)
    for currency, reference in source.model_discount_references:
        model = LGM1F(dict(source.rate_params)[currency])
        states = full.scenarios.rate_states[currency]
        expected = np.vstack([model.numeraire(t, row, curves[reference])
                              for t, row in zip(source.grid.model_times, states)])
        expected /= expected[0].copy()
        assert expected.tobytes() == full.scenarios.numeraires[currency].tobytes()
    population = None
    start = 0
    for child in iter_ore_exposure_path_slabs(source, market, path_batch_size=3):
        paths = child.scenarios
        if population is None:
            population = OreExposurePopulation.from_first_slab(child, 7)
            assert population.identity == full.scenarios.identity
        stop = population.require_slab(child, start)
        for field in ("rate_states", "fx_spots", "numeraires"):
            for key, values in getattr(paths, field).items():
                assert values.tobytes() == getattr(full.scenarios, field)[key][:, start:stop].tobytes()
        assert paths.model_spec_fingerprint == full.scenarios.model_spec_fingerprint
        start = stop
    assert start == 7


def test_grid_curve_lookup_preserves_first_tolerant_match_and_rejects_off_grid():
    source = load_ore_exposure_model(_SOURCE)
    market, curves = _market(source)
    reference = source.model_discount_references[0][1]
    times = (0., 3e-13, 6e-13, 1.)
    grid = replace(source.grid, calendar_dates=source.grid.calendar_dates[:4], model_times=times)
    source = replace(source, grid=grid, stream=replace(source.stream, model_times=times))
    view = _GridCurveView(reference, curves[reference], source, market.object_provenance[reference])
    # The old ordered scan selected the earliest match, even before an exact hit.
    assert view._index(times[2]) == 0
    assert view._index(1e-12) == 0
    assert view._index(1.2e-12) == 1
    assert view._index(1. - 5e-13) == view._index(1. + 5e-13) == 3
    for time in (-2e-12, .5, 1. + 2e-12, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="configured ORE event dates"):
            view.discount(time)
