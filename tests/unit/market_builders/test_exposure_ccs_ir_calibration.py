"""Source-selected CCS IR calibration inputs and the generic LGM fitter boundary."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_ROOT

from dataclasses import replace
from datetime import timedelta
from math import sqrt
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree as ET

import QuantLib as ql
import numpy as np
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs,
    fit_exposure_ccs_ir_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    _resolve_exposure_ccs_model_market, generate_exposure_ccs_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_ccs_lgm_checkpoint import (
    build_original_exposure_ccs_lgm_marks_checkpoint,
)
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _source_fixings
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import (
    build_lgm_ccs_path_bindings, resolve_ore_fx_fixing_conventions,
)
from ingot.adapters.product_inputs.ore_ccs import _index, compile_exposure_ccs
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.conventions.indices import make_index
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.exposure_ccs_xva_source import source_netting_contract
from ingot.adapters.scenario_inputs.ore_exposure_paths import generate_ore_exposure_paths
from ingot.adapters.scenario_inputs.ore_exposure_paths import _GridCurveView
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping
from ingot.calibration.lgm.swaption import bachelier_price
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks


INPUT = NATIVE_ROOT / 'Examples/Exposure/Input'
ORE = INPUT / "ore_ccs.xml"
SHARED = INPUT.parent.parent / "Input"


@pytest.fixture(scope="module")
def ccs_ir_inputs():
    if not ORE.is_file():
        pytest.skip("pinned original CCS raw market source unavailable")
    assembly = assemble_exposure_market(ORE)
    role = resolve_market_roles(ET.fromstring(ORE.read_bytes()),
                                assembly.source_files["marketConfigFile"])["lgmcalibration"]
    market = assembly.ccs_calibration_market
    bound = build_exposure_ccs_ir_calibration_inputs(
        market=market, role=role, source_files=assembly.source_files,
    )
    return assembly, role, market, bound


def test_original_ccs_ir_baskets_bind_all_55_targets_and_selected_curve_roles(ccs_ir_inputs):
    assembly, _role, market, bound = ccs_ir_inputs
    assert bound.target_count == 55
    assert set(bound.baskets) == {"IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY"}
    assert all(len(basket.instruments) == 11 for basket in bound.baskets.values())
    assert {basket.float_spread_mapping for basket in bound.baskets.values()} == {"proRata"}
    assert all(basket.source_sha256 == tuple(sorted(market.source_sha256.items()))
               for basket in bound.baskets.values())

    eur = bound.baskets["IR:EUR"]
    assert eur.discount_curve_reference == "Yield/EUR/EUR1D"
    assert set(eur.projection_curve_references) == {
        "Yield/EUR/EUR3M", "Yield/EUR/EUR6M",
    }
    assert len({item.projection_curve_digest for item in eur.instruments}) == 2

    usd = bound.baskets["IR:USD"]
    assert set(usd.projection_curve_references) == {"Yield/USD/USD3M"}
    assert all("selected lognormal surface=" in item.quote.provenance
               for item in usd.instruments)
    for item, source_vol in zip(
        usd.instruments, market.target_surface_volatilities["IR:USD"], strict=True,
    ):
        black_price = item.annuity * ql.blackFormula(
            ql.Option.Call, item.forward, item.quote.strike,
            source_vol * sqrt(item.quote_expiry_time), 1.0, 0.0,
        )
        assert item.target_price == pytest.approx(black_price, abs=2e-12)

    # ORE resolves the configured JPY volatility object to the CHF surface and
    # uses the swap-index bases attached to that selected source object.
    jpy = bound.baskets["IR:JPY"]
    assert jpy.request.surface.object_reference == "SwaptionVolatility/CHF/CHF_SW_N"
    assert jpy.discount_curve_reference == "Yield/CHF/CHF1D"
    assert {item.convention.profile.currency for item in jpy.instruments} == {"CHF"}


def test_original_normal_surface_targets_remain_bachelier_prices(ccs_ir_inputs):
    _assembly, _role, market, bound = ccs_ir_inputs
    eur = bound.baskets["IR:EUR"]
    source_values = market.target_surface_volatilities["IR:EUR"]
    assert all("selected normal surface=" in item.quote.provenance
               for item in eur.instruments)
    for item, source_vol in zip(eur.instruments, source_values, strict=True):
        assert item.target_price == pytest.approx(
            bachelier_price(item.forward, item.quote.strike, source_vol,
                            item.quote_expiry_time, item.annuity, True),
            abs=2e-12,
        )


def test_original_usd_source_basket_reprices_independent_ql_helpers(ccs_ir_inputs):
    assembly, _role, market, bound = ccs_ir_inputs
    basket = bound.baskets["IR:USD"]
    discount = ql.YieldTermStructureHandle(
        market.curve_objects[basket.discount_curve_reference])
    # Native SwaptionHelper uses IborCouponPricer's at-par period, not
    # standalone index.valueDate() on the USD Libor joint calendar.
    with source_curve_ql_state(assembly.asof, at_par_coupons=True):
        for instrument, projection_ref, vol in zip(
            basket.instruments, basket.projection_curve_references,
            market.target_surface_volatilities[basket.request.factor], strict=True,
        ):
            convention = instrument.convention
            index = make_index(
                convention.profile.floating_index_name,
                forwarding_curve=market.curve_objects[projection_ref])
            helper = ql.SwaptionHelper(
                ql.Date.from_date(instrument.quote.expiry),
                ql.Date.from_date(instrument.quote.swap_end),
                ql.QuoteHandle(ql.SimpleQuote(vol)), index,
                ql.Period(convention.fixed_frequency),
                ql.Thirty360(ql.Thirty360.USA),
                index.dayCounter(), discount,
                ql.BlackCalibrationHelper.PriceError, ql.nullDouble(), 1.0,
                ql.ShiftedLognormal,
            )
            assert instrument.forward == pytest.approx(helper.swaptionStrike(), abs=2e-13)
            assert instrument.target_price == pytest.approx(helper.marketValue(), abs=2e-12)


def test_ccs_ir_fit_fails_closed_for_unimplemented_source_spread_mapping(ccs_ir_inputs):
    _assembly, _role, _market, bound = ccs_ir_inputs
    basket = bound.baskets["IR:EUR"]
    unsupported = replace(basket, float_spread_mapping="nextCoupon")
    with pytest.raises(ExposureCcsMarketError, match="unsupported source FloatSpreadMapping"):
        fit_exposure_ccs_ir_basket(unsupported)


def test_original_ccs_ir_and_fx_baskets_fit_all_source_targets(ccs_ir_inputs):
    """Fit the full source basket with source-selected curves and correlations."""
    assembly, _role, market, ir_inputs = ccs_ir_inputs
    ir_results = {
        factor: fit_exposure_ccs_ir_basket(basket)
        for factor, basket in ir_inputs.baskets.items()
    }
    assert set(ir_results) == {"IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY"}
    assert all(result.success for result in ir_results.values())
    assert all(result.model_day_counter == ir_inputs.baskets[factor].spec.model_day_counter
               for factor, result in ir_results.items())
    assert max(max(map(abs, result.price_residuals))
               for result in ir_results.values()) < 2e-13
    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=market, source_files=assembly.source_files,
        ir_inputs=ir_inputs, ir_results=ir_results,
    )
    assert set(fx_inputs.baskets) == {
        request.factor for request in market.requests.requests
        if request.family == "FX"
    }
    assert len(fx_inputs.baskets) == 4
    assert all(len(basket.inputs.targets) == len(
        next(request for request in market.requests.requests
             if request.factor == factor).targets) == 6
               for factor, basket in fx_inputs.baskets.items())
    asof_ql = ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year)
    for factor, basket in fx_inputs.baskets.items():
        request = next(request for request in market.requests.requests
                       if request.factor == factor)
        assert tuple(
            ql.Date(target.expiry.day, target.expiry.month, target.expiry.year)
            for target in basket.inputs.targets
        ) == tuple(asof_ql + ql.Period(target.expiry.source)
                   for target in request.targets)

    # The raw ORE model supplies sigma starting values but no maximum. This is
    # an explicit numerical root-bracket choice, not a fitted market parameter.
    fitted_fx = {
        factor: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
        for factor, basket in fx_inputs.baskets.items()
    }
    for factor, result in fitted_fx.items():
        basket = fx_inputs.baskets[factor]
        assert len(result.expiry_times) == len(result.sigma_values) == 6
        assert result.model_day_counter == basket.inputs.model_day_counter
        assert result.model_day_counter == basket.domestic_curve.day_counter
        assert result.model_day_counter == basket.domestic_params.model_day_counter
        assert max(map(abs, result.price_residuals)) < 1e-12
        assert max(map(abs, result.discount_errors)) < 1e-12
        assert max(map(abs, result.forward_errors)) < 1e-12
        assert result.source_hashes == tuple(sorted(market.source_sha256.items()))
        assert all(":ATMF" in target.quote_id
                   for target in fx_inputs.baskets[factor].inputs.targets)
        assert result.curve_digests == tuple(sorted(
            fx_inputs.baskets[factor].inputs.curve_digests))

    run = generate_exposure_ccs_calibrated_run(
        assembly, ir_inputs, ir_results, fitted_fx, path_count=8,
    )
    paths = run.generated_paths
    scenarios = paths.scenarios
    assert paths.factor_order == market.requests.factor_order
    assert len(paths.factor_order) == 9
    source_model = parse_ore_simulation_model(
        assembly.source_files["simulationFile"].read_bytes())
    assert scenarios.grid.model_clock == source_model.process.day_counter
    assert scenarios.path_ids == tuple(range(8))
    for currency, states in scenarios.rate_states.items():
        assert all(abs(value) <= 1e-15 for value in states[0])
        assert all(abs(value - 1.0) <= 1e-12
                   for value in scenarios.numeraires[currency][0])
    for binding in paths.fx_spot_bindings:
        source_spot = assembly.available_fx_spots.get(binding.source_reference)
        if source_spot is None:
            source_spot = market.fx_spots[binding.source_reference].value
        expected_spot = 1. / source_spot if binding.invert_source_quote else source_spot
        assert scenarios.fx_spots[binding.model_pair][0] == pytest.approx(
            [expected_spot] * len(scenarios.path_ids), abs=1e-12)
    assert paths.model_discount_references == paths.scenario_discount_references
    assert dict(paths.model_discount_references)["USD"] == (
        assembly.roles["simulation"].selector.objects[
            "DiscountingCurves"].values["USD"])

    # ORE calibrates IR parameters on lgmcalibration curves, but relinks the
    # final model to simulation curves. With identical fit parameters and
    # Sobol draws, IR states/covariance are unchanged; only FX carry changes,
    # by the dated simulation-vs-calibration discount ratio.
    source, selected_market = _resolve_exposure_ccs_model_market(
        assembly, ir_inputs, ir_results, fitted_fx,
    )
    assert selected_market.scenario_curve_grid is not None
    assert selected_market.scenario_curve_grid.tenors == (
        "3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y",
        "10Y", "12Y", "15Y", "20Y",
    )
    # Copied source/grid labels cannot make a changed sampled curve valid, and
    # every configured discount/projection role must have a sampled view.
    valid_market = run.pricing_market
    valid_usd = valid_market.conditional_discount_curves["USD"]
    raw_sampled = valid_usd.term_structure
    ql_asof_for_grid = raw_sampled.referenceDate()
    node_dates = [ql_asof_for_grid]
    node_dates.extend(ql_asof_for_grid + ql.Period(token)
                      for token in selected_market.scenario_curve_grid.tenors)
    node_discounts = [float(raw_sampled.discount(day)) for day in node_dates]
    node_discounts[3] *= 0.96
    changed_term = ql.DiscountCurve(node_dates, node_discounts,
                                    raw_sampled.dayCounter())
    if raw_sampled.allowsExtrapolation():
        changed_term.enableExtrapolation()
    usd_reference = dict(source.scenario_discount_references)["USD"]
    changed_usd = _GridCurveView(
        usd_reference, changed_term, source,
        selected_market.object_provenance[usd_reference],
        model_day_counter=dict(source.rate_params)["USD"].model_day_counter,
    )
    changed_usd.source_curve_fingerprint = valid_usd.source_curve_fingerprint
    changed_usd.scenario_curve_grid_sha256 = selected_market.scenario_curve_grid.digest
    changed_discount_views = dict(valid_market.conditional_discount_curves)
    changed_discount_views["USD"] = changed_usd
    with pytest.raises(ValueError, match="sampled values differ"):
        replace(valid_market, conditional_discount_curves=changed_discount_views)

    partial_discounts = dict(valid_market.conditional_discount_curves)
    partial_discounts.pop("USD")
    with pytest.raises(ValueError, match="complete configured role set"):
        replace(valid_market, conditional_discount_curves=partial_discounts)
    partial_projections = dict(valid_market.conditional_projection_curves)
    partial_projections.pop(next(iter(partial_projections)))
    with pytest.raises(ValueError, match="complete configured role set"):
        replace(valid_market, conditional_projection_curves=partial_projections)
    calibration_references = tuple(
        (currency, ir_inputs.baskets[f"IR:{currency}"].discount_curve_reference)
        for currency, _reference in source.model_discount_references
    )
    simulation_refs = dict(source.scenario_discount_references)
    calibration_refs = dict(calibration_references)
    shared_references = set(simulation_refs.values()) & set(calibration_refs.values())
    assert shared_references
    simulation_role = assembly.roles["simulation"]
    for currency, reference in simulation_refs.items():
        market_key = next(key for key, selected in simulation_role.selector.objects[
            "DiscountingCurves"].values.items() if selected == reference)
        selected_curve = simulation_role.discount_curves.get(market_key)
        if selected_curve is None:
            selected_curve = market.curve_for("DiscountingCurves", reference)
        assert selected_market.discount_curves[reference] is selected_curve
    for currency, reference in calibration_refs.items():
        basket = ir_inputs.baskets[f"IR:{currency}"]
        assert selected_market.calibration_discount_curves[reference] is market.curve_for(
            basket.discount_curve_role, reference)
        target = assembly.asof + timedelta(days=365)
        expected = basket.discount_curve.discount_date(target)
        assert selected_market.calibration_discount_curves[reference].discount(
            ql.Date(target.day, target.month, target.year)
        ) == pytest.approx(expected, abs=1e-12)
    # The same raw reference may bind different role curves. A simulation
    # discount bump must stay in the simulation namespace instead of being
    # overwritten by the calibration curve sharing that identifier.
    shared_reference = next(iter(shared_references))
    sim_curve = selected_market.discount_curves[shared_reference]
    cal_curve = selected_market.calibration_discount_curves[shared_reference]
    bumped_curve = ql.ZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(sim_curve),
        ql.QuoteHandle(ql.SimpleQuote(0.001)),
    )
    bumped_market = replace(
        selected_market,
        discount_curves={**selected_market.discount_curves, shared_reference: bumped_curve},
    )
    bumped_simulation_paths = generate_ore_exposure_paths(
        source, bumped_market, path_count=8, run_id="same-reference-simulation-shock",
    ).scenarios
    assert selected_market.calibration_discount_curves[shared_reference] is cal_curve
    assert any(not np.array_equal(bumped_simulation_paths.fx_spots[pair], scenarios.fx_spots[pair])
               for pair in scenarios.fx_spots)
    calibration_source = replace(
        source, model_discount_references=calibration_references,
        model_discount_role="lgmcalibration",
    )
    calibration_paths = generate_ore_exposure_paths(
        calibration_source, selected_market, path_count=8,
        run_id="same-fits-calibration-curve-diagnostic",
    ).scenarios
    simulation_paths = generate_ore_exposure_paths(
        source, selected_market, path_count=8,
        run_id="same-fits-simulation-curve-diagnostic",
    ).scenarios
    for currency in source.model.cross_asset.currencies:
        assert np.array_equal(
            calibration_paths.rate_states[currency], simulation_paths.rate_states[currency])
    calibration_refs = dict(calibration_source.model_discount_references)
    ql_asof = ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year)
    for factor in source.fx_factors:
        base, quote = factor.base_currency, factor.quote_currency
        sim_base = selected_market.discount_curves[simulation_refs[base]]
        sim_quote = selected_market.discount_curves[simulation_refs[quote]]
        cal_base = selected_market.calibration_discount_curves[calibration_refs[base]]
        cal_quote = selected_market.calibration_discount_curves[calibration_refs[quote]]
        initial = np.log(simulation_paths.fx_spots[factor.pair][0, 0]
                         / calibration_paths.fx_spots[factor.pair][0, 0])
        for index, process_time in enumerate(scenarios.grid.model_times):
            simulation_carry = np.log(
                sim_base.discount(process_time) / sim_base.discount(0.0)
                * sim_quote.discount(0.0) / sim_quote.discount(process_time))
            calibration_carry = np.log(
                cal_base.discount(process_time) / cal_base.discount(0.0)
                * cal_quote.discount(0.0) / cal_quote.discount(process_time))
            observed = np.log(
                simulation_paths.fx_spots[factor.pair][index]
                / calibration_paths.fx_spots[factor.pair][index])
            assert np.allclose(
                observed, initial + simulation_carry - calibration_carry,
                atol=1e-12, rtol=1e-12,
            )
    checkpoint = build_original_exposure_ccs_lgm_marks_checkpoint(assembly, paths)
    assert checkpoint.identity == scenarios.identity
    assert checkpoint.factor_order == market.requests.factor_order
    assert set(checkpoint.asof_npv_base) == {
        "CCSwap", "XCCY_Swap_EUR_USD", "XCCY_Swap_EUR_USD_RESET",
    }
    assert checkpoint.cashflow_ledger
    assert any(row.source_fx_quote is not None
               for row in checkpoint.cashflow_ledger)
    assert checkpoint.scope == "original_exposure_ccs_lgm_asof_marks_checkpoint_only"
    assert any("no pathwise CCS marks" in item for item in checkpoint.limitations)

    book = compile_exposure_ccs(
        assembly.source_files["portfolioFile"].read_bytes(),
        assembly.source_files["conventionsFile"].read_bytes(),
    )
    raw_fixings, fixing_digest, _fixing_path = _source_fixings(assembly, book)
    observed_indices = {key: value for key, value in raw_fixings.items()
                        if key[0] != "FX-ECB-EUR-USD"}
    observed_fx = {key: value for key, value in raw_fixings.items()
                   if key[0] == "FX-ECB-EUR-USD"}
    active_indices = {
        coupon.index for contract in book.contracts for coupon in contract.coupons
        if coupon.index is not None and coupon.fixing_date is not None
        and coupon.fixing_date > assembly.asof and coupon.payment_date > assembly.asof
    }
    bindings = build_lgm_ccs_path_bindings(
        book, run.pricing_market,
        ibor_indices={name: _index(name) for name in active_indices},
        fx_conventions=resolve_ore_fx_fixing_conventions(
            assembly.source_files["conventionsFile"].read_bytes(),
            {"FX-ECB-EUR-USD"},
        ),
        observed_fixings=observed_indices,
        observed_fx_fixings=observed_fx,
        source_sha256=tuple(sorted(assembly.source_sha256.items())),
    )
    marks = price_ccs_lgm_marks(bindings)
    assert marks.dates == scenarios.grid.calendar_dates
    assert marks.identity == scenarios.identity
    assert set(marks.marks) == set(checkpoint.asof_npv_base)
    assert all(values.shape == (len(scenarios.grid.calendar_dates), 8)
               and np.isfinite(values).all() for values in marks.marks.values())
    assert len(bindings.index_backfills) > 0
    assert len(bindings.fx_reset_backfills) > 0
    assert dict(marks.source_sha256)["source:fixingDataFile"] == fixing_digest
    t0_differences = {
        trade: float(marks.marks[trade][0, 0] - expected)
        for trade, expected in checkpoint.asof_npv_base.items()
    }
    assert min(map(abs, t0_differences.values())) > 100.0, t0_differences
    assert run.pricing_market.conditional_curve_grid == selected_market.scenario_curve_grid
    for trade in checkpoint.asof_npv_base:
        np.testing.assert_allclose(
            marks.marks[trade][0], marks.marks[trade][0, 0], rtol=0, atol=0.0)
    assert paths.factor_order == market.requests.factor_order
    assert scenarios.path_ids == tuple(range(8))
    bad_identity = replace(scenarios.identity, measure="DOMESTIC_BANK_ACCOUNT")
    bad_scenarios = replace(
        scenarios, measure="DOMESTIC_BANK_ACCOUNT", identity=bad_identity)
    bad_paths = replace(paths, scenarios=bad_scenarios)
    with pytest.raises(UnsupportedInputError, match="source-selected LGM"):
        build_original_exposure_ccs_lgm_marks_checkpoint(assembly, bad_paths)


def test_ccs_fx_fit_rejects_changed_selected_model_source(ccs_ir_inputs, tmp_path):
    assembly, _role, market, ir_inputs = ccs_ir_inputs
    sources = dict(assembly.source_files)
    changed_model = tmp_path / "simulation_ccs.xml"
    copyfile(sources["simulationFile"], changed_model)
    changed_model.write_bytes(changed_model.read_bytes() + b"\n")
    sources["simulationFile"] = changed_model
    with pytest.raises(ExposureCcsMarketError, match="source changed: simulationFile"):
        build_exposure_ccs_fx_calibration_inputs(
            market=market, source_files=sources, ir_inputs=ir_inputs,
            ir_results={},
        )


def test_ccs_ir_requires_the_selected_projection_role_and_unchanged_sources(
    ccs_ir_inputs, tmp_path,
):
    _assembly, role, market, _bound = ccs_ir_inputs
    index_mapping = role.objects["IndexForwardingCurves"]
    values = dict(index_mapping.values)
    source_ids = dict(index_mapping.source_ids)
    values.pop("EUR-EURIBOR-6M")
    source_ids.pop("EUR-EURIBOR-6M")
    changed_mapping = ResolvedObjectMapping(
        index_mapping.object_type, index_mapping.selected_id, values, source_ids,
    )
    objects = dict(role.objects)
    objects["IndexForwardingCurves"] = changed_mapping
    incomplete_role = ResolvedMarketRole(
        role.role, role.requested_configuration, role.selected_configuration, objects,
    )
    with pytest.raises(ExposureCcsMarketError, match="has no role curve"):
        build_exposure_ccs_ir_calibration_inputs(
            market=market, role=incomplete_role,
            source_files=_assembly_source_files(ccs_ir_inputs),
        )

    sources = _assembly_source_files(ccs_ir_inputs)
    market_config_copy = tmp_path / "todaysmarket.xml"
    copyfile(sources["marketConfigFile"], market_config_copy)
    market_config_copy.write_bytes(market_config_copy.read_bytes() + b"\n")
    sources["marketConfigFile"] = market_config_copy
    with pytest.raises(ExposureCcsMarketError, match="source changed: marketConfigFile"):
        build_exposure_ccs_ir_calibration_inputs(
            market=market, role=role, source_files=sources,
        )


def _assembly_source_files(ccs_ir_inputs):
    assembly, _role, market, _bound = ccs_ir_inputs
    assert set(market.source_sha256) <= set(assembly.source_files)
    return dict(assembly.source_files)


def test_original_ccs_netting_contract_rejects_duplicate_policy_fields(
    ccs_ir_inputs, tmp_path,
):
    assembly, _role, _market, _bound = ccs_ir_inputs
    ore_bytes = assembly.entrypoint.read_bytes()
    ore_root = ET.fromstring(ore_bytes)
    xva = ore_root.find("./Analytics/Analytic[@type='xva']")
    assert xva is not None
    params = {node.attrib.get("name"): (node.text or "").strip()
              for node in xva.findall("./Parameter")}
    csa_filename = params["csaFile"]
    original_csa = (assembly.entrypoint.parent / csa_filename).read_bytes()
    local_input = tmp_path / "Input"
    local_input.mkdir()
    local_entrypoint = local_input / "ore_ccs.xml"
    local_csa = local_input / csa_filename
    local_entrypoint.write_bytes(ore_bytes)
    with pytest.raises(ValueError, match="run paths belong to a different entrypoint"):
        replace(assembly, entrypoint=local_entrypoint)
    with pytest.raises(ValueError, match="run paths belong to a different entrypoint"):
        assemble_exposure_market(local_entrypoint, paths=assembly.run_paths)
    local_assembly = replace(assembly, entrypoint=local_entrypoint,
                             run_paths=OreRunPaths.bind(local_entrypoint, ore_root))

    local_csa.write_bytes(original_csa)
    selected_netting = source_netting_contract(local_assembly)
    netting_id = next(iter(selected_netting.counterparty_by_netting_set))

    cases = (
        (None, "./ActiveCSAFlag", "ActiveCSAFlag", "true"),
        ("./CSADetails", "./CSACurrency", "CSACurrency", "USD"),
        ("./CSADetails", "./MarginPeriodOfRisk", "MarginPeriodOfRisk", "1D"),
    )
    for parent_path, selector, tag, conflicting_value in cases:
        csa_root = ET.fromstring(original_csa)
        definition = next(
            node for node in csa_root.findall("./NettingSet")
            if (node.findtext("./NettingSetId") or "").strip() == netting_id)
        parent = definition if parent_path is None else definition.find(parent_path)
        assert parent is not None and parent.find(selector) is not None
        duplicate = ET.Element(tag)
        duplicate.text = conflicting_value
        parent.append(duplicate)
        local_csa.write_bytes(ET.tostring(csa_root, encoding="utf-8"))
        if parent_path is None:
            with pytest.raises(UnsupportedInputError, match="exactly one"):
                source_netting_contract(local_assembly)
        elif definition.findtext("ActiveCSAFlag").lower() == "false":
            assert not source_netting_contract(local_assembly).active_terms
        else:
            with pytest.raises(UnsupportedInputError, match="exactly one"):
                source_netting_contract(local_assembly)
