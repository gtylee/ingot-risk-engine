"""Select and publish one native-style rates/FX ORE stress run."""
from __future__ import annotations

from math import isfinite
from pathlib import Path

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_selected_rates_fx_market
from ingot.adapters.risk_inputs.ore_market_risk_rates import _scenario_evaluation_date
from ingot.adapters.risk_inputs.ore_node_stress import apply_node_stress, bind_stress_grid, stress_market_coordinates
from ingot.adapters.risk_inputs.ore_sensitivity_market import build_ore_sensitivity_market
from ingot.adapters.risk_inputs.rates_fx_trade_valuation import prepare_risk_trade, value_prepared_risk_trade
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.ore_definitions.stress import parse_stress_xml
from ingot.pricing import price
from ingot.reports.ore_csv import render_pricing_result_npv_csv
from ingot.reports.ore_request import parse_ore_boolean
from ingot.reports.ore_stress import render_stress_market, render_stress_valuations
from ingot.reports.publication import report_filename
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.types import UnsupportedSensitivityError

CAPABILITY = "market_risk_stress"
_STRESS_PARAMETERS = frozenset({
    "active", "precision", "marketConfigFile", "stressConfigFile", "pricingEnginesFile",
    "scenarioOutputFile", "outputThreshold", "generateCashflows", "scenarioCashflowOutputFile",
})


def _stress_file(input_dir, filename, label):
    if not filename or Path(filename).name != filename or filename in {".", ".."} or "\\" in filename:
        raise UnsupportedSensitivityError(f"stress {label} requires a local Input file")
    return input_dir / filename


def build_market_risk_stress_bundle(source: Path, bundle_factory, *, paths=None):
    sources = InventorySources()
    root = sources.xml(source, "ORE entrypoint")
    if len(root.findall("Analytics")) != 1:
        raise UnsupportedSensitivityError("stress requires one Analytics block")
    report = read_ore_report_request(root)
    active = report.active_by_name
    if set(active) != {"npv", "stress"}:
        raise UnsupportedSensitivityError("node stress requires active NPV and stress only")
    setup = report.setup_parameters
    unrepresented_setup = {name for name in (
        "marketDataLoaderInput", "marketDataLoaderOutput", "referenceDataFile",
    ) if setup.get(name)}
    if setup.get("dryRun") and parse_ore_boolean(setup["dryRun"], "Setup/dryRun"):
        unrepresented_setup.add("dryRun")
    if unrepresented_setup:
        raise UnsupportedSensitivityError(f"unsupported stress Setup controls {sorted(unrepresented_setup)}")
    params = active["stress"].parameters
    unknown = params.keys() - _STRESS_PARAMETERS
    if unknown:
        raise UnsupportedSensitivityError(f"unsupported stress parameters {sorted(unknown)}")
    if parse_ore_boolean(params.get("generateCashflows", "N"), "stress/generateCashflows"):
        raise UnsupportedSensitivityError("stressed cashflow reports are outside this node stress route")
    curves = report.by_name.get("curves")
    if curves is None or parse_ore_boolean(
            curves.parameter("outputTodaysMarketCalibration", "Y"), "curves/outputTodaysMarketCalibration"):
        raise UnsupportedSensitivityError("node stress requires calibration reports to be disabled explicitly")
    npv_name = active["npv"].output_file("npv.csv")
    value_name = params.get("scenarioOutputFile")
    market_name = "stress_scenarios.csv"
    names = (npv_name, value_name, market_name)
    if (any(not name or not report_filename(name) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise UnsupportedSensitivityError("stress output filenames are missing, unsafe or collide")
    precision = int(params.get("precision", "2"))
    threshold = float(params.get("outputThreshold", "0"))
    if not 0 <= precision <= 15 or not isfinite(threshold) or threshold < 0:
        raise UnsupportedSensitivityError("invalid stress report precision or threshold")

    # Treat the ordinary request and the stress scenario market as distinct
    # valuations on the same source-selected pricing role.
    request, roles = resolve_pricing_request(
        source, analytic_scope=frozenset({"npv"}), allow_mixed_fx_cashflows=True, root=root, paths=paths)
    if (request.context.include_asof_swap_payments
            or any((request.portfolio_sources, request.market_data_sources, request.fixing_data_sources))):
        raise UnsupportedSensitivityError("stress requires standard date-event settings and single input files")
    source_files = dict(request.source_files)
    input_hashes = {label: sources.bind(path, label).sha256 for label, path in source_files.items()}
    engine = params.get("pricingEnginesFile")
    if engine:
        selected_engine = sources.bind(
            _stress_file(request.input_dir, engine, "pricingEnginesFile"), "stress pricing engines")
        if selected_engine.path != source_files.get("pricingEnginesFile"):
            raise UnsupportedSensitivityError("separate stress pricing engines are unsupported")
    sim_path = _stress_file(request.input_dir, params.get("marketConfigFile"), "marketConfigFile")
    stress_path = _stress_file(request.input_dir, params.get("stressConfigFile"), "stressConfigFile")
    sim_source = sources.bind(sim_path, "stress simulation market")
    stress_source = sources.bind(stress_path, "stress case definitions")
    definitions = parse_stress_xml(stress_source.contents.decode("utf-8"))
    if definitions.use_spreaded_term_structures:
        raise UnsupportedSensitivityError("spreaded stress curves are outside this node stress route")
    currencies, indices, bindings = bind_stress_grid(sim_path, request, roles["pricing"])
    keys = (*(RiskFactorKey("DISCOUNT_CURVE", c) for c in currencies),
            *(RiskFactorKey("INDEX_CURVE", name) for name in indices), *bindings)

    with _scenario_evaluation_date(request.context.asof):
        with coupon_mode(request.use_at_par_coupons_curves):
            initial = build_selected_rates_fx_market(request, keys, bindings, sources=sources).market
        simulation = build_ore_sensitivity_market(
            sim_path, initial, curve_coupon_mode=request.use_at_par_coupons_curves,
            required_index_names=indices)
        with coupon_mode(request.use_at_par_coupons_trades):
            trades = tuple(prepare_risk_trade(
                trade, overrides=initial.index_overrides, at_par=request.use_at_par_coupons_trades,
                fx_settlements=request.fx_settlement_dates) for trade in request.portfolio)
            valuations = []
            coordinates = []

            def capture(label, state):
                coordinates.append((label, stress_market_coordinates(state, bindings)))
                values = {trade.trade_id: value_prepared_risk_trade(trade, state.market) for trade in trades}
                if not all(isfinite(value) for value in values.values()):
                    raise UnsupportedSensitivityError("nonfinite stress trade valuation")
                valuations.append((label, values))

            capture("BASE", simulation)
            for case in definitions.cases:
                capture(case.name, apply_node_stress(simulation, case, bindings))
            ordinary_specs = compile_cashflow_specs(request, index_overrides=initial.index_overrides)
            flows = evaluate_cashflows(request, ordinary_specs, initial)
            ordinary = price(request.context, request.portfolio, flows, initial)

    reports = {npv_name: render_pricing_result_npv_csv(ordinary, native_format=True),
               value_name: render_stress_valuations(valuations, precision=precision, threshold=threshold),
               market_name: render_stress_market(request.context.asof, coordinates)}
    request.validate_sources_current()
    sources.require_current()
    return bundle_factory(CAPABILITY, source, tuple(active), reports, True,
                          "source-selected term swaps and reporting-currency FX forwards on the ORE stress grid",
                          ({"name": "stress", "analytic": "stress", "requested": True, "status": "COMPLETE",
                            "output_files": (value_name, market_name),
                            "input_sha256": {**input_hashes, "stressMarketConfigFile": sim_source.sha256,
                                             "stressConfigFile": stress_source.sha256}},
                           {"name": "npv", "analytic": "npv", "requested": True, "status": "COMPLETE",
                            "output_files": (npv_name,)}))
