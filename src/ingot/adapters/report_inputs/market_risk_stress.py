"""Select and publish one native-style rates/FX ORE stress run."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite
from pathlib import Path

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.report_inputs.ordinary_past_cashflows import build_paid_swap_cashflow_report_rows
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_selected_rates_fx_market
from ingot.adapters.risk_inputs.ore_market_risk_rates import _scenario_evaluation_date
from ingot.adapters.risk_inputs.ore_node_stress import (
    apply_node_stress, bind_stress_grid, bind_swap_discount_overrides, market_for_trade, stress_market_coordinates,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import build_ore_sensitivity_market
from ingot.adapters.risk_inputs.rates_fx_trade_valuation import prepare_risk_trade, value_prepared_risk_trade
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market import compile_cashflow_specs
from ingot.market.evaluation import prepare_cashflow_evaluator
from ingot.ore_definitions.stress import parse_stress_xml
from ingot.pricing import price
from ingot.reports.ore_cashflow import fx_forward_cashflow_rows, swap_cashflow_row
from ingot.reports.ore_csv import render_pricing_result_npv_csv
from ingot.reports.ore_request import parse_ore_boolean
from ingot.reports.ore_stress import render_stress_market, render_stress_par_rates, render_stress_valuations
from ingot.reports.ore_stress_cashflows import render_stress_cashflows
from ingot.reports.publication import report_filename
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.types import UnsupportedSensitivityError

CAPABILITY = "market_risk_stress"
_STRESS_PARAMETERS = frozenset({
    "active", "precision", "marketConfigFile", "stressConfigFile", "pricingEnginesFile",
    "scenarioOutputFile", "outputThreshold", "generateCashflows", "scenarioCashflowOutputFile",
    "sensitivityConfigFile", "stressZeroScenarioDataFile",
})


def _stress_file(input_dir, filename, label):
    if not filename or Path(filename).name != filename or filename in {".", ".."} or "\\" in filename:
        raise UnsupportedSensitivityError(f"stress {label} requires a local Input file")
    return input_dir / filename


def _bind_cashflow_evaluation(request, initial, overrides):
    specs = compile_cashflow_specs(request, index_overrides=initial.index_overrides)
    priced_specs = tuple(spec for spec in specs if request.context.includes_swap_payment(spec.pay_date))
    standard = replace(request, portfolio=tuple(
        trade for trade in request.portfolio if trade.trade_id not in overrides))
    evaluators = [(None, prepare_cashflow_evaluator(
        standard, tuple(spec for spec in priced_specs if spec.trade_id not in overrides)))]
    for trade in request.portfolio:
        if trade.trade_id in overrides:
            individual = replace(request, portfolio=(trade,), fx_settlement_dates={}, fx_spot_conventions={})
            evaluate = prepare_cashflow_evaluator(
                individual, tuple(spec for spec in priced_specs if spec.trade_id == trade.trade_id))
            evaluators.append((trade.trade_id, evaluate))

    def evaluate_for_state(market, yields):
        flows = tuple(flow for trade_id, evaluate in evaluators
                      for flow in evaluate(market_for_trade(market, trade_id, overrides, yields)))
        result = price(request.context, request.portfolio, flows, market)
        return result, flows

    return evaluate_for_state, specs


def _cashflow_rows(request, result, flows):
    book = {trade.trade_id: trade for trade in request.portfolio}
    rows = [swap_cashflow_row(priced, book[priced.flow.trade_id], request.context)
            for priced in result.cashflows]
    for flow in flows:
        if isinstance(flow, EvaluatedFXForward):
            rows.extend(fx_forward_cashflow_rows(book[flow.trade_id], flow, request.context.base_currency))
    return rows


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
    generate_cashflows = parse_ore_boolean(params.get("generateCashflows", "N"), "stress/generateCashflows")
    cashflow_name = params.get("scenarioCashflowOutputFile") if generate_cashflows else None
    cashflow = report.by_name.get("cashflow")
    include_paid = generate_cashflows and cashflow is not None and parse_ore_boolean(
        cashflow.parameter("includePastCashflows", "N"), "cashflow/includePastCashflows")
    curves = report.by_name.get("curves")
    if curves is None or parse_ore_boolean(
            curves.parameter("outputTodaysMarketCalibration", "Y"), "curves/outputTodaysMarketCalibration"):
        raise UnsupportedSensitivityError("node stress requires calibration reports to be disabled explicitly")
    npv_name = active["npv"].output_file("npv.csv")
    value_name = params.get("scenarioOutputFile")
    market_name = "stress_scenarios.csv"
    stress_names = (value_name, market_name, cashflow_name) if generate_cashflows else (value_name, market_name)
    precision = int(params.get("precision", "2"))
    threshold = float(params.get("outputThreshold", "0"))
    if not 0 <= precision <= 15 or not isfinite(threshold) or threshold < 0:
        raise UnsupportedSensitivityError("invalid stress report precision or threshold")

    paths = paths or OreRunPaths.bind(source, root)
    sim_path = _stress_file(paths.input_dir, params.get("marketConfigFile"), "marketConfigFile")
    stress_path = _stress_file(paths.input_dir, params.get("stressConfigFile"), "stressConfigFile")
    sim_source = sources.bind(sim_path, "stress simulation market")
    stress_source = sources.bind(stress_path, "stress case definitions")
    definitions = parse_stress_xml(stress_source.contents.decode("utf-8"))
    spreaded = definitions.use_spreaded_term_structures
    par = any(case.par_ir_curves for case in definitions.cases)
    if include_paid and not par:
        raise UnsupportedSensitivityError("this stress cashflow reporting route does not support past cashflows")

    # Treat the ordinary request and the stress scenario market as distinct
    # valuations on the same source-selected pricing role.
    request, roles = resolve_pricing_request(
        source, analytic_scope=frozenset({"npv"}), allow_mixed_fx_cashflows=True, allow_single_fixed=par,
        root=root, paths=paths)
    if (request.context.include_asof_swap_payments
            or any((request.portfolio_sources, request.market_data_sources, request.fixing_data_sources))):
        raise UnsupportedSensitivityError("stress requires standard date-event settings and single input files")
    if generate_cashflows and any(isinstance(trade, FXForward) and trade.settlement != "Physical"
                                  for trade in request.portfolio):
        raise UnsupportedSensitivityError("stressed FX cashflows require physical settlement")
    source_files = dict(request.source_files)
    input_hashes = {label: sources.bind(path, label).sha256 for label, path in source_files.items()}
    engine = params.get("pricingEnginesFile")
    if engine:
        selected_engine = sources.bind(
            _stress_file(request.input_dir, engine, "pricingEnginesFile"), "stress pricing engines")
        if selected_engine.path != source_files.get("pricingEnginesFile"):
            raise UnsupportedSensitivityError("separate stress pricing engines are unsupported")
    if par:
        converted_name = params.get("stressZeroScenarioDataFile") or "stress_ZeroStressData.xml"
        par_rates_name = "stress_scenario_par_rates.csv"
        stress_names = (*stress_names, converted_name, par_rates_name)
        sensitivity_path = _stress_file(request.input_dir, params.get("sensitivityConfigFile"), "sensitivityConfigFile")
        sensitivity_source = sources.bind(sensitivity_path, "par sensitivity definitions")
        input_hashes["stressSensitivityConfigFile"] = sensitivity_source.sha256
    elif any(params.get(name) for name in ("sensitivityConfigFile", "stressZeroScenarioDataFile")):
        raise UnsupportedSensitivityError("par stress controls require an active IR par scenario")
    names = (npv_name, *stress_names)
    if (any(not name or not report_filename(name) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise UnsupportedSensitivityError("stress output filenames are missing, unsafe or collide")
    portfolio = sources.xml(source_files["portfolioFile"], "portfolio")
    cases, named_yields = definitions.cases, {}
    with _scenario_evaluation_date(request.context.asof):
        if par:
            from ingot.adapters.risk_inputs.ore_par_node_stress import prepare_par_node_stress

            overrides = bind_swap_discount_overrides(portfolio, request.portfolio, {})
            par_result = prepare_par_node_stress(
                request, roles["pricing"], roles["simulation"], definitions, sim_source,
                sensitivity_source, converted_name, sources, {**source_files, "stressCases": stress_path},
                cashflow_report=generate_cashflows)
            simulation = par_result.simulation
            initial = simulation.market
            cases, bindings = (par_result.case,), {}
        else:
            currencies, indices, bindings, named = bind_stress_grid(sim_path, request, roles["pricing"])
            overrides = bind_swap_discount_overrides(portfolio, request.portfolio, named)
            keys = (*(RiskFactorKey("DISCOUNT_CURVE", c) for c in currencies),
                    *(RiskFactorKey("INDEX_CURVE", name) for name in indices), *bindings)
            with coupon_mode(request.use_at_par_coupons_curves):
                selected = build_selected_rates_fx_market(
                    request, keys, bindings, sources=sources, named_yield_sources=named)
                initial, named_yields = selected.market, selected.named_yields
            simulation = build_ore_sensitivity_market(
                sim_path, initial, curve_coupon_mode=request.use_at_par_coupons_curves,
                required_index_names=indices, named_yields=named_yields)
            if spreaded:
                if (simulation.interpolation, simulation.extrapolation) != ("LogLinear", "FlatFwd"):
                    raise UnsupportedSensitivityError("spreaded stress requires LogLinear and FlatFwd")
                simulation = replace(simulation, market=initial, yield_curves=named_yields)
        coordinate_base = stress_market_coordinates(simulation, bindings) if spreaded else None
        with coupon_mode(request.use_at_par_coupons_trades):
            trades = tuple(prepare_risk_trade(
                trade, overrides=initial.index_overrides, at_par=request.use_at_par_coupons_trades,
                fx_settlements=request.fx_settlement_dates) for trade in request.portfolio)
            valuations = []
            coordinates = []
            cashflows = []
            evaluate, specs = _bind_cashflow_evaluation(request, initial, overrides)
            paid_rows = ()
            if include_paid:
                live_swaps = {spec.trade_id for spec in specs if request.context.includes_swap_payment(spec.pay_date)}
                if live_swaps != {trade.trade_id for trade in request.portfolio}:
                    raise UnsupportedSensitivityError("historical par stress cashflows require live swaps")
                history_view = replace(request, reports={"cashflow": cashflow_name}, include_past_cashflows=True)
                paid_rows = build_paid_swap_cashflow_report_rows(history_view, specs, initial)
                if len(paid_rows) != sum(spec.pay_date <= request.context.asof for spec in specs):
                    raise UnsupportedSensitivityError("historical par stress cashflows require observed paid fixings")

            def capture(label, state):
                coordinates.append((label, stress_market_coordinates(state, bindings, base=coordinate_base)))
                values = {trade.trade_id: value_prepared_risk_trade(
                    trade, market_for_trade(state.market, trade.trade_id, overrides, state.yield_curves))
                    for trade in trades}
                if not all(isfinite(value) for value in values.values()):
                    raise UnsupportedSensitivityError("nonfinite stress trade valuation")
                valuations.append((label, values))
                if generate_cashflows:
                    result, flows = evaluate(state.market, state.yield_curves)
                    cashflows.append((label, (*_cashflow_rows(request, result, flows), *paid_rows)))

            capture("BASE", simulation)
            for case in cases:
                capture(case.name, apply_node_stress(simulation, case, bindings, spreaded=spreaded))
            ordinary, _ = evaluate(initial, named_yields)

    reports = {npv_name: render_pricing_result_npv_csv(ordinary, native_format=True),
               value_name: render_stress_valuations(valuations, precision=precision, threshold=threshold),
               market_name: render_stress_market(request.context.asof, coordinates)}
    if par:
        reports[converted_name] = par_result.converted_xml
        reports[par_rates_name] = render_stress_par_rates(par_result.rates)
    if cashflow_name is not None:
        reports[cashflow_name] = render_stress_cashflows(cashflows, precision=precision)
    request.validate_sources_current()
    sources.require_current()
    return bundle_factory(CAPABILITY, source, tuple(active), reports, True,
                          "source-selected linear rates and FX trades on the ORE stress grid",
                          ({"name": "stress", "analytic": "stress", "requested": True, "status": "COMPLETE",
                            "output_files": stress_names,
                            "input_sha256": {**input_hashes, "stressMarketConfigFile": sim_source.sha256,
                                             "stressConfigFile": stress_source.sha256}},
                           {"name": "npv", "analytic": "npv", "requested": True, "status": "COMPLETE",
                            "output_files": (npv_name,)}))
