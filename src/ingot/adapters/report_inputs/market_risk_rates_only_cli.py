"""Source-bound rates-only contribution to the ordinary MarketRisk publisher."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.original_cli_completion import artifacts_complete
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import evaluate_cashflows
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.market_risk_scope import _safe_input_file, reprice_market_risk_rates_scope
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedScenarioRuleError
from ingot.ore_definitions.curves import CurvesRequest
from ingot.pricing import price
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_par_reports, render_native_rate_fx_scenarios,
    render_native_rate_fx_sensitivities,
)
from ingot.reports.ore_csv import render_pricing_result_cashflow_csv, render_pricing_result_npv_csv
from ingot.reports.publication import report_filename


def build_market_risk_reports(source: Path):
    """Select the single-currency swap lane and retain the existing mixed route."""
    from ingot.adapters.original_cli_source import _cross_currency_swap_portfolio, _portfolio_types
    from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint

    root = ET.parse(source).getroot()
    if (_portfolio_types(source, root) == ("swap",) and
            not _cross_currency_swap_portfolio(source, root)):
        ((trade_id, _),) = audit_market_risk_entrypoint(source).portfolio_trade_types
        return build_single_currency_rates_reports(source, root, trade_id)
    from ingot.adapters.report_inputs.market_risk_cli import build_market_risk_cli_reports

    return build_market_risk_cli_reports(source)


def _supported_rate_closure(sensitivity_file: Path, currency: str, shifts) -> bool:
    """Check that every explicit cross selector is covered by this rates market."""
    root = ET.parse(sensitivity_file).getroot()
    selected = {
        ("DiscountCurve/" if shift.key.kind == "DISCOUNT_CURVE" else "IndexCurve/")
        + shift.key.qualifier for shift in shifts
    }
    configured = {
        "DiscountCurve/" + node.get("ccy", "")
        for node in root.findall("./DiscountCurves/DiscountCurve")
        if node.get("ccy") == currency
    } | {
        "IndexCurve/" + name
        for node in root.findall("./IndexCurves/IndexCurve")
        if (name := node.get("index", "")).startswith(currency + "-")
    }
    if selected != configured:
        return False
    for pair in root.findall("./CrossGammaFilter/Pair"):
        for selector in (part.strip() for part in (pair.text or "").split(",")):
            if selector not in {f"DiscountCurve/{currency}", f"IndexCurve/{currency}"} | selected:
                return False
    return True


def build_single_currency_rates_reports(source: Path, root: ET.Element, trade_id: str):
    """Price the source swap on the ordinary market, then publish measured risk rows."""
    report = read_ore_report_request(root)
    active = tuple(report.active_by_name)
    if set(active) - {"npv", "cashflow", "curves", "sensitivity"}:
        raise ValueError("rates-only MarketRisk request contains unsupported analytics")
    risk = report.active_by_name["sensitivity"]
    params = risk.parameters
    allowed = {
        "active", "marketConfigFile", "sensitivityConfigFile", "pricingEnginesFile",
        "scenarioOutputFile", "sensitivityOutputFile", "outputSensitivityThreshold",
        "recalibrateModels", "parSensitivity", "optimiseRiskFactors", "alignPillars",
        "parSensitivityOutputFile", "outputJacobi", "jacobiOutputFile", "jacobiInverseOutputFile",
    }
    if set(params) - allowed:
        raise ValueError("rates-only MarketRisk has unsupported sensitivity controls")
    if "npv" not in active:
        raise ValueError("rates-only MarketRisk requires a selected ordinary NPV market")
    ordinary = read_request(source, analytic_scope=frozenset({"npv", "cashflow"}))
    if tuple(t.trade_id for t in ordinary.portfolio) != (trade_id,) or any(
        leg.currency != ordinary.context.base_currency for leg in ordinary.portfolio[0].legs
    ):
        raise ValueError("rates-only MarketRisk requires one reporting-currency swap")
    roles = resolve_market_roles(root, ordinary.market_config_file)
    if roles["pricing"].objects != roles["sensitivity"].objects:
        raise ValueError("rates-only MarketRisk requires the same source objects in pricing and sensitivity")
    setup = root.find("./Setup")
    if (risk.parameter("pricingEnginesFile", setup.findtext("Parameter[@name='pricingEnginesFile']"))
            != setup.findtext("Parameter[@name='pricingEnginesFile']")):
        raise ValueError("rates-only MarketRisk requires matching ordinary and sensitivity pricing engines")

    threshold = float(risk.parameter("outputSensitivityThreshold", "0.000001"))
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("invalid rates-only MarketRisk output threshold")
    # ORE reads the companion flag even on an inactive curves analytic.
    curves = report.by_name.get("curves")
    curve_params = curves.parameters if curves else {}
    calibration = CurvesRequest.from_parameters({**curve_params, "active": "Y"}).output_todays_market_calibration
    if root.findtext("./Setup/Parameter[@name='calendarAdjustment']"):
        raise ValueError("rates-only MarketRisk does not support calendar overrides")

    names = {name: filename for name, filename in ordinary.reports.items()}
    names.update(raw=risk.parameter("sensitivityOutputFile", "sensitivity.csv"),
                 scenario=risk.parameter("scenarioOutputFile", "scenario.csv"))
    if risk.parameter("parSensitivity", "N").casefold() in {"y", "yes", "1", "true"}:
        names["par"] = risk.parameter("parSensitivityOutputFile", "parsensitivity.csv")
    if "curves" in active:
        names["curves"] = report.active_by_name["curves"].output_file("curves.csv")
    if risk.parameter("outputJacobi", "N").casefold() in {"y", "yes", "1", "true"}:
        names["jacobian"] = risk.parameter("jacobiOutputFile", "jacobi.csv")
        names["inverse"] = risk.parameter("jacobiInverseOutputFile", "jacobi_inverse.csv")
    names["inventory"] = "sensitivity_config.csv"
    if "par" in names:
        names["quotes"] = "scenario_par_rates.csv"
    calibration_files = ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
    destinations = (*names.values(), *calibration_files)
    if any(not report_filename(name) for name in destinations) or len(
        {name.casefold() for name in destinations}
    ) != len(destinations):
        raise ValueError("unsafe or colliding rates-only report destinations")

    scenario_market = _safe_input_file(ordinary.input_dir, risk.parameter("marketConfigFile", ""), "sensitivity market")
    receipts = tuple(bind_source_file(path, "rates-only MarketRisk input") for path in (
        source, *ordinary.source_files.values(),
        _safe_input_file(ordinary.input_dir, risk.parameter("sensitivityConfigFile", ""), "sensitivity config"),
        scenario_market,
    ))
    if any(len(section) or (section.text or "").strip()
           for section in ET.parse(scenario_market).findall("./Market/CurveAlgebra")):
        raise UnsupportedScenarioRuleError("rates-only MarketRisk does not own active CurveAlgebra")
    # Same pricing market, contractual projection and renderers as ordinary CLI.
    snapshot = load_market_snapshot(ordinary)
    market = build_source_bound_market(ordinary, snapshot)
    specs = compile_cashflow_specs(ordinary, index_overrides=snapshot.index_overrides)
    priced = price(ordinary.context, ordinary.portfolio, evaluate_cashflows(ordinary, specs, market), market)
    valuation = reprice_market_risk_rates_scope(source, trade_ids=(trade_id,), include_cross_dependencies=True)
    result = valuation.pricing.result
    deltas = valuation.par.delta_pnl if valuation.par is not None else {}
    trade = NativeRateFxTradeRisk(trade_id, valuation.pricing.currency, 1., result, deltas)
    ccy = ordinary.context.base_currency
    files, artifacts = {}, []

    def add(kind, content, *, analytic="sensitivity", status="PARTIAL", reason=""):
        filename = names[kind]
        files[filename] = content
        artifacts.append(dict(name=f"analytic_output:{analytic}/{filename}", analytic=analytic,
                              requested=True, status=status, output_files=(filename,),
                              blockers=(reason,) if reason else ()))

    ordinary_writers = {"npv": render_pricing_result_npv_csv, "cashflow": render_pricing_result_cashflow_csv}
    for kind, render in ordinary_writers.items():
        if kind in names:
            add(kind, render(priced), analytic=kind, status="COMPLETE")
    from ingot.adapters.report_inputs.market_risk_configured_inventory import render_configured_factor_inventory

    complete_risk = (
        risk.parameter("optimiseRiskFactors", "N").casefold() in {"y", "yes", "1", "true"}
        and valuation.scope.align_pillars and valuation.par is not None
        and _supported_rate_closure(valuation.scope.sensitivity_file, ccy, valuation.scope.sensitivity.shifts)
    )
    reason = "" if complete_risk else "request-wide rates scenario and par helper closure is unavailable"
    status = "COMPLETE" if complete_risk else "PARTIAL"
    add("raw", render_native_rate_fx_sensitivities((trade,), ccy, threshold, par=False),
        status=status, reason=reason)
    add("scenario", render_native_rate_fx_scenarios((trade,), threshold), status=status, reason=reason)
    if "par" in names:
        if valuation.par is None:
            raise ValueError("requested rates-only par valuation is missing")
        add("par", render_native_rate_fx_sensitivities((trade,), ccy, threshold, par=True),
            status=status, reason=reason)
    if complete_risk:
        add("inventory", render_configured_factor_inventory(source), status=status)
        matrices = render_native_rate_fx_par_reports(
            valuation.par.jacobian, valuation.par.base_rates, valuation.scope.sensitivity.shifts,
            include_matrices="jacobian" in names)
        for kind, key in (("quotes", "scenario_par_rates"), ("jacobian", "jacobi"),
                          ("inverse", "jacobi_inverse")):
            if kind in names:
                add(kind, matrices[key], status=status)
    for kind, filename in names.items():
        if filename not in files:
            analytic = kind if kind in {"npv", "cashflow", "curves"} else "sensitivity"
            blocker = "rates-only curves output is unavailable" if kind == "curves" else reason
            artifacts.append(dict(name=f"analytic_output:{analytic}/{filename}", analytic=analytic,
                                  requested=True, status="DEFERRED", output_files=(), deferred_files=(filename,),
                                  blockers=(blocker or "requested report is unavailable",)))
    artifacts.append(dict(name="analytic:sensitivity", analytic="sensitivity", requested=True,
                          status=status, output_files=(), blockers=(reason,) if reason else ()))
    artifacts.append(dict(name="market_calibration", analytic="curves", requested=calibration,
                          status="DEFERRED" if calibration else "NOT_REQUESTED", output_files=(),
                          deferred_files=calibration_files if calibration else (),
                          blockers=("complete today's-market companion coverage is unavailable",) if calibration else ()))
    for item in receipts:
        if item != bind_source_file(item.path, "rates-only MarketRisk input"):
            raise ValueError("rates-only MarketRisk source changed during report preparation")
    complete = artifacts_complete(artifacts)
    return files, active, complete, "source-selected single-currency rates sensitivity", artifacts
