"""Source-bound rates-only contribution to the ordinary MarketRisk publisher."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.original_cli_completion import artifacts_complete
from ingot.adapters.ore_input import resolve_pricing_request
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import evaluate_cashflows
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.market_risk_scope import resolve_rates_scope, reprice_resolved_rates_scope
from ingot.domain import Swap
from ingot.reports.ore_request import OreOptionStatus, OreReportRequest, parse_ore_boolean
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedScenarioRuleError
from ingot.ore_definitions.curves import CurvesRequest
from ingot.pricing import price
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import (
    LinearZeroPolicy, ORESensitivityCurveSelection, select_ore_sensitivity_curve,
)
from ingot.reports.native_market_risk import (
    NativeRateFxTradeRisk, render_native_rate_fx_par_reports, render_native_rate_fx_scenarios,
    render_native_rate_fx_sensitivities,
)
from ingot.reports.ore_csv import render_pricing_result_cashflow_csv, render_pricing_result_npv_csv
from ingot.reports.publication import report_filename


def build_market_risk_bundle(source: Path, bundle, root: ET.Element | None, report: OreReportRequest | None):
    """Assemble the ordinary MarketRisk publication bundle."""
    reports, active, complete, description, artifacts = build_market_risk_reports(source, root=root, report=report)
    return bundle("market_risk_sensitivity", source, active, reports, complete, description, artifacts)


def build_market_risk_reports(source: Path, *, root: ET.Element | None = None,
                              report: OreReportRequest | None = None):
    """Select the single-currency swap lane and retain the existing mixed route."""
    from ingot.adapters.original_cli_source import _cross_currency_swap_portfolio, _portfolio_types

    if root is None:
        root = ET.parse(source).getroot()
    portfolio_types = _portfolio_types(source, root)
    if (portfolio_types and set(portfolio_types) == {"swap"}
            and not _cross_currency_swap_portfolio(source, root)):
        if len(portfolio_types) > 2:
            raise UnsupportedScenarioRuleError(
                "rates-only MarketRisk supports at most two ordinary swaps")
        try:
            return build_single_currency_rates_reports(source, root, report or read_ore_report_request(root))
        except (OSError, ValueError, ET.ParseError) as exc:
            raise UnsupportedScenarioRuleError(str(exc)) from exc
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


def _jacobian_reports_requested(report: OreReportRequest, risk) -> bool:
    """Apply the native no-par inert rule before planning Jacobian artifacts."""
    requested = parse_ore_boolean(risk.parameter("outputJacobi", "N"),
                                  "sensitivity outputJacobi")
    if not requested:
        return False
    par_enabled = parse_ore_boolean(risk.parameter("parSensitivity", "N"),
                                    "sensitivity parSensitivity")
    if not par_enabled:
        return report.option_contract("sensitivity", "outputJacobi").status is not OreOptionStatus.NATIVE_INERT
    return True


def _selected_yield_references(trades, pricing_role) -> frozenset[str]:
    """Resolve the selected swaps' actual pricing discount and index curves."""
    discounts = pricing_role.objects["DiscountingCurves"].values
    forwards = pricing_role.objects["IndexForwardingCurves"].values
    references = set()
    for trade in trades:
        for leg in trade.legs:
            reference = discounts.get(leg.currency)
            if reference is None:
                raise ValueError(f"pricing role lacks a discount curve for {leg.currency}")
            references.add(reference)
            if leg.index is not None:
                reference = forwards.get(leg.index)
                if reference is None:
                    raise ValueError(f"pricing role lacks a forwarding curve for {leg.index}")
                references.add(reference)
    if not references:
        raise ValueError("selected MarketRisk swap has no source yield-curve dependencies")
    return frozenset(references)


def build_single_currency_rates_reports(source: Path, root: ET.Element, report: OreReportRequest):
    """Value one resolved source swap on the pricing and sensitivity markets."""
    selected = report.active_by_name
    active = tuple(selected)
    if set(active) - {"npv", "cashflow", "curves", "sensitivity"}:
        raise ValueError("rates-only MarketRisk request contains unsupported analytics")
    risk = selected["sensitivity"]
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
    ordinary, roles = resolve_pricing_request(source, root=root, analytic_scope=frozenset({"npv", "cashflow"}))
    trades = tuple(ordinary.portfolio)
    if (not trades or any(not isinstance(trade, Swap)
                          or {leg.currency for leg in trade.legs} != {ordinary.context.base_currency}
                          for trade in trades)):
        raise ValueError("rates-only MarketRisk requires reporting-currency swaps")
    if not ordinary.source_files["portfolioFile"].is_relative_to(ordinary.input_dir):
        raise ValueError("selected rates portfolio must remain within the selected ORE input directory")
    if "sensitivity" not in roles:
        raise ValueError("rates-only MarketRisk requires a resolved sensitivity selector")
    # ORE's ordinary sensitivity baseline is priced with the pricing market;
    # its bumped market is built from sensitivity.marketConfigFile. The
    # top-level Markets/sensitivity selector is not consulted by this route.
    engines = report.setup_parameters.get("pricingEnginesFile")
    if risk.parameter("pricingEnginesFile", engines) != engines:
        raise ValueError("rates-only MarketRisk requires matching ordinary and sensitivity pricing engines")

    threshold = float(risk.parameter("outputSensitivityThreshold", "0.000001"))
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("invalid rates-only MarketRisk output threshold")
    # ORE reads the companion flag even on an inactive curves analytic.
    curves = report.by_name.get("curves")
    curve_params = curves.parameters if curves else {}
    calibration = (curves is not None and
                   CurvesRequest.from_parameters({**curve_params, "active": "Y"})
                   .output_todays_market_calibration)
    linear_zero_policy = (
        LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED
        if set(active) == {"npv", "cashflow", "sensitivity"} and not calibration
        else LinearZeroPolicy.FAIL_CLOSED
    )
    if report.setup_parameters.get("calendarAdjustment"):
        raise ValueError("rates-only MarketRisk does not support calendar overrides")

    par_requested = risk.parameter("parSensitivity", "N").casefold() in {"y", "yes", "1", "true"}
    names = dict(ordinary.reports)
    names.update(raw=risk.parameter("sensitivityOutputFile", "sensitivity.csv"),
                 scenario=risk.parameter("scenarioOutputFile", "scenario.csv"))
    if par_requested:
        names["par"] = risk.parameter("parSensitivityOutputFile", "parsensitivity.csv")
    if "curves" in active:
        names["curves"] = selected["curves"].output_file("curves.csv")
    if _jacobian_reports_requested(report, risk):
        names["jacobian"] = risk.parameter("jacobiOutputFile", "jacobi.csv")
        names["inverse"] = risk.parameter("jacobiInverseOutputFile", "jacobi_inverse.csv")
    names["inventory"] = "sensitivity_config.csv"
    if "par" in names:
        names["quotes"] = "scenario_par_rates.csv"
    calibration_files = (
        "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv",
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv",
        "todaysmarketcalibration_coverage.json",
    )
    destinations = (*names.values(), *calibration_files)
    if any(not report_filename(name) for name in destinations) or len(
        {name.casefold() for name in destinations}
    ) != len(destinations):
        raise ValueError("unsafe or colliding rates-only report destinations")

    scope = resolve_rates_scope(ordinary, params, include_cross_dependencies=True,
                                pricing_role=roles["pricing"])
    curve_selection: ORESensitivityCurveSelection | None = select_ore_sensitivity_curve(
        scope.sensitivity_market_file, linear_zero_policy=linear_zero_policy)
    receipts = tuple(bind_source_file(path, "rates-only MarketRisk input") for path in (
        source, *ordinary.source_files.values(), scope.sensitivity_file, scope.sensitivity_market_file,
    ))
    if any(len(section) or (section.text or "").strip()
           for section in ET.parse(scope.sensitivity_market_file).findall("./Market/CurveAlgebra")):
        raise UnsupportedScenarioRuleError("rates-only MarketRisk does not own active CurveAlgebra")
    valuation = reprice_resolved_rates_scope(
        scope, pricing_role=roles["pricing"], curve_selection=curve_selection)
    market = valuation.source_market
    specs = compile_cashflow_specs(ordinary, index_overrides=market.index_overrides)
    priced = price(ordinary.context, ordinary.portfolio, evaluate_cashflows(ordinary, specs, market), market)
    calibration_result = None
    if calibration:
        selected_references = _selected_yield_references(ordinary.portfolio, roles["pricing"])
        from ingot.adapters.report_inputs.source_calibration_reports import (
            build_requested_source_calibration_reports,
        )

        calibration_result = build_requested_source_calibration_reports(
            source,
            pricing_configuration=roles["pricing"].requested_configuration,
            required_references=selected_references,
            include_inactive_curves_analytic=True,
        )
        if calibration_result is None or not calibration_result.complete:
            blockers = (() if calibration_result is None else tuple(
                row.get("reason", "selected helper evidence is incomplete")
                for row in calibration_result.coverage
                if row.get("quote_status") != "COMPUTED"
                or row.get("cashflows_status") != "COMPUTED"))
            detail = "; ".join(str(item) for item in blockers) or "requested source helpers are unavailable"
            raise ValueError(f"selected-source MarketRisk calibration is incomplete: {detail}")
        forbidden = {"todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"}
        if forbidden.intersection(calibration_result.files):
            raise ValueError("selected-source calibration cannot claim native whole-market report names")
    trade_risks = tuple(NativeRateFxTradeRisk(
        trade.trade_id, valuation.pricing.currency, 1., valuation.trade_results[trade.trade_id],
        valuation.par.trade_delta_pnl[trade.trade_id] if par_requested and valuation.par is not None else {},
        par_shifts=None if par_requested else (),
    ) for trade in trades)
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
    if calibration_result is not None:
        if {name.casefold() for name in calibration_result.files} & {
                name.casefold() for name in names.values()}:
            raise ValueError("selected calibration report collides with a MarketRisk output")
        files.update(calibration_result.files)
    from ingot.adapters.report_inputs.market_risk_configured_inventory import render_configured_factor_inventory

    complete_risk = (
        risk.parameter("optimiseRiskFactors", "N").casefold() in {"y", "yes", "1", "true"}
        and valuation.scope.align_pillars
        and (not par_requested or valuation.par is not None)
        and _supported_rate_closure(valuation.scope.sensitivity_file, ccy, valuation.scope.sensitivity.shifts)
    )
    reason = "" if complete_risk else (
        "request-wide rates scenario and par helper closure is unavailable"
        if par_requested else "aligned rates raw and scenario closure is unavailable"
    )
    status = "COMPLETE" if complete_risk else "PARTIAL"
    add("raw", render_native_rate_fx_sensitivities(trade_risks, ccy, threshold, par=False),
        status=status, reason=reason)
    add("scenario", render_native_rate_fx_scenarios(trade_risks, threshold), status=status, reason=reason)
    if "par" in names:
        if valuation.par is None:
            raise ValueError("requested rates-only par valuation is missing")
        add("par", render_native_rate_fx_sensitivities(trade_risks, ccy, threshold, par=True),
            status=status, reason=reason)
    if complete_risk:
        try:
            inventory = render_configured_factor_inventory(source, curve_selection=curve_selection)
        except RuntimeError as exc:
            if (curve_selection.interpolation == "LinearZero"
                    and "past max curve time" in str(exc)):
                raise UnsupportedScenarioRuleError(
                    "grid-bounded LinearZero inventory needs a date beyond a configured curve node") from exc
            raise
        add("inventory", inventory, status=status)
        if par_requested:
            assert valuation.par is not None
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
    if calibration_result is not None:
        artifacts.append(dict(
            name="market_calibration", analytic="curves", requested=True,
            status="COMPLETE", output_files=tuple(calibration_result.files),
            blockers=(), coverage_file="todaysmarketcalibration_coverage.json",
            scope="selected pricing-role discount and projection curves for the source swap",
            source_curve_references=tuple(sorted(selected_references)),
            source_sha256=dict(calibration_result.source_hashes),
        ))
    else:
        artifacts.append(dict(name="market_calibration", analytic="curves", requested=False,
                              status="NOT_REQUESTED", output_files=(), deferred_files=(), blockers=()))
    for item in receipts:
        if item != bind_source_file(item.path, "rates-only MarketRisk input"):
            raise ValueError("rates-only MarketRisk source changed during report preparation")
    complete = artifacts_complete(artifacts)
    return files, active, complete, "source-selected single-currency rates sensitivity", artifacts
