"""Ordinary XML publication for the fixed joint equity, rates and FX slice."""
from __future__ import annotations

from ingot.adapters.original_cli_source import equity_xva_analytics
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_equity_ordinary import price_exposure_equity_ordinary
from ingot.adapters.report_inputs.exposure_heterogeneous_ordinary import build_heterogeneous_ordinary_artifacts
from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts
from ingot.adapters.report_inputs.exposure_linear_lgm_xva import build_original_exposure_linear_lgm_xva
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    _flag, read_linear_xva_source_controls, requested_linear_adjustments,
)
from ingot.adapters.scenario_inputs.exposure_equity_marks import price_exposure_equity_marks
from ingot.adapters.scenario_inputs.exposure_equity_model_market import build_fixed_equity_exposure_source
from ingot.errors import UnsupportedInputError
from ingot.reports.publication import report_filename


def _controls(entrypoint, assembly):
    controls = read_linear_xva_source_controls(entrypoint, paths=getattr(assembly, "run_paths", None))
    params = controls.params
    active = assembly.report_request.active_by_name
    if (not equity_xva_analytics(active)
            or params.get("calculationType", "Symmetric") != "Symmetric"
            or params.get("allocationMethod", "None") != "None"
            or requested_linear_adjustments(params) != ("CVA",)
            or _flag(params, "cvaSensi")
            or any(params.get(key) for key in ("dvaName", "fvaBorrowingCurve", "fvaLendingCurve"))
            or any(flag != "false" for flag in controls.csa_active_flags.values())):
        raise UnsupportedInputError("mixed equity XVA supports only ordinary inactive CSA Symmetric CVA")
    # The branch binds a single domestic report and simulation currency.
    # Native independently accepts different analytic bases; inheriting the
    # model base here would silently mislabel NPV or ignore XVA conversion.
    analytic_bases = tuple(active[name].parameter("baseCurrency", "").strip()
                           for name in ("npv", "simulation", "xva"))
    if not analytic_bases[0] or len(set(analytic_bases)) != 1:
        raise UnsupportedInputError("mixed equity requires one explicit NPV, simulation and XVA base currency")
    dump = active["simulation"].parameter("scenariodump", "")
    if dump and not report_filename(dump):
        raise UnsupportedInputError("unsafe source equity scenario file")
    return dump


def build_equity_xva_bundle(entrypoint, make_bundle):
    assembly = assemble_exposure_market(entrypoint, include_ccs_calibration_market=False)
    dump = _controls(entrypoint, assembly)
    source, equity, forecast, dividend = build_fixed_equity_exposure_source(entrypoint, assembly)
    equity_paths = price_exposure_equity_marks(source, equity, forecast, dividend)
    run = build_original_exposure_linear_lgm_xva(
        entrypoint, calibrated_source=source, include_closeout_marks=False,
        equity_marks=equity_paths.marks,
    )
    currency = equity.source.currency
    base = source.calibrated_run.generated_paths.scenarios.base_currency
    equity_reports = price_exposure_equity_ordinary(
        equity, base_currency=base, fx_to_base={currency: assembly.roles["pricing"].local_to(currency, base)})
    ordinary, artifacts, active = build_heterogeneous_ordinary_artifacts(
        assembly, equity_reports=equity_reports)
    computed, path_artifacts = build_linear_cli_path_artifacts(entrypoint, run=run)
    if set(ordinary) & set(computed):
        raise UnsupportedInputError("mixed equity report destinations collide")
    reports = {**ordinary, **computed}
    artifacts = (*artifacts, *path_artifacts)
    if dump:
        from ingot.adapters.report_inputs.exposure_equity_scenario_report import stream_equity_scenario_report

        if dump.casefold() in {name.casefold() for name in reports}:
            raise UnsupportedInputError("mixed equity scenario dump report destination collides")
        reports[dump] = stream_equity_scenario_report(source, equity_paths)
        artifacts += ({"name": "scenario_market_dump", "analytic": "simulation", "requested": True,
                       "status": "COMPLETE", "output_files": (dump,), "row_count": None,
                       "blockers": ()},)
    assembly.assert_sources_unchanged()
    equity.source.require_current()
    return make_bundle("equity_mixed_xva", entrypoint, active, reports,
                       all(row["status"] == "COMPLETE" for row in artifacts),
                       "fixed exact LGM with single foreign equity and inactive CSA CVA", artifacts)
