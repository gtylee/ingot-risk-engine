"""Map non-pricing FX analytics to available files and source blockers."""
from __future__ import annotations

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.exposure_fx_manifest_types import (
    ExposureFxArtifactStatus, ExposureFxManifestError,
    _add_report, _artifact, _configured_file, _output_file,
)
from ingot.adapters.report_inputs.original_curves import (
    OriginalCurvesReportCoverage, UnsupportedCurvesReport,
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.reports.curves import render_curves_csv
from ingot.reports.ore_request import OreReportRequest, OreReportRequestError, parse_ore_boolean


def _flag(analytic, name: str, default: str) -> bool:
    try:
        return parse_ore_boolean(analytic.parameter(name) or default, f"{analytic.name}/{name}")
    except OreReportRequestError as exc:
        raise ExposureFxManifestError(str(exc)) from exc


def _curves_status(analytic, assembly, reports, statuses) -> OriginalCurvesReportCoverage | None:
    if analytic is None or not analytic.active:
        statuses.extend((
            _artifact("curves", "curves", False),
            _artifact("market_calibration", "curves", False),
        ))
        return None
    # Native market calibration is enabled unless explicitly disabled, even
    # when a curve request cannot be represented by this route.
    calibration = _flag(analytic, "outputTodaysMarketCalibration", "Y")
    output = _output_file(analytic, "outputFileName", "curves.csv")
    try:
        coverage = inspect_original_curves_report(assembly)
    except UnsupportedCurvesReport as exc:
        statuses.append(_artifact("curves", "curves", True, (output,), blockers=(str(exc),)))
        if calibration:
            statuses.append(_artifact(
                "market_calibration", "curves", True,
                ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"),
                blockers=("curve request could not be inspected for calibration-report support",),
            ))
        else:
            statuses.append(_artifact("market_calibration", "curves", False))
        return None

    blockers = tuple(
        f"{column.role} {column.name} ({column.reference}): {column.blocker}"
        for column in coverage.blocked_columns
    )
    if blockers:
        statuses.append(_artifact("curves", "curves", True, (output,), blockers=blockers))
        for filename, text in render_original_curve_diagnostics(coverage).items():
            _add_report(reports, filename, text)
            statuses.append(_artifact(filename.removesuffix(".csv"), "curves", True,
                                      (filename,), row_count=len(text.splitlines()) - 1))
    else:
        _add_report(reports, output, render_curves_csv(coverage.report_values))
        statuses.append(_artifact(
            "curves", "curves", True, (output,), row_count=len(coverage.grid),
        ))

    if calibration:
        blocker = coverage.market_calibration_blocker or (
            "requested today's-market calibration report is unavailable",
        )
        blockers = (blocker,) if isinstance(blocker, str) else tuple(blocker)
        statuses.append(_artifact(
            "market_calibration", "curves", True,
            ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"),
            blockers=blockers,
        ))
    else:
        statuses.append(_artifact("market_calibration", "curves", False))
    return coverage


def append_fx_request_coverage(
    request: OreReportRequest,
    assembly: ExposureMarketAssembly,
    reports: dict[str, str],
    statuses: list[ExposureFxArtifactStatus],
) -> OriginalCurvesReportCoverage | None:
    """Append status for cashflow, curves, simulation and XVA request sections."""
    analytics = request.by_name
    cashflow = analytics.get("cashflow")
    if cashflow is not None and cashflow.active:
        output = _output_file(cashflow, "outputFileName", "flows.csv")
        statuses.append(_artifact(
            "cashflow", "cashflow", True, (output,),
            blockers=(
                "the existing typed flows.csv report contract does not support FxForward or FxOption; "
                "embedded additional-results cashFlowResults are engine diagnostics, not ordinary cashflow rows",
            ),
        ))
    else:
        statuses.append(_artifact("cashflow", "cashflow", False))

    coverage = _curves_status(analytics.get("curves"), assembly, reports, statuses)

    simulation = analytics.get("simulation")
    if simulation is not None and simulation.active:
        files = (_configured_file(simulation, "cubeFile")
                 + _configured_file(simulation, "aggregationScenarioDataFileName"))
        statuses.append(_artifact(
            "simulation", "simulation", True, files,
            blockers=("the deterministic FX report inputs do not generate pathwise scenario or cube files",),
        ))
    else:
        statuses.append(_artifact("simulation", "simulation", False))

    portfolio_details = analytics.get("portfolioDetails")
    if portfolio_details is not None and portfolio_details.active:
        statuses.append(_artifact(
            "portfolio_details", "portfolioDetails", True,
            (_output_file(portfolio_details, "riskFactorFileName", "riskFactors.csv"),
             _output_file(portfolio_details, "marketObjectFileName", "marketObjects.csv")),
            blockers=("the deterministic FX report inputs do not generate portfolio details",),
        ))

    xva = analytics.get("xva")
    if xva is None or not xva.active:
        statuses.append(_artifact("xva", "xva", False))
        return coverage

    files = (_configured_file(xva, "rawCubeOutputFile")
             + _configured_file(xva, "netCubeOutputFile"))
    statuses.append(_artifact(
        "xva", "xva", True, files,
        blockers=("the original FX counterparty valuation cube and XVA processing are not implemented",),
    ))
    for parameter, name in (
        ("exposureProfiles", "xva_exposure_profiles"),
        ("exposureProfilesByTrade", "xva_exposure_profiles_by_trade"),
        ("cva", "xva_cva"),
    ):
        if _flag(xva, parameter, "Y"):
            statuses.append(_artifact(
                name, "xva", True, blockers=(
                    f"source requests xva/{parameter}=Y, but the original FX XVA route does not produce this result",
                ),
            ))
        else:
            statuses.append(_artifact(name, "xva", False))
    return coverage
