"""Bound original ORE observation-exercise reports to the ordinary CLI.

Conditional observation pricing is a distinct analytic from today's-market
NPV and contractual cashflow reports. The scoped filenames and coverage
manifest deliberately make this distinction visible until the original
requested report bundle is fully represented.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_csa_source import assert_opening_balances_unchanged
from ingot.adapters.report_inputs.exposure_observation_exercise_reports import (
    render_observation_exercise_scoped_reports, render_recorded_bermudan_active_csa_side_reports,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.original_cli_source import _portfolio_root
from ingot.adapters.report_inputs.source_calibration_reports import (
    requested_source_calibration_spec, SCOPED_CALIBRATION_FILENAME,
    SCOPED_HELPER_CASHFLOWS_FILENAME, CALIBRATION_COVERAGE_FILENAME,
)
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import render_lgm_simulation_artifacts
from ingot.adapters.report_inputs.inactive_csa_side_source import build_source_inactive_csa_side_reports
from ingot.adapters.report_inputs.original_curves import (
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.reports.curves import render_curves_csv
from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
    build_observation_exercise_exposure,
)
from ingot.reports.publication import report_filename
from ingot.adapters.report_inputs.exposure_exercise_ordinary_publication import (
    ordinary_exercise_artifacts, pricing_scoped_name,
    rates_fx_calibration_name, scoped_calibration_artifact,
)


_COVERAGE = "observation_exercise_coverage.json"
_SCOPED_SUFFIX = "_observation_scoped.csv"


def _safe(name: str | None, default: str | None = None) -> str | None:
    value = name if name is not None else default
    if value is not None and not report_filename(value):
        raise ValueError(f"unsafe configured observation report filename {value!r}")
    return value


def _scoped_filename(name: str) -> str:
    """Preserve the configured CSV stem without occupying the full output."""
    path = Path(name)
    return path.stem + "_observation_scoped" + path.suffix


def _flag(analytic, name, default):
    value = analytic.parameter(name, default)
    if value not in {"Y", "N"}:
        raise ValueError(f"unresolved source {analytic.name}/{name} flag")
    return value == "Y"


def _artifact(name, analytic, status, files=(), *, blockers=(), unavailable=(), **details):
    return {
        "name": name, "analytic": analytic, "requested": True, "status": status,
        "output_files": tuple(files), "row_count": None, "blockers": tuple(blockers),
        "unavailable_native_outputs": tuple(unavailable), **details,
    }


def build_observation_exercise_cli_artifacts(source: Path):
    """Compute source observations and publish only represented report rows."""
    source = Path(source).resolve()
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    active = read_ore_report_request(root).active_by_name
    if not {"npv", "simulation", "xva"} <= set(active):
        raise ValueError("observation exercise CLI requires NPV, simulation and XVA source analytics")
    sim, xva = active["simulation"], active["xva"]
    cube = _safe(sim.parameter("cubeFile"), "cube.csv.gz")
    scenario = _safe(sim.parameter("aggregationScenarioDataFileName"), "scenariodata.csv.gz")
    if (xva.parameter("cubeFile") != cube or xva.parameter("scenarioFile") != scenario):
        raise ValueError("configured simulation and XVA artifact identity differs")
    raw_name = _safe(xva.parameter("rawCubeOutputFile"))
    net_name = _safe(xva.parameter("netCubeOutputFile"))
    individual = _flag(xva, "writeIndividualExposureReports", "Y")
    net_exposure = _flag(xva, "exposureProfiles", "N")
    trade_exposure = _flag(xva, "exposureProfilesByTrade", "N")
    additional = _flag(active["npv"], "additionalResults", "N")
    # Report destinations are validated before computation, including unavailable
    # native destinations: an invalid source request must not be partially run.
    npv_name = _safe(active["npv"].output_file("npv.csv"))
    cashflow_name = (_safe(active["cashflow"].output_file("flows.csv"))
                     if "cashflow" in active else None)
    curves_name = (_safe(active["curves"].output_file("curves.csv"))
                   if "curves" in active else None)
    calibration_name = (_safe(active["calibration"].parameter("outputFile"), "calibration.csv")
                        if "calibration" in active else None)
    portfolio = _portfolio_root(source, root)
    if portfolio is None:
        raise ValueError("observation report planning requires the selected portfolio")
    trades = portfolio.findall("Trade")
    ids = tuple((trade.get("id") or "").strip() for trade in trades)
    nets = tuple(sorted({(trade.findtext("./Envelope/NettingSetId") or "").strip()
                        for trade in trades}))
    if not ids or any(not tid for tid in ids) or len(set(ids)) != len(ids) or not all(nets):
        raise ValueError("observation report planning requires unique source trade and netting identities")

    # Native fixed names and diagnostic suffixes form one namespace. Reserve
    # all destinations up front, even if the later valuation is only partial.
    configured = [name for name in (
        cube, scenario, raw_name, net_name, npv_name, cashflow_name, curves_name,
        calibration_name, "xva.csv") if name is not None]
    diagnostics = [_COVERAGE]
    for name in (raw_name, net_name):
        if name is not None:
            diagnostics.append(_scoped_filename(name))
    for name in (npv_name, cashflow_name):
        if name is not None:
            diagnostics.append(pricing_scoped_name(name))
    if calibration_name is not None:
        diagnostics.append(rates_fx_calibration_name(calibration_name))
    if additional:
        configured.append("additional_results.csv")
        diagnostics.append(pricing_scoped_name("additional_results.csv"))
    if individual and trade_exposure:
        configured.extend(f"exposure_trade_{tid}.csv" for tid in ids)
        diagnostics.extend(f"exposure_trade_{tid}{_SCOPED_SUFFIX}" for tid in ids)
    if individual and net_exposure:
        configured.extend(f"exposure_nettingset_{net}.csv" for net in nets)
        diagnostics.extend(f"exposure_nettingset_{net}{_SCOPED_SUFFIX}" for net in nets)
        configured.extend(name for net in nets for name in (
            f"cva_sensitivity_nettingset_{net}.csv", f"colva_nettingset_{net}.csv"))
    diagnostics.append("xva" + _SCOPED_SUFFIX)
    if curves_name:
        diagnostics.extend((f"{Path(curves_name).stem}_supported.csv",
                            f"{Path(curves_name).stem}_coverage.csv"))
    if requested_source_calibration_spec(raw) is not None:
        configured.extend((MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME))
        diagnostics.extend((SCOPED_CALIBRATION_FILENAME, SCOPED_HELPER_CASHFLOWS_FILENAME,
                            CALIBRATION_COVERAGE_FILENAME))
    # Native ORE also writes these fixed ancillary names. The scoped engine
    # does not publish them yet, but a configured cube must not masquerade
    # as one of these independently owned outputs.
    configured.extend(("marketdata.csv", "fixings.csv", "dividends.csv",
                       "pricingstats.csv", "runtimes.csv"))
    planned = configured + diagnostics
    if (any(not report_filename(name) for name in planned)
            or len({name.casefold() for name in planned}) != len(planned)):
        raise ValueError("configured observation report filenames collide or are unsafe")

    run = build_observation_exercise_exposure(source)
    if (source.read_bytes() != raw
            or run.source_sha256.get("oreXml") != sha256(raw).hexdigest()):
        raise ValueError("observation report source entrypoint changed during valuation")
    scoped = render_observation_exercise_scoped_reports(run, stream_cubes=True)
    reports = {}
    excluded = dict(run.excluded)
    complete_nets = tuple(sorted(run.complete_netting_sets))
    incomplete_nets = tuple(sorted(set(run.source_netting_sets) - set(complete_nets)))
    full_portfolio = not excluded and not incomplete_nets

    def publish(name, content, *, configured_native=False):
        if not report_filename(name) or name.casefold() in {key.casefold() for key in reports}:
            raise ValueError(f"invalid or colliding report filename {name!r}")
        if not configured_native and name.casefold() in {key.casefold() for key in configured}:
            raise ValueError(f"scoped filename occupies configured native destination {name!r}")
        reports[name] = content

    def native_name(scoped_name):
        if not scoped_name.endswith(_SCOPED_SUFFIX):
            raise ValueError(f"unexpected scoped observation report {scoped_name!r}")
        return scoped_name.removesuffix(_SCOPED_SUFFIX) + ".csv"

    for filename, value in scoped.items():
        if filename == "rawcube" + _SCOPED_SUFFIX:
            if raw_name is not None:
                publish(raw_name if full_portfolio else _scoped_filename(raw_name), value,
                        configured_native=full_portfolio)
        elif filename == "netcube" + _SCOPED_SUFFIX:
            if net_name is not None and complete_nets:
                publish(net_name if full_portfolio else _scoped_filename(net_name), value,
                        configured_native=full_portfolio)
        elif filename.startswith("exposure_trade_"):
            if individual and trade_exposure:
                publish(native_name(filename) if full_portfolio else filename, value,
                        configured_native=full_portfolio)
        elif filename.startswith("exposure_nettingset_"):
            if individual and net_exposure:
                publish(native_name(filename) if full_portfolio else filename, value,
                        configured_native=full_portfolio)
        elif filename == "xva" + _SCOPED_SUFFIX:
            publish("xva.csv" if full_portfolio else filename, value,
                    configured_native=full_portfolio)
        elif filename == _COVERAGE:
            publish(filename, value)
        else:
            raise ValueError(f"unknown observation exercise report {filename!r}")

    blockers = []
    if not full_portfolio:
        blockers.append(
            "Scoped conditional observation marks and unilateral CVA are published; "
            "native whole-portfolio report names are reserved for complete supported coverage.")
    if excluded:
        blockers.append("Unsupported source trade(s): " + "; ".join(
            f"{key}: {reason}" for key, reason in sorted(excluded.items())))
    if incomplete_nets:
        blockers.append("Incomplete netting sets omitted: " + ", ".join(incomplete_nets))
    if not individual and (trade_exposure or net_exposure):
        blockers.append("Combined exposure report format is not represented by this route")

    xva_expected = tuple(name for name in (raw_name, net_name, "xva.csv") if name is not None)
    if individual and trade_exposure:
        xva_expected += tuple(
            f"exposure_trade_{tid}.csv" for tid in sorted((*run.assignments.trade_ids, *excluded)))
    if individual and net_exposure:
        xva_expected += tuple(f"exposure_nettingset_{net}.csv" for net in run.source_netting_sets)
        xva_expected += tuple(name for net in run.source_netting_sets for name in (
            f"cva_sensitivity_nettingset_{net}.csv", f"colva_nettingset_{net}.csv"))
        if full_portfolio and run.active_csa is not None:
            for name, value in render_recorded_bermudan_active_csa_side_reports(run.active_csa).items():
                publish(name, value, configured_native=True)
        elif full_portfolio:
            try:
                side = build_source_inactive_csa_side_reports(
                    run.source.assembly, netting_sets=complete_nets, dates=run.dates,
                    expected_netting_sha256=run.source_sha256["csaFile"])
            except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
                blockers.append(f"Requested CVA sensitivity/COLVA companion reports: {exc}")
            else:
                for name, value in side.items():
                    publish(name, value, configured_native=True)
        else:
            blockers.append("Full-portfolio CVA sensitivity and collateral companions remain unavailable")
    xva_unavailable = tuple(name for name in xva_expected if name not in reports)
    if full_portfolio and xva_unavailable and not blockers:
        blockers.append("One or more expected native XVA report outputs were not produced")
    artifacts = [
        _artifact("observation_exercise", "xva", "PARTIAL" if blockers else "COMPLETE", tuple(reports),
            blockers=blockers, unavailable=xva_unavailable,
            coverage_file=_COVERAGE, source_sha256=dict(run.source_sha256),
            included_trades=tuple(sorted(run.assignments.trade_ids)), excluded_trades=excluded,
            complete_netting_sets=complete_nets, omitted_incomplete_netting_sets=incomplete_nets,
            path_count=len(run.numeraires.path_ids), observation_count=len(run.dates),
            computed_adjustments=(("CVA",) if run.active_csa is None else ("CVA", "COLVA", "CollateralFloor")),
            strict_parity_claim=False),
    ]
    if full_portfolio:
        # The same conditional source run owns the full curve/FX simulation
        # identity and the float-stored complete cube; never rebuild or lift a
        # subset from a separate scenario stream for native transport.
        calibrated = run.source.calibrated_run
        generated = calibrated.generated_paths
        projection = run.source.projection
        try:
            cube_data, scenario_data = render_lgm_simulation_artifacts(
                generated, calibrated.pricing_market,
                run.stored_discounted_cube if run.active_csa is None else run.active_csa.default_cube,
                run.source.assembly, process=projection.model.process,
                closeout_raw_cube=None if run.active_csa is None else run.active_csa.raw_closeout_cube)
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            artifacts.append(_artifact("simulation", "simulation", "UNSUPPORTED",
                unavailable=(cube, scenario), blockers=(str(exc),), coverage_file=_COVERAGE))
        else:
            publish(cube, cube_data, configured_native=True)
            publish(scenario, scenario_data, configured_native=True)
            artifacts.append(_artifact("simulation", "simulation", "COMPLETE", (cube, scenario),
                coverage_file=_COVERAGE, factor_order=generated.factor_order,
                full_sobol_factor_order=generated.full_factor_order,
                omitted_trailing_factors=projection.omitted_factors,
                ignored_inactive_correlations=projection.ignored_inactive_correlations,
                source_sha256=dict(run.source_sha256), strict_parity_claim=False))
    else:
        artifacts.append(_artifact("simulation", "simulation", "UNSUPPORTED",
            unavailable=(cube, scenario), coverage_file=_COVERAGE,
            blockers=("Source-configured paths were used for supported trades, but incomplete "
                      "portfolio coverage prevents the configured native simulation transport.",)))

    artifacts.extend(ordinary_exercise_artifacts(
        run, raw, npv_name, cashflow_name, additional, publish))
    if calibration_name is not None:
        artifacts.append(scoped_calibration_artifact(run, raw, calibration_name, publish))
    if "curves" in active:
        # Selected-market curves are independent of whether every exercise
        # trade was supported. Reuse the assembly from the path run.
        try:
            coverage = inspect_original_curves_report(run.source.assembly)
            if coverage.request.output_file_name != curves_name:
                raise ValueError("selected curve report filename differs from configured request")
            if coverage.complete_curves_csv_available:
                curve_reports = {curves_name: render_curves_csv(coverage.report_values)}
                curve_status, curve_blockers = "COMPLETE", ()
            else:
                curve_reports = render_original_curve_diagnostics(coverage)
                curve_status = "PARTIAL" if curve_reports else "UNSUPPORTED"
                curve_blockers = coverage.blockers
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            curve_reports, curve_status, curve_blockers = {}, "UNSUPPORTED", (str(exc),)
        for name, value in curve_reports.items():
            publish(name, value, configured_native=name == curves_name)
        artifacts.append(_artifact("curves", "curves", curve_status, tuple(curve_reports),
            unavailable=() if curves_name in curve_reports else (curves_name,), blockers=curve_blockers))
    represented = {"npv", "simulation", "xva", "cashflow", "curves", "calibration"}
    for analytic in active:
        if analytic not in represented:
            artifacts.append(_artifact(analytic, analytic, "UNSUPPORTED",
                blockers=("Requested analytic is outside this observation exercise report route.",)))
    run.source.assembly.assert_sources_unchanged()
    run.csa_source.assert_unchanged()
    if run.active_csa is not None:
        assert_opening_balances_unchanged(run.active_csa.opening_balance_source)
    return reports, tuple(artifacts), tuple(active)
