"""One ordinary report publication from source-selected product partitions."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_exposure_capfloor_partition
from ingot.adapters.product_inputs.exposure_fx_forward_partition import compile_exposure_fx_forward_partition
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.adapters.product_inputs.exposure_ccs_partition import compile_exposure_ccs_partition
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import price_exposure_ccs_ordinary
from ingot.adapters.product_inputs.exposure_trade_partition import ExposureTradeKind, partition_exposure_portfolio
from ingot.adapters.report_inputs.exposure_capfloor_partition_ordinary import price_exposure_capfloor_ordinary
from ingot.adapters.report_inputs.exposure_fx_forward_partition_ordinary import price_exposure_fx_forward_ordinary
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_partition
from ingot.adapters.report_inputs.exposure_fra_reports import price_exposure_fra_overnight_ordinary_rows
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.adapters.report_inputs.original_curves import (
    inspect_original_curves_report, render_original_curve_diagnostics,
)
from ingot.reports.additional_result_serialization import render_configured_additional_results
from ingot.adapters.report_inputs.source_calibration_capture import CalibrationCapture
from ingot.adapters.report_inputs.source_cpi_calibration import publish_cpi_calibration
from ingot.adapters.report_inputs.source_equity_calibration import build_source_equity_calibration
from ingot.adapters.report_inputs.source_commodity_calibration import publish_source_commodity_calibration
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.curves import render_curves_csv


def _caps(assembly, ids):
    return price_exposure_capfloor_ordinary(assembly,compile_exposure_capfloor_partition(assembly,ids))


def _fx(assembly, ids):
    return price_exposure_fx_forward_ordinary(assembly,compile_exposure_fx_forward_partition(assembly,ids))


def _swaps(assembly, ids):
    return price_local_exposure_swaps(assembly,compile_exposure_term_swap_partition(assembly,ids))


def _ccs(assembly, ids):
    return price_exposure_ccs_ordinary(assembly,compile_exposure_ccs_partition(assembly,ids))


def _fra_on(assembly, ids):
    return price_exposure_fra_overnight_ordinary_rows(price_exposure_fra_overnight_partition(assembly,ids))


_ORDINARY_DISPATCH={
    ExposureTradeKind.CAPFLOOR:_caps,
    ExposureTradeKind.FX_FORWARD:_fx,
    ExposureTradeKind.TERM_SWAP:_swaps,
    ExposureTradeKind.CCS:_ccs,
    ExposureTradeKind.FRA:_fra_on,
    ExposureTradeKind.OVERNIGHT_SWAP:_fra_on,
    ExposureTradeKind.FIXED_SWAP:_fra_on,
}


def build_heterogeneous_ordinary_artifacts(assembly, *, equity_reports=None, calibration_capture=None):
    """Merge complete ordinary typed rows before a single shared CSV publication."""
    selection=partition_exposure_portfolio(assembly)
    equity_kinds = {ExposureTradeKind.EQUITY_FORWARD, ExposureTradeKind.EQUITY_OPTION}
    supported = set(_ORDINARY_DISPATCH) | (equity_kinds if equity_reports is not None else set())
    unsupported=selection.kinds-supported
    if unsupported:
        raise UnsupportedInputError("unsupported heterogeneous ordinary families: "+
                                    ", ".join(sorted(kind.value for kind in unsupported)))
    npv,flows,additional_results=[],[],[]
    for kind,pricer in _ORDINARY_DISPATCH.items():
        ids=selection.select(kind)
        if not ids:continue
        rows=pricer(assembly,ids)
        if {row.trade_id for row in rows.npv}!=set(ids):
            raise UnsupportedInputError("ordinary report partition differs from assigned source trade identities")
        npv.extend(rows.npv);flows.extend(rows.cashflows)
        additional_results.extend(getattr(rows,"additional_results",()))
    if equity_reports is not None:
        equity_ids = {key for key, kind in selection.ordered if kind in equity_kinds}
        if {row.trade_id for row in equity_reports.npv} != equity_ids:
            raise UnsupportedInputError("ordinary equity rows differ from the assigned source partition")
        npv.extend(equity_reports.npv)
        flows.extend(equity_reports.cashflows)
    if len(npv)!=len(selection.trade_ids) or {row.trade_id for row in npv}!=set(selection.trade_ids):
        raise UnsupportedInputError("ordinary report must price every selected trade once")
    # Native equity option expected flow and premium share a leg/cashflow
    # number; forward pricing emits no ordinary contractual row.
    forward_ids = set(selection.select(ExposureTradeKind.EQUITY_FORWARD))
    option_ids = set(selection.select(ExposureTradeKind.EQUITY_OPTION))
    keys={(row.trade_id,row.leg_no,row.cashflow_no,
           row.flow_type if row.trade_id in option_ids else None) for row in flows}
    if len(keys)!=len(flows) or {row.trade_id for row in flows}!=set(selection.trade_ids)-forward_ids:
        raise UnsupportedInputError("ordinary cashflow identities differ from complete source portfolio")
    active=assembly.report_request.active_by_name
    reports,statuses={},[]
    def add(name,analytic,content,count):
        if name in reports:
            raise UnsupportedInputError("heterogeneous report filenames collide")
        reports[name]=content
        statuses.append({"name":analytic,"analytic":analytic,"requested":True,"status":"COMPLETE",
                         "output_files":(name,),"row_count":count,"blockers":()})
    def block(name,analytic,reason):
        statuses.append({"name":name,"analytic":analytic,"requested":True,"status":"UNSUPPORTED",
                         "output_files":(),"row_count":None,"blockers":(reason,)})
    add(active["npv"].parameter("outputFileName","npv.csv"),"npv",render_ore_npv_report(
        sorted(npv,key=lambda row:row.trade_id),number_format=OreNpvNumberFormat.SOURCE_FIXED),len(npv))
    if "cashflow" in active:
        if active["cashflow"].parameter("includePastCashflows","N").strip().upper() not in {"N","FALSE","0"}:
            block("cashflow","cashflow","past source cashflows are outside the supported active-book report")
        else:
            add(active["cashflow"].parameter("outputFileName","flows.csv"),"cashflow",render_ore_cashflow_report(
                sorted(flows,key=lambda row:(row.trade_id,row.leg_no,row.cashflow_no)),
                number_format=OreCashflowNumberFormat.SOURCE_FIXED),len(flows))
    npv_config=parse_npv_report_config(assembly.entrypoint)
    if npv_config.additional_results:
        if ({result.trade_id for result in additional_results} == set(selection.trade_ids)
                and len(additional_results) == len(selection.trade_ids)):
            content=render_configured_additional_results(npv_config,additional_results)
            add("additional_results.csv","additional_results",
                content,sum(1 for _ in content.splitlines())-1)
        else:
            block("additional_results","npv",
                  "typed additional results do not cover every selected trade")
    if "curves" in active:
        try:
            coverage=inspect_original_curves_report(assembly, capture_cpi_evidence=True)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            block("curves","curves",str(exc))
        else:
            if coverage.complete_curves_csv_available:
                if calibration_capture is not None:
                    calibration_capture.curves_report_completed = True
                add(coverage.request.output_file_name,"curves",
                    render_curves_csv(coverage.report_values),len(coverage.grid))
            else:
                diagnostics=render_original_curve_diagnostics(coverage)
                for filename,content in diagnostics.items():
                    if filename in reports:
                        raise UnsupportedInputError("curve diagnostic filename collides with another report")
                    reports[filename]=content
                statuses.append({"name":"curves","analytic":"curves","requested":True,
                    "status":"PARTIAL" if diagnostics else "UNSUPPORTED",
                    "output_files":tuple(diagnostics),"row_count":len(coverage.grid),
                    "blockers":coverage.blockers})
            if coverage.request.output_todays_market_calibration:
                selected = tuple(c for c in coverage.columns if c.role == "inflation"
                                 and c.reference.split("/")[1:2] == [c.name])
                scoped_reports, scoped_status = publish_cpi_calibration(
                    requested_references=tuple(c.reference for c in selected),
                    objects=coverage.inflation_calibrations,
                    source_blockers={c.reference: c.blocker for c in selected if c.blocker},
                    source_hashes=coverage.source_hashes,
                    precision=coverage.request.todays_market_calibration_precision,
                    capture=calibration_capture,
                )
                if set(scoped_reports) & set(reports):
                    raise UnsupportedInputError("CPI calibration output filename collides with another report")
                reports.update(scoped_reports)
                statuses.extend(scoped_status)
                if equity_reports is None:
                    equity_calibration, equity_status = build_source_equity_calibration(
                        assembly, precision=coverage.request.todays_market_calibration_precision,
                        capture=calibration_capture,
                    )
                    if set(equity_calibration) & set(reports):
                        raise UnsupportedInputError("equity calibration output filename collides with another report")
                    reports.update(equity_calibration)
                    statuses.extend(equity_status)
                commodity_reports, commodity_status = publish_source_commodity_calibration(
                    assembly, precision=coverage.request.todays_market_calibration_precision,
                    capture=calibration_capture)
                if set(commodity_reports) & set(reports):
                    raise UnsupportedInputError("commodity calibration output filename collides with another report")
                reports.update(commodity_reports)
                statuses.extend(commodity_status)
    for analytic in sorted(set(active)-{"npv","cashflow","curves","simulation","xva",
                                      "xvaSensitivity"}):
        block(analytic,analytic,"heterogeneous report analytic is outside scope")
    assembly.assert_sources_unchanged()
    return reports,tuple(statuses),tuple(active)


def build_heterogeneous_cli_bundle(source, lane, bundle, *, xva_sensitivity_base=False):
    """Use one source market and attach measured companions to the prepared CLI bundle."""
    from ingot.adapters.report_inputs.source_calibration_publication import attach_source_calibration_reports
    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import build_original_exposure_linear_lgm_xva
    from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts
    run=build_original_exposure_linear_lgm_xva(
        source, allow_sensitivity_base=xva_sensitivity_base)
    assembly=run.source.assembly
    capture = (CalibrationCapture() if assembly.curves_request is not None
               and assembly.curves_request.output_todays_market_calibration else None)
    ordinary,artifacts,active=build_heterogeneous_ordinary_artifacts(assembly, calibration_capture=capture)
    computed,path_artifacts=build_linear_cli_path_artifacts(source,run=run)
    sensitivity_reports, sensitivity_artifacts = {}, ()
    sensitivity_error = None
    if xva_sensitivity_base:
        from ingot.adapters.report_inputs.xva_sensitivity_cli import (
            build_classic_xva_sensitivity_cli_reports,
        )
        try:
            sensitivity_reports, sensitivity_artifacts = build_classic_xva_sensitivity_cli_reports(
                source, calibrated_source=run.source, base_xva=run)
        except UnsupportedInputError as exc:
            sensitivity_error = str(exc)
            sensitivity_artifacts = ({
                "name": "classic_xva_sensitivity", "analytic": "xvaSensitivity",
                "requested": True, "status": "UNSUPPORTED", "output_files": (),
                "row_count": None, "blockers": (sensitivity_error,),
            },)
    xva_sensitivity_active = "xvaSensitivity" in assembly.report_request.active_by_name
    xva_active = "xva" in assembly.report_request.active_by_name
    if sensitivity_error and not xva_active:
        # A standalone sensitivity request must not leak its unshifted XVA
        # support reports when its requested classic stack is unsupported.
        excluded = {filename for item in path_artifacts
                    if item["name"] == "static_credit_and_exposure"
                    for filename in item.get("output_files", ())}
        computed = {name: content for name, content in computed.items() if name not in excluded}
        path_artifacts = tuple(item for item in path_artifacts
                               if item["name"] != "static_credit_and_exposure")
    if xva_sensitivity_active and xva_active:
        computed, path_artifacts = _rename_classic_xva_family(
            computed, path_artifacts, "XVA_",
            {"static_credit_and_exposure", "active_csa_native_xva"})
        sensitivity_reports, sensitivity_artifacts = _rename_classic_xva_family(
            sensitivity_reports, sensitivity_artifacts, "XVA_SENSITIVITY_",
            {"xva_sensitivity_state_stacks"})
    computed, path_artifacts = _validate_report_ownership(
        ordinary, artifacts, computed, path_artifacts,
        sensitivity_reports, sensitivity_artifacts,
        allow_standalone_stack_replacements=(xva_sensitivity_active and not xva_active))
    assembly.assert_sources_unchanged()
    reports = {**ordinary, **computed, **sensitivity_reports}
    statuses = (*artifacts, *path_artifacts, *sensitivity_artifacts)
    scope = ("active CSA CVA diagnostic"
             if any(row["name"] == "active_csa_native_xva" for row in statuses) else
             "source-selected linear portfolio on shared paths and static credit")
    result = bundle(lane, source, active, reports,
                    all(row["status"] == "COMPLETE" for row in statuses if row["requested"]), scope, statuses)
    return attach_source_calibration_reports(result, volatility_assembly=assembly, calibration_capture=capture)


def _rename_classic_xva_family(reports, artifacts, prefix, owners):
    """Rename only semantic XVA state reports, preserving configured destinations."""
    mapping = {}
    for artifact in artifacts:
        if artifact.get("name") not in owners:
            continue
        for filename in artifact.get("output_files", ()):
            if filename in reports and (filename == "xva.csv" or filename.startswith(
                    ("exposure_trade_", "exposure_nettingset_"))):
                mapping[filename] = f"{prefix}{filename[:-4]}_0.csv"
    renamed = {mapping.get(filename, filename): content for filename, content in reports.items()}
    updated_artifacts = tuple(
        {**artifact,
         "output_files": tuple(mapping.get(filename, filename)
                               for filename in artifact.get("output_files", ()))}
        for artifact in artifacts
    )
    return renamed, updated_artifacts


def _validate_report_ownership(ordinary, ordinary_artifacts, computed, path_artifacts,
                               sensitivity, sensitivity_artifacts, *,
                               allow_standalone_stack_replacements):
    groups = {
        "ordinary": (ordinary, ordinary_artifacts),
        "path": (computed, path_artifacts),
        "sensitivity": (sensitivity, sensitivity_artifacts),
    }
    owners = {}
    for group, (reports, artifacts) in groups.items():
        artifact_destinations = {}
        for item in artifacts:
            for filename in item.get("output_files", ()):
                artifact_destinations.setdefault(filename, []).append(item["name"])
        for filename in reports:
            if filename not in artifact_destinations:
                raise UnsupportedInputError(
                    f"computed report {filename!r} has no analytic output owner")
        for filename, names in artifact_destinations.items():
            owners.setdefault(filename, []).extend(
                (group, name) for name in dict.fromkeys(names))

    spellings_by_filesystem_name = {}
    for filename, entries in owners.items():
        spellings_by_filesystem_name.setdefault(filename.casefold(), []).append(
            (filename, entries))
    for spellings in spellings_by_filesystem_name.values():
        filenames = {filename for filename, _entries in spellings}
        if len(filenames) > 1:
            entries = [entry for _filename, owned in spellings for entry in owned]
            owners_text = ", ".join(f"{group}:{name}" for group, name in entries)
            raise UnsupportedInputError(
                "computed report filenames collide on a case-insensitive filesystem: "
                f"{', '.join(sorted(filenames))} (owners: {owners_text})")

    replacements = set()
    for filename, entries in owners.items():
        if len(entries) == 1:
            continue
        path_owners = [name for group, name in entries if group == "path"]
        sensitivity_owners = [name for group, name in entries if group == "sensitivity"]
        standalone_replacement = (
            allow_standalone_stack_replacements
            and {group for group, _ in entries} == {"path", "sensitivity"}
            and path_owners == ["static_credit_and_exposure"]
            and sensitivity_owners == ["xva_sensitivity_state_stacks"]
            and (filename == "xva.csv" or filename.startswith(
                ("exposure_trade_", "exposure_nettingset_")))
        )
        if standalone_replacement:
            replacements.add(filename)
            continue
        owners_text = ", ".join(f"{group}:{name}" for group, name in entries)
        raise UnsupportedInputError(
            f"computed report filename {filename!r} has multiple owners: {owners_text}")

    if replacements:
        computed = {name: content for name, content in computed.items()
                    if name not in replacements}
        path_artifacts = tuple(
            {**item, "output_files": tuple(name for name in item.get("output_files", ())
                                           if name not in replacements)}
            for item in path_artifacts)
    return computed, path_artifacts
