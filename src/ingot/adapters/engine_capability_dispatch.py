"""Resolve ORE capability and source-adapter dispatch for one run."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.curve_config_override_route import allow_supported_curve_config_override
from ingot.adapters.engine_capability_types import EngineCapabilityDispatch, EngineCapabilityStatus
from ingot.adapters.ore_cli_output_path import _entrypoint_working_directory
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_setup_overrides import reject_unsupported_setup_overrides


def dispatch_ore_capability(
    ore_xml: Path, *, working_directory: Path | None = None,
    scenario_backend: str = "numpy", root: ET.Element | None = None,
    paths: OreRunPaths | None = None,
) -> EngineCapabilityDispatch:
    """Resolve source-bounded engine capabilities before generic ORE parsing.

    ``NOT_APPLICABLE`` means generic routing should continue. A recognized
    capability with invalid parameters returns ``INVALID_SUPPORTED`` and must
    fail closed instead of falling through to another engine path.
    """
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    from ingot.adapters.ore_xml import validate_selected_sensitivity_switches
    from ingot.reports.ore_request import OreReportRequestError

    try:
        validate_selected_sensitivity_switches(root)
    except OreReportRequestError as exc:
        return EngineCapabilityDispatch("market_risk_sensitivity", EngineCapabilityStatus.INVALID_SUPPORTED,
                                        error=str(exc))
    path_options = {"paths": paths} if paths is not None else {}
    allow_curve_override = allow_supported_curve_config_override(Path(ore_xml), root, **path_options)
    reject_unsupported_setup_overrides(
        root, allow_curve_config_override=allow_curve_override)
    from ingot.adapters.report_inputs.exposure_linear_xva_controls import requests_double_precision_xva

    try:
        double_cubes = requests_double_precision_xva(ore_xml)
    except ValueError as exc:
        return EngineCapabilityDispatch("xva_cube_precision", EngineCapabilityStatus.INVALID_SUPPORTED,
                                        error=str(exc))
    if double_cubes and scenario_backend != "numpy":
        return EngineCapabilityDispatch("xva_cube_precision", EngineCapabilityStatus.INVALID_SUPPORTED,
            error="useDoublePrecisionCubes is supported only by the ordinary NumPy linear LGM XVA route")
    from ingot.adapters.original_cli_source import has_multiple_portfolio_files
    from ingot.adapters.market_data_file_list import has_multiple_market_data_files
    from ingot.adapters.fixing_data_file_list import has_multiple_fixing_data_files
    entry = Path(ore_xml)
    if root is None:
        root = ET.parse(entry).getroot()
    if (has_multiple_portfolio_files(entry, root) or has_multiple_market_data_files(entry, root)
            or has_multiple_fixing_data_files(entry, root)):
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        requested = set(read_ore_report_request(root).active_by_name)
        if not requested.issubset({"npv", "cashflow"}):
            return EngineCapabilityDispatch(
                "ordered_portfolio_files", EngineCapabilityStatus.INVALID_SUPPORTED,
                error="ordered multi-file portfolio, market-data and fixing lists currently support ordinary NPV and cashflow reports only")
    if scenario_backend != "numpy":
        # Opt-in route is capability-guarded before preparing any reports.
        # Ordinary NumPy routing is unchanged, including legacy diagnostics.
        from ingot.adapters.original_cli_reports import build_original_cli_reports, select_original_cli_capability
        capability = select_original_cli_capability(Path(ore_xml), root=root, **path_options)
        if scenario_backend != "torch-cpu" or capability != "exposure_ccs_original":
            return EngineCapabilityDispatch("scenario_backend", EngineCapabilityStatus.INVALID_SUPPORTED,
                error="CPU Torch scenario backend currently supports only configured CCS-containing swap portfolios with inactive CSA")
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        report_request = read_ore_report_request(ET.parse(Path(ore_xml)).getroot())
        prepared = build_original_cli_reports(Path(ore_xml), capability, scenario_backend=scenario_backend,
                                              **path_options)
        if not prepared.complete:
            blockers = tuple(reason for item in prepared.artifacts for reason in item.get("blockers", ())
                             if item.get("requested"))
            return EngineCapabilityDispatch("scenario_backend", EngineCapabilityStatus.INVALID_SUPPORTED,
                error=prepared.error or "; ".join(blockers) or prepared.diagnostic)
        return EngineCapabilityDispatch("original_cli_reports", EngineCapabilityStatus.RESOLVED,
                                        prepared_result=prepared, report_request=report_request)
    from ingot.adapters.minimal_setup_profile import minimal_setup_profile_matches
    from ingot.adapters.minimal_setup_request import (
        MinimalSetupRequest, resolve_minimal_setup_request,
    )
    from ingot.adapters.minimal_setup_request_files import UnsupportedMinimalSetupRequest

    capability = "minimal_setup_joint_eur_gbp_diagnostic"
    base = paths.launch_dir if paths is not None else _entrypoint_working_directory(ore_xml, working_directory)
    if not double_cubes and minimal_setup_profile_matches(ore_xml, working_directory=base):
        try:
            request: MinimalSetupRequest = resolve_minimal_setup_request(
                ore_xml, working_directory=base)
        except (UnsupportedMinimalSetupRequest, OSError, ValueError) as exc:
            return EngineCapabilityDispatch(
                capability, EngineCapabilityStatus.INVALID_SUPPORTED, error=str(exc))
        return EngineCapabilityDispatch(
            capability, EngineCapabilityStatus.RESOLVED, request=request)

    # This capability is selected from active curves analytics and the
    # referenced ORE curve recipe, never from an example name or source digest.
    from ingot.adapters.discount_ratio_profile import (
        discount_ratio_analytics_error, discount_ratio_profile_matches,
    )
    ratio_capability = "curvebuilding_discount_ratio"
    if not double_cubes and discount_ratio_profile_matches(Path(ore_xml), **path_options):
        if paths is not None and paths.source_layout_differs:
            return EngineCapabilityDispatch(
                ratio_capability, EngineCapabilityStatus.INVALID_SUPPORTED,
                error="DiscountRatio route does not yet support split ORE directories")
        analytics_error = discount_ratio_analytics_error(Path(ore_xml))
        if analytics_error:
            return EngineCapabilityDispatch(
                ratio_capability, EngineCapabilityStatus.INVALID_SUPPORTED,
                error=analytics_error)
        try:
            from ingot.adapters.report_inputs.curvebuilding_discountratio import (
                build_curvebuilding_discountratio_example,
            )
            prepared = build_curvebuilding_discountratio_example(Path(ore_xml))
        except Exception as exc:
            return EngineCapabilityDispatch(
                ratio_capability, EngineCapabilityStatus.INVALID_SUPPORTED, error=str(exc))
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        return EngineCapabilityDispatch(
            ratio_capability, EngineCapabilityStatus.RESOLVED, prepared_result=prepared,
            report_request=read_ore_report_request(ET.parse(Path(ore_xml)).getroot()))

    from ingot.adapters.original_cli_reports import (
        build_original_cli_reports, select_original_cli_capability,
    )
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    from ingot.adapters.report_inputs.conversion_report_dispatch import prepare_supported_conversion_report
    if paths is not None and paths.source_layout_differs:
        from ingot.adapters.original_cli_source import _active_analytics

        if {"parStressConversion", "zeroToParShift"} & set(_active_analytics(root)):
            return EngineCapabilityDispatch(
                "conversion", EngineCapabilityStatus.INVALID_SUPPORTED,
                error="conversion report route does not yet support split ORE directories")
    conversion_report = prepare_supported_conversion_report(Path(ore_xml), root)
    if conversion_report is not None:
        if conversion_report.error is not None:
            return EngineCapabilityDispatch(conversion_report.invalid_capability,
                EngineCapabilityStatus.INVALID_SUPPORTED, error=conversion_report.error)
        return EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=conversion_report.prepared_result,
            report_request=conversion_report.report_request)
    original_capability = select_original_cli_capability(Path(ore_xml), root=root, **path_options)
    if double_cubes and original_capability != "exposure_linear_lgm_original":
        return EngineCapabilityDispatch("xva_cube_precision", EngineCapabilityStatus.INVALID_SUPPORTED,
            error="useDoublePrecisionCubes is supported only by the ordinary linear LGM XVA route")
    if original_capability is not None:
        from ingot.adapters.report_inputs.ore_request import (
            read_ore_report_request, validate_original_deterministic_report_controls,
        )

        if root is None:
            root = ET.parse(Path(ore_xml)).getroot()
        report_request = read_ore_report_request(root)
        try:
            validate_original_deterministic_report_controls(report_request, original_capability)
        except OreReportRequestError as exc:
            return EngineCapabilityDispatch(original_capability, EngineCapabilityStatus.INVALID_SUPPORTED,
                                            error=str(exc))
        if (original_capability.startswith("exposure_") or original_capability == "equity_mixed_xva") and (
                {"xva", "xvaSensitivity"} & report_request.active_by_name.keys()):
            # A missing/unsafe selected CSA is a source failure, not an
            # optional report blocker. Preserve the previous generation.
            from ingot.adapters.ore_csa_source import bind_ore_csa_source

            xva = report_request.by_name.get("xva")
            try:
                bind_ore_csa_source(Path(ore_xml), root,
                                    xva.parameter("csaFile") if xva else None, paths=paths)
            except ValueError as exc:
                return EngineCapabilityDispatch(original_capability, EngineCapabilityStatus.INVALID_SUPPORTED,
                                                error=str(exc))

        prepared = build_original_cli_reports(Path(ore_xml), original_capability,
                                              root=root, report_request=report_request, **path_options)
        if original_capability == "zero_coupon_cpi_deterministic" and not prepared.complete:
            return EngineCapabilityDispatch(original_capability, EngineCapabilityStatus.INVALID_SUPPORTED,
                                            error=prepared.error or prepared.diagnostic)
        return EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=prepared, report_request=report_request)
    return EngineCapabilityDispatch(capability, EngineCapabilityStatus.NOT_APPLICABLE)
