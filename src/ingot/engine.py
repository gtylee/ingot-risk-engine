"""Orchestration boundary for one supported ORE-compatible request.

The engine owns layer ordering and report publication, not numerical
conventions. It completes validation and valuation before asking the report
layer to expose generated files.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from ingot.reports.ore_cashflow import OreCashflowReportRow

from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.ore_setup_overrides import (
    reject_unowned_output_format,
    reject_unsupported_setup_overrides,
    write_setup_formatted_reports,
)
from ingot.adapters.ore_cli_publication import (
    _entrypoint_working_directory,
    report_output_directory,
)
from ingot.adapters.ordered_source_integrity import (
    _snapshot_ordered_list_sources,
    _validate_ordered_list_sources,
)
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.capfloor import CapFloorMarket, price_capfloor, build_optionlet_market
from ingot.domain import Swap, CapFloorTrade, FXForward, PricingResult, TradeValuation
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.market import (compile_capfloor_contracts, compile_cashflow_specs,
                           evaluate_cashflows,
                           CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD)
from ingot.pricing import price
from ingot.reports.ore_request import OreReportRequest

if TYPE_CHECKING:
    from ingot.adapters.minimal_setup_request import MinimalSetupRequest
    from ingot.adapters.ordinary_calendar_dispatch import OrdinaryCalendarInput


class EngineCapabilityStatus(StrEnum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    RESOLVED = "RESOLVED"
    INVALID_SUPPORTED = "INVALID_SUPPORTED"


@dataclass(frozen=True, slots=True)
class EngineCapabilityDispatch:
    """One capability decision with a shared parsed report request."""

    capability: str
    status: EngineCapabilityStatus
    request: MinimalSetupRequest | None = None
    error: str | None = None
    prepared_result: object | None = None
    report_request: OreReportRequest | None = None


def publish_resolved_report_route(dispatch: EngineCapabilityDispatch, output_dir: Path):
    """Keep report publication behind the CLI adapter boundary."""
    from ingot.adapters.ore_cli_publication import publish_resolved_report_route as publish

    return publish(dispatch, output_dir)


def dispatch_ore_capability(
    ore_xml: Path, *, working_directory: Path | None = None,
    scenario_backend: str = "numpy", root: ET.Element | None = None,
) -> EngineCapabilityDispatch:
    """Resolve source-bounded engine capabilities before generic ORE parsing.

    ``NOT_APPLICABLE`` means generic routing should continue. A recognized
    capability with invalid parameters returns ``INVALID_SUPPORTED`` and must
    fail closed instead of falling through to another engine path.
    """
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    allow_curve_override = _allow_ordinary_swap_curve_override(Path(ore_xml), root)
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
        capability = select_original_cli_capability(Path(ore_xml))
        if scenario_backend != "torch-cpu" or capability != "exposure_ccs_original":
            return EngineCapabilityDispatch("scenario_backend", EngineCapabilityStatus.INVALID_SUPPORTED,
                error="CPU Torch scenario backend currently supports only configured CCS-containing swap portfolios with inactive CSA")
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        report_request = read_ore_report_request(ET.parse(Path(ore_xml)).getroot())
        prepared = build_original_cli_reports(Path(ore_xml), capability, scenario_backend=scenario_backend)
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
    base = _entrypoint_working_directory(ore_xml, working_directory)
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
    if not double_cubes and discount_ratio_profile_matches(Path(ore_xml)):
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
    conversion_report = prepare_supported_conversion_report(Path(ore_xml), root)
    if conversion_report is not None:
        if conversion_report.error is not None:
            return EngineCapabilityDispatch(conversion_report.invalid_capability,
                EngineCapabilityStatus.INVALID_SUPPORTED, error=conversion_report.error)
        return EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=conversion_report.prepared_result,
            report_request=conversion_report.report_request)
    original_capability = select_original_cli_capability(Path(ore_xml), root=root)
    if double_cubes and original_capability != "exposure_linear_lgm_original":
        return EngineCapabilityDispatch("xva_cube_precision", EngineCapabilityStatus.INVALID_SUPPORTED,
            error="useDoublePrecisionCubes is supported only by the ordinary linear LGM XVA route")
    if original_capability is not None:
        from ingot.adapters.report_inputs.ore_request import read_ore_report_request

        if root is None:
            root = ET.parse(Path(ore_xml)).getroot()
        report_request = read_ore_report_request(root)
        prepared = build_original_cli_reports(Path(ore_xml), original_capability,
                                              root=root, report_request=report_request)
        return EngineCapabilityDispatch(
            "original_cli_reports", EngineCapabilityStatus.RESOLVED,
            prepared_result=prepared, report_request=report_request)
    return EngineCapabilityDispatch(capability, EngineCapabilityStatus.NOT_APPLICABLE)



def run(ore_xml: Path, *, scenario_backend: str = "numpy"):
    """Parse, compile, price and report one request.

    Source-bounded ordinary routes are dispatched before generic ORE parsing.
    Parsing/compilation/pricing complete before any report is written, so an
    unsupported or invalid request cannot leave misleading partial outputs.
    Linear cashflows and cap/floor optionlets share the built market but use
    separate typed valuation paths before they are combined into one result.
    """
    listed_sources = _snapshot_ordered_list_sources(Path(ore_xml))
    dispatch = (dispatch_ore_capability(Path(ore_xml)) if scenario_backend == "numpy" else
                dispatch_ore_capability(Path(ore_xml), scenario_backend=scenario_backend))
    _validate_ordered_list_sources(listed_sources)
    if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
        raise ValueError(dispatch.error or "invalid supported ORE request")
    if dispatch.status is EngineCapabilityStatus.RESOLVED:
        reject_unsupported_setup_overrides(ET.parse(Path(ore_xml)).getroot())
        reject_unowned_output_format(ET.parse(Path(ore_xml)).getroot(), dispatch.capability)
        if dispatch.capability in {"curvebuilding_discount_ratio", "original_cli_reports"}:
            _validate_ordered_list_sources(listed_sources)
            return publish_resolved_report_route(dispatch, report_output_directory(Path(ore_xml)))
        from ingot.adapters.minimal_setup_original_cli import run_original_minimal_setup_cli

        return run_original_minimal_setup_cli(Path(ore_xml), request=dispatch.request)

    return run_ordinary_pricing(ore_xml)


def run_ordinary_pricing(ore_xml: Path, *, root: ET.Element | None = None,
                        publish_reports: bool = True,
                        report_only_cashflows_out: list[OreCashflowReportRow] | None = None):
    """Run generic pricing."""
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract
    if requires_fixing_aware_swap_contract(Path(ore_xml), root=root):
        reject_unsupported_setup_overrides(root)
        from ingot.adapters.ore_swap_pricing import price_configured_eur_swaps
        result = price_configured_eur_swaps(Path(ore_xml))
        result.validate_sources_current()
        if publish_reports:
            write_setup_formatted_reports(result, result.request.output_dir,
                                          result.request.reports, root=root)
        return result
    if _allow_ordinary_swap_curve_override(Path(ore_xml), root):
        reject_unsupported_setup_overrides(root, allow_curve_config_override=True)
    else:
        reject_unsupported_setup_overrides(root)
    from ingot.adapters.ordinary_calendar_dispatch import bind_ordinary_calendar

    calendar = bind_ordinary_calendar(Path(ore_xml), root)
    staged_rows = ({} if report_only_cashflows_out is None else
                   {"report_only_cashflows_out": report_only_cashflows_out})
    if calendar is None:
        return _run_generic_resolved_calendar(
            ore_xml, root, None, publish_reports=publish_reports,
            **staged_rows)
    with calendar.scope():
        return _run_generic_resolved_calendar(
            ore_xml, root, calendar, publish_reports=publish_reports,
            **staged_rows)


def _allow_ordinary_swap_curve_override(ore_xml: Path, root: ET.Element) -> bool:
    """Admit only the proven one-swap deterministic pricing override route."""
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = [node.text or "" for node in setup.findall("./Parameter[@name='curveConfigOverride']")]
    if not values:
        return False
    if len(values) != 1 or not values[0].strip():
        return False
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.adapters.ore_input import resolve_pricing_request
    try:
        report = read_ore_report_request(root)
        if set(report.active_by_name) != {"npv", "cashflow"}:
            return False
        request, _ = resolve_pricing_request(ore_xml, root=root)
    except (OSError, ValueError, ET.ParseError):
        return False
    return (len(request.portfolio) == 1 and isinstance(request.portfolio[0], Swap)
            and request.portfolio_sources is None
            and request.market_data_sources is None
            and request.fixing_data_sources is None)


def _run_generic_resolved_calendar(ore_xml: Path, root: ET.Element,
                                   calendar: OrdinaryCalendarInput | None, *,
                                   publish_reports: bool = True,
                                   report_only_cashflows_out: list[OreCashflowReportRow] | None = None) -> PricingResult:
    request, roles = resolve_pricing_request(
        Path(ore_xml), root=root, allow_single_fixed=True, allow_past_cashflows=True)
    request.validate_sources_current()
    if request.include_past_cashflows:
        if (not request.portfolio or any(not isinstance(trade, Swap) for trade in request.portfolio)
                or any(leg.currency != request.context.base_currency
                       for trade in request.portfolio for leg in trade.legs)):
            raise UnsupportedInputError(
                "includePastCashflows=Y is supported only for base-currency ordinary swap portfolios")
    if calendar is not None:
        if any((holidays or business) for _, holidays, business in calendar.adjustments) and any(
                not isinstance(trade, Swap) for trade in request.portfolio):
            raise UnsupportedInputError("ordinary calendarAdjustment is supported only for swap portfolios")
        request = replace(request, source_files={**request.source_files, "calendarAdjustment": calendar.source.path})
    from ingot.adapters.market_inputs.ore_physical_fx_market import build_eur_usd_physical_market

    single_fixed_ids = {trade.trade_id for trade in request.portfolio
                        if isinstance(trade, Swap) and len(trade.legs) == 1}
    built_market = build_eur_usd_physical_market(request)
    if built_market is None and single_fixed_ids and any(
            isinstance(trade, FXForward) for trade in request.portfolio):
        raise UnsupportedInputError("mixed single-fixed-leg pricing requires the selected USD-IN-EUR physical market")
    snapshot = None
    if built_market is None:
        # Ordinary pricing follows ORE's FxTriangulation convention: selected
        # direct spot data wins, with the reverse raw pair used only when the
        # direct source is absent. Risk/sensitivity routes keep the strict
        # source-orientation policy unless they opt in independently.
        snapshot = load_market_snapshot(
            request, pricing_role=roles["pricing"], allow_inverse_fx_spots=True)
        built_market = build_source_bound_market(
            request, snapshot, allow_inverse_fx_spots=True)
    specs = compile_cashflow_specs(request, index_overrides=built_market.index_overrides)
    # Select live payments after compiling actual schedules (preserving
    # contractual numbering) but before requiring fixings or discounting.
    live_specs = tuple(spec for spec in specs if request.context.includes_swap_payment(spec.pay_date))
    # Native removes matured swaps from the portfolio, not just their flows.
    # The compiled payment dates already include conventions and calendars.
    matured_ids = {spec.trade_id for spec in specs}
    matured_ids.difference_update(spec.trade_id for spec in live_specs)
    if matured_ids:
        request = replace(request, portfolio=tuple(
            trade for trade in request.portfolio if trade.trade_id not in matured_ids))
    flows = evaluate_cashflows(request, live_specs, built_market)
    linear_trades = tuple(t for t in request.portfolio if not isinstance(t, CapFloorTrade))
    linear_result = price(request.context, linear_trades, flows, built_market)

    capfloor_trades = tuple(t for t in request.portfolio if isinstance(t, CapFloorTrade))
    capfloor_values = ()
    if capfloor_trades:
        assert snapshot is not None
        calibration_specs = capfloor_calibration_specs(request)
        surfaces = {}
        provenance = {}
        for index, spec in calibration_specs.items():
            market = build_optionlet_market(snapshot, built_market, spec)
            surfaces.update(market.surfaces)
            provenance.update(market.provenance)
        capfloor_market = CapFloorMarket(surfaces, provenance)
        contracts = compile_capfloor_contracts(
            request.context, capfloor_trades, index_overrides=snapshot.index_overrides)
        capfloor_values = tuple(price_capfloor(request.context, contract, built_market, capfloor_market,
                                                source_coupon_mode=request.use_at_par_coupons_trades)
                                for contract in contracts)

    npvs = dict(linear_result.npvs)
    valuations = list(linear_result.valuations)
    for trade, value in zip(capfloor_trades, capfloor_values):
        npvs[trade.trade_id] = value.npv_base
        contract = next(c for c in contracts if c.trade_id == trade.trade_id)
        valuations.append(TradeValuation(
            trade.trade_id, value.npv_local, value.currency, value.npv_base,
            trade.notional, trade.currency, trade.notional * value.fx_to_base,
            max(row.pay_date for row in contract.optionlets),
        ))
    result = PricingResult(request.context, request.portfolio, linear_result.cashflows,
                           npvs, tuple(valuations), tuple(capfloor_values),
                           linear_result.fx_swap_legs, linear_result.fx_swap_cashflows)
    if calendar is not None:
        calendar.assert_sources_unchanged()
    request.validate_sources_current()
    report_only_rows = ()
    if request.include_past_cashflows:
        from ingot.adapters.report_inputs.ordinary_past_cashflows import (
            build_paid_swap_cashflow_report_rows,
        )
        # ``specs`` came from the original portfolio, before the native-style
        # matured-trade pruning above. Past cashflow reports use the same
        # surviving trade selection as the pricing analytic; matured trades
        # are not reintroduced by the historical report view.
        selected_trade_ids = {trade.trade_id for trade in request.portfolio}
        report_specs = tuple(spec for spec in specs if spec.trade_id in selected_trade_ids)
        report_only_rows = build_paid_swap_cashflow_report_rows(request, report_specs, built_market)
    if report_only_cashflows_out is not None:
        report_only_cashflows_out.extend(report_only_rows)
    if publish_reports:
        write_setup_formatted_reports(result, request.output_dir, request.reports,
                                      root=root, report_only_cashflows=report_only_rows)
    return result
