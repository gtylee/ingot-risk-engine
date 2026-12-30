"""Orchestration boundary for one supported ORE-compatible request.

The engine owns layer ordering and report publication, not numerical
conventions. It completes validation and valuation before asking the report
layer to expose generated files.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
if TYPE_CHECKING:
    from ingot.reports.ore_cashflow import OreCashflowReportRow

from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.curve_config_override_route import allow_supported_curve_config_override
from ingot.adapters.engine_capability_dispatch import dispatch_ore_capability
from ingot.adapters.engine_capability_types import EngineCapabilityDispatch, EngineCapabilityStatus
from ingot.adapters.ore_setup_overrides import (
    reject_unowned_output_format,
    reject_unsupported_setup_overrides,
    write_setup_formatted_reports,
)
from ingot.adapters.ore_cli_output_path import report_output_directory
from ingot.adapters.ordered_source_integrity import (
    _snapshot_ordered_list_sources,
    _validate_ordered_list_sources,
)
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.capfloor import CapFloorMarket, price_capfloor, build_optionlet_market
from ingot.domain import Swap, CapFloorTrade, EvaluatedFXForward, FXForward, PricingResult, TradeValuation
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.market import (compile_capfloor_contracts, compile_cashflow_specs,
                           evaluate_cashflows,
                           CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD)
from ingot.pricing import price

if TYPE_CHECKING:
    from ingot.adapters.ordinary_calendar_dispatch import OrdinaryCalendarInput


def publish_resolved_report_route(dispatch: EngineCapabilityDispatch, output_dir: Path):
    """Keep report publication behind the CLI adapter boundary."""
    from ingot.adapters.ore_cli_publication import publish_resolved_report_route as publish

    return publish(dispatch, output_dir)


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
        root = ET.parse(Path(ore_xml)).getroot()
        reject_unsupported_setup_overrides(
            root, allow_curve_config_override=allow_supported_curve_config_override(
                Path(ore_xml), root))
        reject_unowned_output_format(ET.parse(Path(ore_xml)).getroot(), dispatch.capability)
        if dispatch.capability in {"curvebuilding_discount_ratio", "original_cli_reports"}:
            _validate_ordered_list_sources(listed_sources)
            return publish_resolved_report_route(dispatch, report_output_directory(Path(ore_xml)))
        from ingot.adapters.minimal_setup_original_cli import run_original_minimal_setup_cli

        return run_original_minimal_setup_cli(Path(ore_xml), request=dispatch.request)

    return run_ordinary_pricing(ore_xml)


def run_ordinary_pricing(ore_xml: Path, *, root: ET.Element | None = None,
                        paths: OreRunPaths | None = None,
                        publish_reports: bool = True,
                        report_only_cashflows_out: list[OreCashflowReportRow] | None = None):
    """Run generic pricing."""
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract
    path_options = {"paths": paths} if paths is not None else {}
    if requires_fixing_aware_swap_contract(Path(ore_xml), root=root, **path_options):
        reject_unsupported_setup_overrides(root)
        from ingot.adapters.ore_swap_pricing import price_configured_eur_swaps
        result = price_configured_eur_swaps(Path(ore_xml), **path_options)
        result.validate_sources_current()
        if publish_reports:
            write_setup_formatted_reports(result, result.request.output_dir,
                                          result.request.reports, root=root)
        return result
    if allow_supported_curve_config_override(Path(ore_xml), root, **path_options):
        reject_unsupported_setup_overrides(root, allow_curve_config_override=True)
    else:
        reject_unsupported_setup_overrides(root)
    from ingot.adapters.ordinary_calendar_dispatch import bind_ordinary_calendar

    calendar = bind_ordinary_calendar(Path(ore_xml), root, **path_options)
    staged_rows = ({} if report_only_cashflows_out is None else
                   {"report_only_cashflows_out": report_only_cashflows_out})
    if calendar is None:
        return _run_generic_resolved_calendar(
            ore_xml, root, None, publish_reports=publish_reports,
            **path_options, **staged_rows)
    with calendar.scope():
        return _run_generic_resolved_calendar(
            ore_xml, root, calendar, publish_reports=publish_reports,
            **path_options, **staged_rows)


def _run_generic_resolved_calendar(ore_xml: Path, root: ET.Element,
                                   calendar: OrdinaryCalendarInput | None, *,
                                   paths: OreRunPaths | None = None,
                                   publish_reports: bool = True,
                                   report_only_cashflows_out: list[OreCashflowReportRow] | None = None) -> PricingResult:
    request, roles = resolve_pricing_request(
        Path(ore_xml), root=root, paths=paths, allow_single_fixed=True, allow_past_cashflows=True,
        allow_mixed_fx_cashflows=True)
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
    from ingot.adapters.market_inputs.ore_physical_fx_market import build_ordinary_fx_market

    built_market = build_ordinary_fx_market(request)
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
    physical_ids = {t.trade_id for t in linear_trades
                    if isinstance(t, FXForward) and t.settlement == "Physical"}
    result = PricingResult(request.context, request.portfolio, linear_result.cashflows,
                           npvs, tuple(valuations), tuple(capfloor_values),
                           linear_result.fx_swap_legs, linear_result.fx_swap_cashflows,
                           tuple(f for f in flows if isinstance(f, EvaluatedFXForward)
                                 and f.trade_id in physical_ids)
                           if "cashflow" in request.reports else ())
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
