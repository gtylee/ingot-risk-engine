"""Resolve raw ORE run settings and market references into a typed request."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET

from ingot.domain import CapFloorTrade, FXForward, FXSwap, RunRequest, Swap, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole
from .ore_run_validation import (UnsupportedRunConfiguration,
                                 resolve_ordinary_swap_payment_policy,
                                 validate_pricing_engines, validate_run_configuration)
from .ore_fixing_selection import fixing_cutoff_from_setup, select_bound_fixing_sources
from .ore_ibor_fallback_guard import validate_ore_ibor_fallback_selection
from .ore_fx_conventions import resolve_fx_trade_conventions, resolve_fx_trade_settlements
from .ore_trade_input import (_parse_portfolio, _parse_portfolio_document,
                              _use_at_par_coupons_trades, _use_at_par_coupons_curves)
from .product_inputs.ore_fx_forward import is_eur_usd_deliverable
from .ore_xml import _date_ore, _param, _resolve, _xml
from .portfolio_file_list import read_portfolio_file_list
from .market_data_file_list import read_market_data_file_list
from .fixing_data_file_list import (read_fixing_data_file_list,
                                    resolve_fixing_data_file_paths)
from .report_inputs.ore_request import read_ore_report_request
from .source_binding import bind_source_file


def read_request(ore_xml: Path, *, analytic_scope: frozenset[str] | None = None,
                 trade_ids: tuple[str, ...] | None = None,
                 allow_empty_portfolio: bool = False,
                 allow_external_pricing_engines: bool = False,
                 allow_single_fixed: bool = False) -> RunRequest:
    """Read the typed ORE run request."""
    request, _ = resolve_pricing_request(
        ore_xml, analytic_scope=analytic_scope, trade_ids=trade_ids,
        allow_empty_portfolio=allow_empty_portfolio, allow_external_pricing_engines=allow_external_pricing_engines,
        allow_single_fixed=allow_single_fixed)
    return request


def resolve_pricing_request(
    ore_xml: Path, *, analytic_scope: frozenset[str] | None = None,
    trade_ids: tuple[str, ...] | None = None, allow_empty_portfolio: bool = False,
    allow_external_pricing_engines: bool = False, allow_single_fixed: bool = False,
    allow_past_cashflows: bool = False,
    root: ET.Element | None = None,
) -> tuple[RunRequest, Mapping[str, ResolvedMarketRole]]:
    """Parse raw ORE inputs and reject unsupported active features early.

    The input layout is resolved relative to a case root (normally with
    ``Input/ore.xml``). Without an explicit scope, every active analytic must
    be supported. A source adapter may pass an explicit active analytic scope
    and selected trade IDs after it has retained the omitted source coverage.
    """
    ore_xml = Path(ore_xml).resolve()
    if root is None:
        root = _xml(ore_xml)
    if root.tag != "ORE":
        raise UnsupportedInputError("root element must be <ORE>")
    setup = root.find("./Setup")
    if setup is None:
        raise ValueError("ORE input is missing Setup")

    # ORE examples are normally launched from a case root with ore.xml under
    # Input. Supporting root-level ore.xml too keeps the adapter easy to use.
    case_root = ore_xml.parent.parent if ore_xml.parent.name.lower() == "input" else ore_xml.parent
    input_dir = _resolve(case_root, _param(setup, "inputPath", "Input"))
    output_dir = _resolve(case_root, _param(setup, "outputPath", "Output"))
    if analytic_scope is not None and (
            not isinstance(analytic_scope, frozenset) or not analytic_scope
            or any(not isinstance(name, str) or not name.strip() for name in analytic_scope)):
        raise UnsupportedInputError("an explicit non-empty analytic scope is required")
    try:
        roles, reports, configured_base_currency = validate_run_configuration(
            root, input_dir, output_dir, analytic_scope=analytic_scope,
            allow_past_cashflows=allow_past_cashflows)
    except UnsupportedRunConfiguration as exc:
        raise UnsupportedInputError(str(exc)) from exc
    report_request = read_ore_report_request(root)
    market_data_sources = read_market_data_file_list(_param(setup, "marketDataFile"), input_dir)
    market_data = market_data_sources.paths[0]
    fixing_name = _param(setup, "fixingDataFile", "")
    fixing_paths = resolve_fixing_data_file_paths(fixing_name, input_dir) if fixing_name else ()
    fixing_sources = None
    if len(fixing_paths) > 1:
        try:
            fixing_sources = read_fixing_data_file_list(fixing_name, input_dir)
        except (OSError, ValueError) as exc:
            raise UnsupportedInputError(str(exc)) from exc
    fixing_data = (fixing_sources.paths[0] if fixing_sources is not None else
                   fixing_paths[0] if fixing_paths else None)
    curve_config = _resolve(input_dir, _param(setup, "curveConfigFile"))
    curve_override_name = _param(setup, "curveConfigOverride", "")
    curve_override_source = (bind_source_file(
        _resolve(input_dir, curve_override_name), "curveConfigOverride")
        if curve_override_name else None)
    conventions = _resolve(input_dir, _param(setup, "conventionsFile"))
    market_config = _resolve(input_dir, _param(setup, "marketConfigFile"))
    portfolio_sources, portfolio_root = read_portfolio_file_list(
        _param(setup, "portfolioFile"), input_dir)
    if len(portfolio_sources.paths) > 1 and not set(reports).issubset({"npv", "cashflow"}):
        raise UnsupportedInputError(
            "ordered multi-file portfolio lists currently support ordinary NPV and cashflow reports only")
    if len(market_data_sources.paths) > 1 and not set(reports).issubset({"npv", "cashflow"}):
        raise UnsupportedInputError(
            "ordered multi-file marketDataFile lists currently support ordinary NPV and cashflow reports only")
    if fixing_sources is not None and len(fixing_sources.paths) > 1 and not set(reports).issubset({"npv", "cashflow"}):
        raise UnsupportedInputError(
            "ordered multi-file fixingDataFile lists currently support ordinary NPV and cashflow reports only")
    portfolio_file = portfolio_sources.paths[0]
    source_files = {
        "marketDataFile": market_data,
        "curveConfigFile": curve_config,
        "conventionsFile": conventions,
        "marketConfigFile": market_config,
        "portfolioFile": portfolio_file,
    }
    if curve_override_source is not None:
        source_files["curveConfigOverride"] = curve_override_source.path
    if fixing_data is not None:
        source_files["fixingDataFile"] = fixing_data
    pricing_engine_name = _param(setup, "pricingEnginesFile", "")
    if pricing_engine_name:
        source_files["pricingEnginesFile"] = _resolve(input_dir, pricing_engine_name)

    asof = _date_ore(_param(setup, "asofDate"), "as-of")
    if not reports:
        raise ValueError("at least one supported active analytic is required")
    include_asof_swap_payments = False
    source_manifest = None
    if len(portfolio_sources.paths) == 1:
        portfolio = _parse_portfolio(
            portfolio_file, trade_ids=trade_ids, conventions_file=conventions,
            allow_empty=allow_empty_portfolio,
            allow_single_fixed=allow_single_fixed and analytic_scope is None)
    else:
        portfolio = _parse_portfolio_document(
            portfolio_root, conventions_file=conventions,
            allow_empty=allow_empty_portfolio,
            allow_single_fixed=allow_single_fixed and analytic_scope is None)
        if tuple(trade.trade_id for trade in portfolio) != portfolio_sources.trade_ids:
            raise UnsupportedInputError("typed portfolio differs from the ordered source-file manifest")
        try:
            portfolio_sources.validate_current()
        except (OSError, ValueError) as exc:
            raise UnsupportedInputError(str(exc)) from exc
        if trade_ids is not None:
            if (not trade_ids and not allow_empty_portfolio
                    or any(not isinstance(item, str) or not item.strip() for item in trade_ids)
                    or len(set(trade_ids)) != len(trade_ids)):
                raise UnsupportedInputError("trade_ids must be unique non-empty portfolio identifiers")
            missing = set(trade_ids).difference(portfolio_sources.trade_ids)
            if missing:
                raise UnsupportedInputError(f"selected portfolio trade is missing: {sorted(missing)[0]!r}")
            selected = set(trade_ids)
            portfolio = tuple(trade for trade in portfolio if trade.trade_id in selected)
        if portfolio_sources.duplicate_trade_ids:
            warnings.warn(
                "ORE portfolioFile contains duplicate trade IDs; first occurrence retained: "
                + ", ".join(f"{trade_id} ({path.name})"
                             for trade_id, path in portfolio_sources.duplicate_trade_ids),
                RuntimeWarning, stacklevel=2)
        source_manifest = portfolio_sources
    validate_ore_ibor_fallback_selection(setup, input_dir, asof, portfolio)
    try:
        if analytic_scope is None:
            include_asof_swap_payments = resolve_ordinary_swap_payment_policy(
                setup, swaps_only=bool(portfolio) and all(isinstance(t, Swap) for t in portfolio),
            )
        external_engine_root = case_root.parent if case_root.name.casefold() == "marketrisk" else case_root
        validate_pricing_engines(setup, input_dir,
                                 {("CapFlooredOvernightIndexedCouponLeg" if t.in_arrears else "CapFloor")
                                  if isinstance(t, CapFloorTrade) else
                                  "FxForward" if isinstance(t, (FXForward, FXSwap)) else type(t).__name__
                                  for t in portfolio},
                                 allow_external=allow_external_pricing_engines,
                                 external_root=external_engine_root)
    except UnsupportedRunConfiguration as exc:
        raise UnsupportedInputError(str(exc)) from exc
    if any(isinstance(trade, FXForward) for trade in portfolio) and "cashflow" in reports:
        raise UnsupportedInputError("cashflow analytic is not supported for portfolios containing FX forwards")
    rates_currencies = {
        leg.currency
        for trade in portfolio if isinstance(trade, Swap)
        for leg in trade.legs
    } | {
        trade.currency for trade in portfolio if isinstance(trade, CapFloorTrade)
    }
    portfolio_currencies = set(rates_currencies)
    for trade in portfolio:
        if isinstance(trade, FXForward):
            portfolio_currencies.update((trade.bought_currency, trade.sold_currency))
        elif isinstance(trade, FXSwap):
            portfolio_currencies.update((trade.near_bought_currency, trade.near_sold_currency))
    if configured_base_currency is None:
        if len(portfolio_currencies) != 1:
            raise UnsupportedInputError(
                "NPV baseCurrency is required when portfolio currencies do not identify one base"
            )
        base_currency = next(iter(portfolio_currencies))
    else:
        base_currency = configured_base_currency
        if (len(base_currency) != 3 or not base_currency.isascii()
                or not base_currency.isalpha()):
            raise ValueError(f"invalid NPV baseCurrency {base_currency!r}")
    if any(isinstance(trade, Swap) and len(trade.legs) == 1 for trade in portfolio):
        declared_currency = _param(setup, "baseCurrency", base_currency).upper()
        mixed = any(is_eur_usd_deliverable(trade) for trade in portfolio)
        if (rates_currencies != {base_currency} or declared_currency != base_currency
                or (mixed and base_currency != "EUR")):
            raise UnsupportedInputError("ordinary single-fixed-leg swaps require the reporting currency")
    market_configuration = roles["pricing"].requested_configuration

    imply_today_text = _param(setup, "implyTodaysFixings", "N").strip().upper()
    if imply_today_text not in {"Y", "N"}:
        raise ValueError("implyTodaysFixings must be Y or N")
    imply_today = imply_today_text == "Y"
    fixing_cutoff = fixing_cutoff_from_setup(setup)
    # Preserve the established request-parse contract for missing and symlinked
    # configured inputs; the snapshot entry rejects them before using market data.
    fixing_selection = None
    fixing_selection_paths = (fixing_sources.paths if fixing_sources is not None else
                              (fixing_data,) if fixing_data is not None else ())
    if fixing_selection_paths and all(path.is_file() and not path.is_symlink()
                                      for path in fixing_selection_paths):
        bound_fixings = tuple(bind_source_file(path, "fixing input")
                              for path in fixing_selection_paths)
        fixing_selection = select_bound_fixing_sources(
            bound_fixings, asof=asof, imply_today=imply_today, cutoff=fixing_cutoff)
    use_at_par_coupons_trades = _use_at_par_coupons_trades(setup)
    fx_settlement_dates = resolve_fx_trade_settlements(conventions, portfolio)
    fx_spot_conventions = resolve_fx_trade_conventions(conventions, portfolio)
    request = RunRequest(ValuationContext(asof, base_currency,
                                       include_asof_swap_payments=include_asof_swap_payments),
                      portfolio, input_dir, output_dir,
                      market_data, fixing_data, curve_config, conventions,
                      market_config, market_configuration, reports,
                      imply_today, fx_settlement_dates,
                      use_at_par_coupons_trades=use_at_par_coupons_trades,
                      use_at_par_coupons_curves=_use_at_par_coupons_curves(setup),
                      ore_file=ore_xml, source_files=source_files,
                      curve_config_override_file=(None if curve_override_source is None
                                                  else curve_override_source.path),
                      curve_config_override_sha256=(None if curve_override_source is None
                                                    else curve_override_source.sha256),
        portfolio_sources=source_manifest,
        market_data_sources=market_data_sources if len(market_data_sources.paths) > 1 else None,
        fixing_data_sources=(fixing_sources if fixing_sources is not None
                             and len(fixing_sources.paths) > 1 else None),
                      fx_spot_conventions=fx_spot_conventions,
                      fixing_cutoff=fixing_cutoff,
                      fixing_selection=fixing_selection,
                      include_past_cashflows=report_request.include_past_cashflows)
    return request, roles
