"""Resolve raw ORE run settings and market references into a typed request."""
from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.domain import CapFloorTrade, FXForward, FXSwap, RunRequest, Swap, ValuationContext
from ingot.errors import UnsupportedInputError
from .ore_run_validation import (UnsupportedRunConfiguration,
                                 validate_pricing_engines, validate_run_configuration)
from .ore_market_selection import resolve_pricing_configuration
from .ore_fixing_selection import fixing_cutoff_from_setup, select_fixing_source
from .ore_fx_conventions import resolve_fx_trade_conventions, resolve_fx_trade_settlements
from .ore_trade_input import _parse_portfolio, _use_at_par_coupons_trades, _use_at_par_coupons_curves
from .product_inputs.ore_fx_forward import is_eur_usd_deliverable
from .ore_xml import _active, _date_ore, _param, _resolve, _xml


def read_request(ore_xml: Path, *, analytic_scope: frozenset[str] | None = None,
                 trade_ids: tuple[str, ...] | None = None,
                 allow_empty_portfolio: bool = False,
                 allow_external_pricing_engines: bool = False,
                 allow_single_fixed: bool = False) -> RunRequest:
    """Parse raw ORE inputs and reject unsupported active features early.

    The input layout is resolved relative to a case root (normally with
    ``Input/ore.xml``). Without an explicit scope, every active analytic must
    be supported. A source adapter may pass an explicit active analytic scope
    and selected trade IDs after it has retained the omitted source coverage.
    """
    ore_xml = Path(ore_xml).resolve()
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
        validate_run_configuration(root, input_dir, output_dir, analytic_scope=analytic_scope)
    except UnsupportedRunConfiguration as exc:
        raise UnsupportedInputError(str(exc)) from exc
    market_data = _resolve(input_dir, _param(setup, "marketDataFile"))
    fixing_name = _param(setup, "fixingDataFile", "")
    fixing_path = Path(fixing_name) if fixing_name else None
    if fixing_path is not None and not fixing_path.is_absolute():
        fixing_path = input_dir / fixing_path
    # Keep the final path component lexical so a configured symlink remains
    # visible to the strict raw fixing reader instead of resolving its target.
    fixing_data = Path(os.path.abspath(fixing_path)) if fixing_path is not None else None
    curve_config = _resolve(input_dir, _param(setup, "curveConfigFile"))
    conventions = _resolve(input_dir, _param(setup, "conventionsFile"))
    market_config = _resolve(input_dir, _param(setup, "marketConfigFile"))
    portfolio_file = _resolve(input_dir, _param(setup, "portfolioFile"))
    source_files = {
        "marketDataFile": market_data,
        "curveConfigFile": curve_config,
        "conventionsFile": conventions,
        "marketConfigFile": market_config,
        "portfolioFile": portfolio_file,
    }
    if fixing_data is not None:
        source_files["fixingDataFile"] = fixing_data
    pricing_engine_name = _param(setup, "pricingEnginesFile", "")
    if pricing_engine_name:
        source_files["pricingEnginesFile"] = _resolve(input_dir, pricing_engine_name)

    asof = _date_ore(_param(setup, "asofDate"), "as-of")
    analytics = root.find("./Analytics")
    if analytics is None:
        raise ValueError("ORE input is missing Analytics")
    reports: dict[str, str] = {}
    configured_base_currency: str | None = None
    supported = analytic_scope if analytic_scope is not None else {"npv", "cashflow"}
    for analytic in analytics.findall("./Analytic"):
        if not _active(analytic):
            continue
        kind = analytic.attrib.get("type", "").strip()
        if kind not in supported:
            if analytic_scope is not None:
                continue
            raise UnsupportedInputError(f"active analytic {kind!r} is outside the initial pricing slice")
        filename = _param(analytic, "outputFileName")
        if Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise UnsupportedInputError(f"report path must remain in output directory: {filename!r}")
        if kind in reports:
            raise ValueError(f"duplicate active analytic {kind!r}")
        reports[kind] = filename
        if kind == "npv":
            configured_base_currency = _param(analytic, "baseCurrency", "").upper() or None
    if not reports:
        raise ValueError("at least one supported active analytic is required")
    # Native ORE resolves Setup/baseCurrency before falling back to the NPV
    # analytic value. Keep this effective choice for both pricing and reports.
    setup_base_currency = _param(setup, "baseCurrency", "").strip().upper()
    if setup_base_currency:
        configured_base_currency = setup_base_currency
    portfolio = _parse_portfolio(portfolio_file, trade_ids=trade_ids,
                                 conventions_file=conventions,
                                 allow_empty=allow_empty_portfolio,
                                 allow_single_fixed=allow_single_fixed and analytic_scope is None)
    try:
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
    markets = root.find("./Markets")
    if markets is None:
        raise ValueError("ORE input is missing Markets configuration")
    configured_market = _param(markets, "pricing")
    resolve_pricing_configuration(market_config, configured_market)
    market_configuration = configured_market

    imply_today_text = _param(setup, "implyTodaysFixings", "N").strip().upper()
    if imply_today_text not in {"Y", "N"}:
        raise ValueError("implyTodaysFixings must be Y or N")
    imply_today = imply_today_text == "Y"
    fixing_cutoff = fixing_cutoff_from_setup(setup)
    # Preserve the established request-parse contract for missing and symlinked
    # configured inputs; the snapshot entry rejects them before using market data.
    fixing_selection = None
    if fixing_data is not None and fixing_data.is_file() and not fixing_data.is_symlink():
        fixing_selection = select_fixing_source(
            fixing_data, asof=asof, imply_today=imply_today, cutoff=fixing_cutoff)
    use_at_par_coupons_trades = _use_at_par_coupons_trades(setup)
    fx_settlement_dates = resolve_fx_trade_settlements(conventions, portfolio)
    fx_spot_conventions = resolve_fx_trade_conventions(conventions, portfolio)
    return RunRequest(ValuationContext(asof, base_currency),
                      portfolio, input_dir, output_dir,
                      market_data, fixing_data, curve_config, conventions,
                      market_config, market_configuration, reports,
                      imply_today, fx_settlement_dates,
                      use_at_par_coupons_trades=use_at_par_coupons_trades,
                      use_at_par_coupons_curves=_use_at_par_coupons_curves(setup),
                      ore_file=ore_xml, source_files=source_files,
                      fx_spot_conventions=fx_spot_conventions,
                      fixing_cutoff=fixing_cutoff,
                      fixing_selection=fixing_selection)
