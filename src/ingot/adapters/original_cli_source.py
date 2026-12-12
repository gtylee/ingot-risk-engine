"""Shared original run source inspection for capability-based reports."""
from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.ore_definitions.curves import CurvesRequest
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _inflation_mappings


def _case_root(source: Path) -> Path:
    return source.parent.parent if source.parent.name.casefold() == "input" else source.parent


def _portfolio_root(source: Path, root: ET.Element) -> ET.Element | None:
    setup = root.find("./Setup")
    if setup is None:
        return None
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    input_dir = Path(values.get("inputPath") or "Input")
    if not input_dir.is_absolute():
        input_dir = _case_root(source) / input_dir
    portfolio_name = values.get("portfolioFile", "")
    if not portfolio_name:
        return None
    portfolio = Path(portfolio_name)
    if not portfolio.is_absolute():
        portfolio = input_dir / portfolio
    portfolio_root = ET.parse(portfolio.resolve()).getroot()
    if portfolio_root.tag != "Portfolio":
        return None
    return portfolio_root


def _portfolio_types(source: Path, root: ET.Element) -> tuple[str, ...]:
    portfolio = _portfolio_root(source, root)
    if portfolio is None:
        return ()
    return tuple((node.findtext("./TradeType") or "").strip().casefold()
                 for node in portfolio.findall("./Trade"))


def _cross_currency_swap_portfolio(source: Path, root: ET.Element) -> bool:
    portfolio = _portfolio_root(source, root)
    return portfolio is not None and any(
        len({(leg.findtext("Currency") or "").strip().upper()
             for leg in trade.findall("./SwapData/LegData")}) > 1
        for trade in portfolio.findall("./Trade"))


def configured_curvebuilding_scope(source: Path, root: ET.Element,
                                   analytics: set[str], products: set[str]) -> bool:
    """Select deterministic mixed linear/curves scope from the declared roles.

    A zero-inflation curves-report object needs the source curves/portfolio
    adapters rather than the ordinary one-trade kernels. The bounded builders
    enforce their supported raw recipe and provenance; no case name chooses
    this route.
    """
    if (analytics != {"npv", "cashflow", "curves"}
            or products != {"swap", "forwardrateagreement"}):
        return False
    try:
        request = CurvesRequest.from_ore_xml(source.read_bytes())
        parameters = {n.get("name"): (n.text or "").strip()
                      for n in root.findall("./Setup/Parameter")}
        input_dir = Path(parameters.get("inputPath") or "Input")
        if not input_dir.is_absolute():
            input_dir = _case_root(source) / input_dir
        market_file = input_dir / parameters["marketConfigFile"]
        return bool(_inflation_mappings(market_file.read_bytes(), request.configuration))
    except (OSError, ValueError, KeyError):
        return False


def equity_xva_analytics(analytics: Collection[str]) -> bool:
    required = {"npv", "simulation", "xva"}
    return required <= set(analytics) <= required | {"cashflow"}


def equity_mixed_xva_candidate(source: Path, root: ET.Element, analytics: Collection[str]) -> bool:
    """Match the typed family boundary before advertising an equity XVA route."""
    if not equity_xva_analytics(analytics):
        return False
    from ingot.adapters.product_inputs.exposure_trade_partition import (
        classify_exposure_trade_kind, supports_equity_xva_partition,
    )
    try:
        portfolio = _portfolio_root(source, root)
        return portfolio is not None and supports_equity_xva_partition({
            classify_exposure_trade_kind(trade) for trade in portfolio.findall("./Trade")})
    except (OSError, ET.ParseError, ValueError):
        return False


def generic_linear_exposure_candidate(products: set[str], source: Path, root: ET.Element) -> bool:
    """Route supported linear source families, including a single term swap."""
    if not products or not products <= {"capfloor","swap","fxforward","forwardrateagreement"}:
        return False
    from ingot.adapters.product_inputs.exposure_trade_partition import (
        ExposureTradeKind, classify_exposure_trade_kind,
    )
    portfolio=_portfolio_root(source,root)
    if portfolio is None:
        return False
    if products == {"capfloor"}:
        from ingot.adapters.product_inputs.exposure_capfloor_terms import contains_overnight_capfloor

        return contains_overnight_capfloor(portfolio)
    try:
        families={classify_exposure_trade_kind(node) for node in portfolio.findall("Trade")}
    except ValueError:
        # Known raw mixed families still enter the typed source validator
        # rather than silently falling through to narrower ordinary pricing.
        return len(products)>1 and not products <= {"swap","forwardrateagreement"}
    return (ExposureTradeKind.TERM_SWAP in families or
            (len(families)>1 and not families <= {
                ExposureTradeKind.FRA, ExposureTradeKind.OVERNIGHT_SWAP,
                ExposureTradeKind.FIXED_SWAP}))


def _active_analytics(root: ET.Element) -> tuple[str, ...]:
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    return tuple(read_ore_report_request(root).active_by_name)
