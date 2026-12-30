"""Shared original run source inspection for capability-based reports."""
from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from ingot.ore_definitions.curves import CurvesRequest
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _inflation_mappings
from ingot.adapters.portfolio_file_list import read_portfolio_file_list
from ingot.adapters.ore_run_paths import OreRunPaths, source_case_directory


def _case_root(source: Path) -> Path:
    return source_case_directory(source)


def _portfolio_root(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> ET.Element | None:
    setup = root.find("./Setup")
    if setup is None:
        return None
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    input_dir = (paths or OreRunPaths.bind(source, root)).input_dir
    portfolio_name = values.get("portfolioFile", "")
    if not portfolio_name:
        return None
    _, portfolio_root = read_portfolio_file_list(portfolio_name, input_dir)
    return portfolio_root


def _portfolio_types(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> tuple[str, ...]:
    portfolio = _portfolio_root(source, root, paths=paths)
    if portfolio is None:
        return ()
    return tuple((node.findtext("./TradeType") or "").strip().casefold()
                 for node in portfolio.findall("./Trade"))


def has_multiple_portfolio_files(source: Path, root: ET.Element) -> bool:
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    portfolio_ref = values.get("portfolioFile", "")
    # This is dispatch selection only. Keep source validation in the selected
    # builder so a missing member returns its request-owned diagnostic.
    return bool(portfolio_ref and len(re.split(r"[,;]", portfolio_ref)) > 1)


def _cross_currency_swap_portfolio(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> bool:
    portfolio = _portfolio_root(source, root, paths=paths)
    return portfolio is not None and any(
        len({(leg.findtext("Currency") or "").strip().upper()
             for leg in trade.findall("./SwapData/LegData")}) > 1
        for trade in portfolio.findall("./Trade"))


def _all_cross_currency_swaps(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> bool:
    portfolio = _portfolio_root(source, root, paths=paths)
    trades = () if portfolio is None else portfolio.findall("./Trade")
    return bool(trades) and all(
        len({(leg.findtext("Currency") or "").strip().upper()
             for leg in trade.findall("./SwapData/LegData")} - {""}) == 2
        for trade in trades)


def configured_curvebuilding_scope(source: Path, root: ET.Element,
                                   analytics: set[str], products: set[str], *,
                                   paths: OreRunPaths | None = None) -> bool:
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
        input_dir = (paths or OreRunPaths.bind(source, root)).input_dir
        market_file = input_dir / parameters["marketConfigFile"]
        return bool(_inflation_mappings(market_file.read_bytes(), request.configuration))
    except (OSError, ValueError, KeyError):
        return False


def equity_xva_analytics(analytics: Collection[str]) -> bool:
    required = {"npv", "simulation", "xva"}
    return required <= set(analytics) <= required | {"cashflow"}


def equity_mixed_xva_candidate(source: Path, root: ET.Element, analytics: Collection[str], *,
                               paths: OreRunPaths | None = None) -> bool:
    """Match the typed family boundary before advertising an equity XVA route."""
    if not equity_xva_analytics(analytics):
        return False
    from ingot.adapters.product_inputs.exposure_trade_partition import (
        classify_exposure_trade_kind, supports_equity_xva_partition,
    )
    try:
        portfolio = _portfolio_root(source, root, paths=paths)
        return portfolio is not None and supports_equity_xva_partition({
            classify_exposure_trade_kind(trade) for trade in portfolio.findall("./Trade")})
    except (OSError, ET.ParseError, ValueError):
        return False


def generic_linear_exposure_candidate(products: set[str], source: Path, root: ET.Element, *,
                                      paths: OreRunPaths | None = None) -> bool:
    """Route supported linear source families, including a single term swap."""
    if not products or not products <= {"capfloor","swap","fxforward","forwardrateagreement"}:
        return False
    from ingot.adapters.product_inputs.exposure_trade_partition import (
        ExposureTradeKind, classify_exposure_trade_kind,
    )
    portfolio=_portfolio_root(source, root, paths=paths)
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


def paired_option_capability(products, analytics, source, root, *, paths=None):
    """Select the common paired MPOR transport only for term option/IRS."""
    if (products != {"capfloor", "swap"} or root.findtext(
            "./Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']") != "NoLag"):
        return None
    from ingot.adapters.product_inputs.exposure_trade_partition import (
        ExposureTradeKind, classify_exposure_trade_kind,
    )
    from ingot.adapters.product_inputs.exposure_capfloor_terms import contains_overnight_capfloor
    portfolio = _portfolio_root(source, root, paths=paths)
    if (portfolio is None or contains_overnight_capfloor(portfolio)
            or {classify_exposure_trade_kind(t) for t in portfolio.findall("./Trade")}
               != {ExposureTradeKind.CAPFLOOR, ExposureTradeKind.TERM_SWAP}):
        return None
    if analytics == {"xva"} and root.find("./Analytics/Analytic[@type='simulation']") is not None:
        return "exposure_ccs_saved_xva"
    if analytics in ({"npv", "simulation", "xva"}, {"npv", "cashflow", "simulation", "xva"}):
        return "exposure_ccs_original"
    return None


def preserves_prior_reports_on_failure(capability: str, source: Path, root: ET.Element | None) -> bool:
    """Identify source-owned refusal paths that preserve a prior publication."""
    if capability in {"ordinary_ccs_pricing", "exposure_ccs_saved_xva", "market_risk_stress"}:
        return True
    if capability not in {"exposure_observation_exercise", "exposure_ccs_original"}:
        return False

    failed_root = root if root is not None else ET.parse(source).getroot()
    if capability == "exposure_observation_exercise":
        return any((p.text or "").strip() for p in failed_root.findall(
            "./Analytics/Analytic[@type='xva']/Parameter[@name='collateralBalancesFile']"))
    if any((p.text or "").strip() == "NoLag" for p in failed_root.findall(
            "./Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']")):
        return True
    selected = (("simulation", "storeFlows", "N"), ("xva", "mporCashFlowMode", "BothPay"))
    return any((p.text or "").strip() != default for analytic, key, default in selected
               for p in failed_root.findall(
                   f"./Analytics/Analytic[@type='{analytic}']/Parameter[@name='{key}']"))
