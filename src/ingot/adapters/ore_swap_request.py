"""Strict ORE request boundary for supported configured EUR swaps."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_trade_input import (
    _use_at_par_coupons_curves, _use_at_par_coupons_trades,
)
from ingot.adapters.ore_run_validation import validate_run_configuration
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_swap_portfolio import OreSwapLegSpec, parse_ore_swap_portfolio
from ingot.adapters.ore_eur_swap_curves import EurSwapMarketSources
from ingot.market_types import ResolvedMarketRole
from ingot.conventions.calendar_adjustments import CalendarAdjustment
from ingot.adapters.ore_calendar_adjustments import read_calendar_adjustments


_SUPPORTED_SETUP_PARAMETERS = frozenset({
    "asofDate", "inputPath", "outputPath", "logFile", "logMask",
    "marketDataFile", "fixingDataFile", "implyTodaysFixings",
    "curveConfigFile", "conventionsFile", "marketConfigFile",
    "pricingEnginesFile", "observationModel", "portfolioFile",
    "useAtParCouponsCurves", "useAtParCouponsTrades",
    "calendarAdjustment",
})


@dataclass(frozen=True, slots=True)
class ConfiguredEurSwapRequest:
    asof: date
    base_currency: str
    legs: tuple[OreSwapLegSpec, ...]
    counterparties: tuple[tuple[str, str, str], ...]
    input_dir: Path
    output_dir: Path
    market_sources: EurSwapMarketSources
    pricing_role: ResolvedMarketRole
    portfolio_file: Path
    fixing_file: Path
    reports: dict[str, str]
    ore_file: Path
    source_files: tuple[tuple[str, Path], ...]
    calendar_adjustments: tuple[CalendarAdjustment, ...]
    use_at_par_coupons_curves: bool
    use_at_par_coupons_trades: bool


def _parameters(parent: ET.Element) -> dict[str, str]:
    rows = parent.findall("./Parameter")
    result = {row.get("name", ""): (row.text or "").strip() for row in rows}
    if (len(result) != len(rows) or "" in result
            or any(row.attrib != {"name": row.get("name")} or list(row) for row in rows)
            or len(rows) != len(list(parent))):
        raise ValueError("duplicate or empty ORE parameter")
    return result


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError("configured ORE swap inputs must be regular files")
    return path.resolve()


def requires_fixing_aware_swap_contract(ore_xml: Path, *, root: ET.Element | None = None) -> bool:
    """Recognize fixing-sensitive EUR ORE swaps by product terms, never case name."""
    path = Path(ore_xml)
    try:
        if root is None:
            root = ET.parse(path).getroot()
        setup = _parameters(root.find("Setup"))
        case_root = path.parent.parent if path.parent.name.lower() == "input" else path.parent
        input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
        portfolio = _regular(input_dir / setup["portfolioFile"])
        trades = ET.parse(portfolio).getroot()
    except (OSError, ET.ParseError, KeyError, AttributeError, ValueError):
        return False
    return bool(trades.findall(".//HistoricalFixings") or
                any((node.text or "").strip() == "EUR-EONIA"
                    for node in trades.findall(".//FloatingLegData/Index")))


def read_configured_eur_swap_request(ore_xml: Path) -> ConfiguredEurSwapRequest:
    path = _regular(Path(ore_xml))
    root = ET.parse(path).getroot()
    if root.tag != "ORE":
        raise ValueError("ORE root required")
    setup_node = root.find("Setup")
    if setup_node is None:
        raise ValueError("ORE Setup is required")
    setup = _parameters(setup_node)
    unsupported_setup = set(setup) - _SUPPORTED_SETUP_PARAMETERS
    if unsupported_setup:
        raise ValueError(f"unsupported ORE Setup parameter(s): {sorted(unsupported_setup)}")
    use_at_par_curves = _use_at_par_coupons_curves(setup_node)
    use_at_par_trades = _use_at_par_coupons_trades(setup_node)
    if not use_at_par_curves:
        raise ValueError("configured EUR swap route requires at-par curve coupons")
    if not use_at_par_trades:
        raise ValueError("fixing-aware EUR swap route requires at-par trade coupons")
    case_root = path.parent.parent if path.parent.name.lower() == "input" else path.parent
    input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
    output_dir = (case_root / setup.get("outputPath", "Output")).resolve()
    validate_run_configuration(root, input_dir, output_dir)
    market = _parameters(root.find("Markets"))
    pricing_selector = market.get("pricing", "")
    if not pricing_selector:
        raise ValueError("supported EUR swaps require a pricing market selector")
    if setup.get("implyTodaysFixings", "N").upper() != "N":
        raise ValueError("historical EUR coupon policy requires implyTodaysFixings=N")
    asof = datetime.strptime(setup["asofDate"], "%Y-%m-%d").date()
    portfolio = _regular(input_dir / setup["portfolioFile"])
    fixings = _regular(input_dir / setup["fixingDataFile"])
    source_paths = {key: _regular(input_dir / setup[key]) for key in
                    ("curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "pricingEnginesFile")}
    adjustment_path = (_regular(input_dir / setup["calendarAdjustment"])
                       if setup.get("calendarAdjustment", "") else None)
    calendar_adjustments = read_calendar_adjustments(adjustment_path) if adjustment_path else ()
    try:
        pricing_role = resolve_pricing_configuration(source_paths["marketConfigFile"],
                                                     pricing_selector)
    except ValueError as exc:
        raise ValueError(f"unsupported selected pricing market: {exc}") from exc
    engines = ET.parse(source_paths["pricingEnginesFile"]).getroot()
    swap = engines.find("./Product[@type='Swap']")
    if (engines.tag != "PricingEngines" or swap is None
            or (swap.findtext("Model"), swap.findtext("Engine")) !=
            ("DiscountedCashflows", "DiscountingSwapEngine")
            or any((section is not None and (list(section) or (section.text or "").strip()))
                   for section in (swap.find("ModelParameters"), swap.find("EngineParameters")))):
        raise ValueError("unsupported EUR swap pricing engine")
    portfolio_root = ET.parse(portfolio).getroot()
    legs = parse_ore_swap_portfolio(portfolio.read_text())
    trade_ids = {leg.trade_id for leg in legs}
    if (not trade_ids
            or any(sum(leg.trade_id == trade_id for leg in legs) != 2 for trade_id in trade_ids)):
        raise ValueError("each supported EUR swap must contain exactly two legs")
    counterparties = []
    for trade in portfolio_root.findall("./Trade"):
        trade_id = trade.get("id")
        cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
        netting = (trade.findtext("./Envelope/NettingSetId") or "").strip()
        if not trade_id or not cp or not netting:
            raise ValueError("ORE swap trade envelope must identify counterparty and netting set")
        counterparties.append((trade_id, cp, netting))
    if len(counterparties) != len(trade_ids) or {name for name, _, _ in counterparties} != trade_ids:
        raise ValueError("ORE swap trade envelope and leg identities differ")
    reports = {}
    base = "EUR"
    for analytic in root.findall("./Analytics/Analytic"):
        values = _parameters(analytic)
        if values.get("active", "N").upper() == "Y":
            kind = analytic.get("type", "")
            reports[kind] = values["outputFileName"]
            if kind == "npv":
                base = values.get("baseCurrency", "EUR").upper()
    if base != "EUR" or set(reports) != {"npv", "cashflow"}:
        raise ValueError("supported EUR swaps require EUR NPV and cashflow analytics")
    market_sources = EurSwapMarketSources(
        source_paths["curveConfigFile"], source_paths["conventionsFile"],
        source_paths["marketDataFile"], source_paths["marketConfigFile"],
        calendar_adjustments)
    sources = [("ore.xml", path), ("portfolio", portfolio), ("fixings", fixings)]
    sources.extend((key, source_paths[key]) for key in sorted(source_paths))
    if adjustment_path is not None:
        sources.append(("calendarAdjustment", adjustment_path))
    return ConfiguredEurSwapRequest(asof, base, legs, tuple(counterparties), input_dir,
                                    output_dir, market_sources, pricing_role, portfolio,
                                    fixings, reports, path, tuple(sources),
                                    calendar_adjustments,
                                    use_at_par_curves, use_at_par_trades)
