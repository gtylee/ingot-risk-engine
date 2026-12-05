"""Strict ordinary ORE request boundary for supported historical EUR swaps."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_validation import validate_run_configuration
from ingot.adapters.ore_example51 import Example51Leg, parse_example51_portfolio


@dataclass(frozen=True, slots=True)
class HistoricalSwapRequest:
    asof: date
    base_currency: str
    legs: tuple[Example51Leg, ...]
    counterparties: tuple[tuple[str, str, str], ...]
    input_dir: Path
    output_dir: Path
    market_source_dir: Path
    portfolio_file: Path
    fixing_file: Path
    reports: dict[str, str]
    ore_file: Path
    source_files: tuple[tuple[str, Path], ...]


def _parameters(parent: ET.Element) -> dict[str, str]:
    rows = parent.findall("./Parameter")
    result = {row.get("name", ""): (row.text or "").strip() for row in rows}
    if len(result) != len(rows) or "" in result:
        raise ValueError("duplicate or empty ORE parameter")
    return result


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError("historical swap inputs must be regular files")
    return path.resolve()


def historical_swap_contract(ore_xml: Path) -> bool:
    """Recognize supported contract terms, never a case name or file basename."""
    path = Path(ore_xml)
    try:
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


def read_historical_swap_request(ore_xml: Path) -> HistoricalSwapRequest:
    path = _regular(Path(ore_xml))
    root = ET.parse(path).getroot()
    if root.tag != "ORE":
        raise ValueError("ORE root required")
    setup = _parameters(root.find("Setup"))
    case_root = path.parent.parent if path.parent.name.lower() == "input" else path.parent
    input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
    output_dir = (case_root / setup.get("outputPath", "Output")).resolve()
    validate_run_configuration(root, input_dir, output_dir)
    market = _parameters(root.find("Markets"))
    if market.get("pricing") != "default":
        raise ValueError("historical EUR closure requires the explicit default pricing market")
    if setup.get("implyTodaysFixings", "N").upper() != "N":
        raise ValueError("historical EUR coupon policy requires implyTodaysFixings=N")
    asof = datetime.strptime(setup["asofDate"], "%Y-%m-%d").date()
    if asof != date(2016, 2, 5):
        raise ValueError("historical EUR curve closure requires its declared 2016-02-05 asof")
    portfolio = _regular(input_dir / setup["portfolioFile"])
    fixings = _regular(input_dir / setup["fixingDataFile"])
    source_paths = {key: _regular(input_dir / setup[key]) for key in
                    ("curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile", "pricingEnginesFile")}
    market_dir = source_paths["curveConfigFile"].parent
    required = {"curveConfigFile": "curveconfig.xml", "conventionsFile": "conventions.xml",
                "marketDataFile": "market_20160205.txt", "marketConfigFile": "todaysmarket.xml",
                "pricingEnginesFile": "pricingengine.xml"}
    if any(source_paths[key] != market_dir / name for key, name in required.items()) or \
       fixings != market_dir / "fixings_20160205.txt":
        raise ValueError("declared historical swap market sources differ from the supported closure")
    engines = ET.parse(source_paths["pricingEnginesFile"]).getroot()
    swap = engines.find("./Product[@type='Swap']")
    if (engines.tag != "PricingEngines" or swap is None
            or (swap.findtext("Model"), swap.findtext("Engine")) !=
            ("DiscountedCashflows", "DiscountingSwapEngine")
            or any((section is not None and (list(section) or (section.text or "").strip()))
                   for section in (swap.find("ModelParameters"), swap.find("EngineParameters")))):
        raise ValueError("unsupported historical swap pricing engine")
    portfolio_root = ET.parse(portfolio).getroot()
    legs = parse_example51_portfolio(portfolio.read_text())
    trade_ids = {leg.trade_id for leg in legs}
    if (len(legs) != 4 or len(trade_ids) != 2
            or any(sum(leg.trade_id == trade_id for leg in legs) != 2 for trade_id in trade_ids)
            or {leg.terms.index_name for leg in legs} != {None, "EUR-EURIBOR-6M", "EUR-EONIA"}):
        raise ValueError("historical EUR closure requires two fixed/floating swap trades")
    counterparties = []
    for trade in portfolio_root.findall("./Trade"):
        trade_id = trade.get("id")
        cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
        netting = (trade.findtext("./Envelope/NettingSetId") or "").strip()
        if not trade_id or not cp or not netting:
            raise ValueError("historical swap trade envelope must identify counterparty and netting set")
        counterparties.append((trade_id, cp, netting))
    if len(counterparties) != 2 or {name for name, _, _ in counterparties} != {leg.trade_id for leg in legs}:
        raise ValueError("historical swap trade envelope and legs differ")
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
        raise ValueError("historical EUR swaps require EUR NPV and cashflow analytics")
    sources = (("ore.xml", path), ("portfolio", portfolio), ("fixings", fixings),
               *((key, source_paths[key]) for key in sorted(source_paths)))
    return HistoricalSwapRequest(asof, base, legs, tuple(counterparties), input_dir,
                                 output_dir, market_dir, portfolio, fixings, reports,
                                 path, sources)
