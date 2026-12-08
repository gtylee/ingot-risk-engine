"""Bounded reader for the raw ORE USD cap/floor Exposure source.

This adapter accepts only the declared source shape and returns resolved
product contracts plus raw market selectors and provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_source import require_static_simulation_volatility
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.products.capfloor import CapFloorContract


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text) if "-" in text else date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid ORE date {text!r}") from exc


def _one(node: ET.Element, path: str) -> str:
    values = node.findall(path)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise ValueError(f"exactly one nonempty {path} is required")
    return values[0].text.strip()


def _fields(node: ET.Element, expected: set[str], label: str) -> None:
    tags = [child.tag for child in node]
    if len(tags) != len(expected) or set(tags) != expected:
        raise ValueError(f"unsupported or duplicate {label} fields")


@dataclass(frozen=True, slots=True, kw_only=True)
class RawUsdCapFloorTrade(CapFloorContract):
    counterparty: str
    netting_set: str
    payer: bool

    def __post_init__(self):
        super(RawUsdCapFloorTrade, self).__post_init__()
        if not self.counterparty or not self.netting_set or not isinstance(self.payer, bool):
            raise ValueError("trade envelope and payer direction are required")


@dataclass(frozen=True, slots=True)
class RawUsdCapFloorCase:
    asof: date
    pricing_market: str
    vol_curve_id: str
    vol_type: str
    index: str
    discount_curve_id: str
    pricing_discount_curve_id: str
    projection_curve_id: str
    vol_mapping_id: str
    input_type: str
    settlement_days: int
    interpolation_method: str
    expiries: tuple[str, ...]
    strikes: tuple[float, ...]
    selected_quote_count: int
    trades: tuple[RawUsdCapFloorTrade, ...]
    source_paths: tuple[Path, Path, Path, Path, Path, Path]
    source_sha256: tuple[str, str, str, str, str, str]


def read_capfloor_vol_decay(case: RawUsdCapFloorCase) -> tuple[Path, str]:
    """Resolve the selected source simulation config and vol decay mode."""
    ore_path = case.source_paths[0]
    root = ET.parse(ore_path).getroot()
    analytics = root.findall("./Analytics/Analytic[@type='simulation']")
    if len(analytics) != 1:
        raise ValueError("one selected simulation analytic is required for cap/floor vol decay")
    analytic = analytics[0]
    active = analytic.findall("./Parameter[@name='active']")
    selected = analytic.findall("./Parameter[@name='simulationConfigFile']")
    if (len(active) != 1 or (active[0].text or "").strip().upper() != "Y"
            or len(selected) != 1 or not (selected[0].text or "").strip()):
        raise ValueError("active simulation analytic must select one simulation config")
    filename = (selected[0].text or "").strip()
    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("simulationConfigFile must be a file in the selected raw Input directory")
    simulation_path = (ore_path.parent / filename).resolve()
    if simulation_path.parent != ore_path.parent.resolve() or not simulation_path.is_file():
        raise ValueError("selected simulation config must resolve within the raw Input directory")
    simulation = ET.parse(simulation_path).getroot()
    market = simulation.find("./Market")
    if market is None:
        raise ValueError("Simulation/Market is required for cap/floor volatility")
    vol_group = require_static_simulation_volatility(market, "CapFloorVolatilities")
    if vol_group is None:
        raise ValueError("one cap/floor volatility simulation config is required")
    decay_nodes = vol_group.findall("./ReactionToTimeDecay")
    if len(decay_nodes) != 1 or not (decay_nodes[0].text or "").strip():
        raise ValueError("one explicit cap/floor ReactionToTimeDecay is required")
    return simulation_path, (decay_nodes[0].text or "").strip()


def assert_raw_capfloor_sources_unchanged(case: RawUsdCapFloorCase) -> None:
    """Reject stale typed contracts after any selected raw input changes."""
    if len(case.source_paths) != len(case.source_sha256):
        raise ValueError("raw cap/floor source identity is incomplete")
    for path, expected in zip(case.source_paths, case.source_sha256):
        try:
            actual = sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"raw cap/floor source is unavailable: {path.name}") from exc
        if actual != expected:
            raise ValueError(f"raw cap/floor source changed after contract compilation: {path.name}")


def read_raw_usd_capfloor_case(ore_xml: Path) -> RawUsdCapFloorCase:
    """Read only original-like deterministic selectors; fail on changed economics."""
    ore_xml = Path(ore_xml).resolve()
    root = ET.parse(ore_xml).getroot()
    if root.tag != "ORE":
        raise ValueError("ORE root required")
    setup = root.find("Setup")
    markets = root.find("Markets")
    if setup is None or markets is None:
        raise ValueError("Setup and Markets required")
    def params(node):
        result = {}
        for child in node.findall("Parameter"):
            name = child.get("name")
            if not name or name in result:
                raise ValueError(f"duplicate or empty ORE parameter {name!r}")
            result[name] = (child.text or "").strip()
        return result
    p, m = params(setup), params(markets)
    asof = _date(p["asofDate"])
    if m.get("pricing") != "xois_eur":
        raise ValueError("original cap/floor pricing market selector must be xois_eur")
    input_name = p.get("inputPath", "Input")
    if input_name != "Input" or ore_xml.parent.name != "Input":
        raise ValueError("bounded raw cap/floor inputPath must be Input")
    input_dir = ore_xml.parent
    def selected_path(name: str, *, shared: bool = False) -> Path:
        value = p[name]
        allowed_prefix = "../../Input/" if shared else ""
        if shared:
            if (not value.startswith(allowed_prefix) or "/" in value[len(allowed_prefix):]
                    or "\\" in value):
                raise ValueError(f"unsupported {name} path")
            target = input_dir.parents[1] / "Input" / value[len(allowed_prefix):]
            allowed_root = input_dir.parents[1] / "Input"
        else:
            if "/" in value or "\\" in value or value in {"", ".", ".."}:
                raise ValueError(f"unsupported {name} path")
            target, allowed_root = input_dir / value, input_dir
        result = target.resolve()
        if result.parent != allowed_root.resolve() or not result.is_file():
            raise ValueError(f"{name} must resolve to one existing raw Input file")
        return result
    portfolio = selected_path("portfolioFile")
    config = selected_path("curveConfigFile", shared=True)
    market_config = selected_path("marketConfigFile", shared=True)
    market_data = selected_path("marketDataFile", shared=True)
    engines = selected_path("pricingEnginesFile", shared=True)
    eroot = ET.parse(engines).getroot()
    products = eroot.findall("./Product[@type='CapFloor']")
    if len(products) != 1 or (_one(products[0], "Model"), _one(products[0], "Engine")) != ("IborCapModel", "IborCapEngine"):
        raise ValueError("unsupported selected CapFloor pricing engine")
    product = products[0]
    if any(list(product.find(x)) or (product.find(x).text or "").strip()
           for x in ("ModelParameters", "EngineParameters") if product.find(x) is not None):
        raise ValueError("selected CapFloor engine parameters are unsupported")
    troot = ET.parse(market_config).getroot()
    selected_config = troot.findall("./Configuration[@id='xois_eur']")
    if len(selected_config) != 1:
        raise ValueError("one xois_eur market configuration is required")
    config_node = selected_config[0]
    if (_one(config_node, "DiscountingCurvesId"),
        _one(config_node, "IndexForwardingCurvesId")) != ("xois_eur", "default"):
        raise ValueError("unsupported selected discount/projection mapping IDs")
    vol_mapping_id = config_node.findtext("CapFloorVolatilitiesId")
    if vol_mapping_id is not None and vol_mapping_id.strip() != "default":
        raise ValueError("unsupported CapFloorVolatilitiesId")
    discount_nodes = troot.findall("./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='USD']")
    projection_nodes = troot.findall("./IndexForwardingCurves[@id='default']/Index[@name='USD-LIBOR-3M']")
    if len(discount_nodes) != 1 or (discount_nodes[0].text or "").strip() != "Yield/USD/USD-IN-EUR":
        raise ValueError("unsupported selected USD trade discount mapping")
    if len(projection_nodes) != 1 or (projection_nodes[0].text or "").strip() != "Yield/USD/USD3M":
        raise ValueError("unsupported selected USD-LIBOR-3M projection mapping")
    market_vol = troot.find("./CapFloorVolatilities[@id='default']/CapFloorVolatility[@currency='USD']")
    if len(troot.findall("./CapFloorVolatilities[@id='default']/CapFloorVolatility[@currency='USD']")) != 1 or market_vol is None or (market_vol.text or "").strip() != "CapFloorVolatility/USD/USD_CF_N":
        raise ValueError("unsupported selected USD cap/floor volatility mapping")
    croot = ET.parse(config).getroot()
    entries = [x for x in croot.findall(".//CapFloorVolatility") if x.findtext("CurveId") == "USD_CF_N"]
    if len(entries) != 1:
        raise ValueError("one USD_CF_N cap/floor configuration is required")
    c = entries[0]
    for field in ("InputType", "SettlementDays", "InterpolationMethod"):
        if c.find(field) is not None:
            raise ValueError(f"unsupported explicit USD cap/floor {field}")
    _fields(c, {"CurveId", "CurveDescription", "VolatilityType", "Extrapolation",
                "IncludeAtm", "DayCounter", "Calendar", "BusinessDayConvention",
                "Tenors", "Strikes", "IborIndex", "DiscountCurve"},
            "USD cap/floor volatility configuration")
    expected = {"VolatilityType": "Normal", "Extrapolation": "Linear", "IncludeAtm": "FALSE",
                "DayCounter": "Actual/365 (Fixed)", "Calendar": "UK",
                "BusinessDayConvention": "Following", "IborIndex": "USD-LIBOR-3M",
                "DiscountCurve": "Yield/USD/USD1D"}
    for field, value in expected.items():
        if _one(c, field) != value:
            raise ValueError(f"unsupported USD cap/floor {field}")
    expiries = tuple(x.strip() for x in _one(c, "Tenors").split(","))
    strike_text = tuple(x.strip() for x in _one(c, "Strikes").split(","))
    strikes = tuple(float(x) for x in strike_text)
    if len(set(expiries)) != len(expiries) or len(set(strikes)) != len(strikes):
        raise ValueError("duplicate USD cap/floor expiry or strike")
    quotes = set()
    for line in market_data.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].startswith("CAPFLOOR/RATE_NVOL/USD/"):
            if parts[0] != asof.strftime("%Y%m%d") or not isfinite(float(parts[2])):
                raise ValueError("invalid selected USD normal-vol quote")
            if parts[1] in quotes:
                raise ValueError(f"duplicate USD normal-vol quote {parts[1]}")
            quotes.add(parts[1])
    selected = {f"CAPFLOOR/RATE_NVOL/USD/{tenor}/3M/0/0/{strike}"
                for tenor in expiries for strike in strike_text}
    if not selected <= quotes:
        raise ValueError(f"missing {len(selected - quotes)} selected USD normal-vol quotes")
    trades = []
    for trade in ET.parse(portfolio).getroot().findall("Trade"):
        if _one(trade, "TradeType") != "CapFloor":
            raise ValueError("non-cap/floor trade in selected portfolio")
        data = trade.find("CapFloorData")
        if data is None:
            raise ValueError("unsupported CapFloorData fields")
        _fields(data, {"LongShort", "LegData", "Caps", "Floors"}, "CapFloorData")
        leg = data.find("LegData")
        if leg is None:
            raise ValueError("unsupported cap/floor leg fields")
        _fields(leg, {"LegType", "Payer", "Currency", "DayCounter",
                      "PaymentConvention", "Notionals", "ScheduleData", "FloatingLegData"},
                "cap/floor leg")
        if (_one(leg, "LegType"), _one(leg, "Currency"), _one(leg, "DayCounter"),
            _one(leg, "PaymentConvention")) != ("Floating", "USD", "ACT/360", "MF"):
            raise ValueError("unsupported cap/floor leg convention")
        schedule_data = leg.find("ScheduleData")
        if schedule_data is None:
            raise ValueError("one cap/floor ScheduleData/Rules block is required")
        _fields(schedule_data, {"Rules"}, "cap/floor ScheduleData")
        rules = schedule_data.find("Rules")
        floating = leg.find("FloatingLegData")
        if rules is None or floating is None:
            raise ValueError("schedule and floating leg are required")
        _fields(rules, {"StartDate", "EndDate", "Tenor", "Calendar",
                        "Convention", "TermConvention", "Rule", "EndOfMonth",
                        "FirstDate", "LastDate"}, "cap/floor schedule")
        _fields(floating, {"Index", "Spreads", "IsInArrears", "FixingDays"},
                "floating leg")
        if (_one(rules, "Tenor"), _one(rules, "Calendar"), _one(rules, "Convention"),
            _one(rules, "TermConvention"), _one(rules, "Rule")) != ("3M", "US", "MF", "MF", "Forward"):
            raise ValueError("unsupported USD cap/floor schedule")
        if any((rules.findtext(x) or "").strip() for x in ("EndOfMonth", "FirstDate", "LastDate")):
            raise ValueError("unsupported cap/floor end-of-month or stub")
        if (_one(floating, "Index"), _one(floating, "FixingDays"),
            _one(floating, "IsInArrears")) != ("USD-LIBOR-3M", "2", "false"):
            raise ValueError("unsupported floating index or fixing convention")
        if float(_one(floating, "./Spreads/Spread")) != 0:
            raise ValueError("nonzero floating spread is unsupported")
        caps, floors = data.findall("./Caps/Cap"), data.findall("./Floors/Floor")
        if len(caps) > 1 or len(floors) > 1 or not (caps or floors) or any(x.attrib for x in (*caps, *floors)):
            raise ValueError("only constant cap/floor/collar strikes are supported")
        cap = float(caps[0].text) if caps else None
        floor = float(floors[0].text) if floors else None
        if any(not isfinite(x) for x in (cap, floor) if x is not None):
            raise ValueError("strikes must be finite")
        position = {"Long": 1, "Short": -1}.get(_one(data, "LongShort"))
        if position is None:
            raise ValueError("LongShort must be Long or Short")
        notionals = leg.findall("./Notionals/Notional")
        if len(notionals) != 1 or notionals[0].attrib:
            raise ValueError("one constant notional required")
        amount = float(notionals[0].text)
        if not isfinite(amount) or amount <= 0:
            raise ValueError("notional must be positive finite")
        envelope = trade.find("Envelope")
        if envelope is None:
            raise ValueError("trade Envelope required")
        payer_value = _one(leg, "Payer").strip().lower()
        if payer_value not in {"true", "false"}:
            raise ValueError("cap/floor Payer must be true or false")
        trades.append(RawUsdCapFloorTrade(
            trade_id=trade.get("id", ""),
            option_type="collar" if cap is not None and floor is not None else "cap" if cap is not None else "floor",
            position=position, start=_date(_one(rules, "StartDate")), end=_date(_one(rules, "EndDate")),
            notional=amount, cap_strike=cap, floor_strike=floor,
            currency="USD", index_name="USD-LIBOR-3M", tenor="3M",
            calendar=ql.UnitedStates(ql.UnitedStates.Settlement),
            index_calendar=make_index("USD-LIBOR-3M").fixingCalendar(),
            schedule_convention=ql.ModifiedFollowing, term_convention=ql.ModifiedFollowing,
            payment_convention=ql.ModifiedFollowing, schedule_rule=ql.DateGeneration.Forward,
            end_of_month=False, day_count=day_counter("ACT/360"), fixing_days=2,
            gearing=1.0, spread=0.0, counterparty=_one(envelope, "CounterParty"),
            netting_set=_one(envelope, "NettingSetId"), payer=payer_value == "true"))
    if not trades or len({x.trade_id for x in trades}) != len(trades):
        raise ValueError("selected portfolio must contain unique cap/floor trade IDs")
    sources = (ore_xml, portfolio, config, market_config, market_data, engines)
    return RawUsdCapFloorCase(asof, m["pricing"], "USD_CF_N", "Normal", "USD-LIBOR-3M",
                              "Yield/USD/USD1D", "Yield/USD/USD-IN-EUR", "Yield/USD/USD3M",
                              "default (implicit)", "TermVolatilities (implicit)", 0,
                              "BicubicSpline (implicit)", expiries, strikes, len(selected),
                              tuple(trades), sources,
                              tuple(sha256(path.read_bytes()).hexdigest() for path in sources))
