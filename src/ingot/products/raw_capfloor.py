"""Bounded raw ORE USD cap/floor/collar contract and QuantLib pricing adapter.

The original Exposure case also requests simulation and XVA. This module
reads only its deterministic product and quote selectors; it does not build
the source market or claim the original run's NPV/XVA output.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql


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


@dataclass(frozen=True, slots=True)
class RawUsdCapFloorTrade:
    trade_id: str
    option_type: str
    position: int
    start: date
    end: date
    notional: float
    cap_strike: float | None
    floor_strike: float | None
    counterparty: str
    netting_set: str

    def __post_init__(self):
        if not self.trade_id or not self.counterparty or not self.netting_set:
            raise ValueError("trade, counterparty and netting set IDs are required")
        if self.option_type not in {"cap", "floor", "collar"} or self.position not in {-1, 1}:
            raise ValueError("unsupported cap/floor type or position")
        if (self.option_type == "cap") != (self.cap_strike is not None) and self.option_type != "collar":
            raise ValueError("cap strike does not match option type")
        if (self.option_type == "floor") != (self.floor_strike is not None) and self.option_type != "collar":
            raise ValueError("floor strike does not match option type")
        if self.option_type == "collar" and (self.cap_strike is None or self.floor_strike is None):
            raise ValueError("collar requires cap and floor strikes")
        if self.start >= self.end or not isfinite(self.notional) or self.notional <= 0:
            raise ValueError("trade dates/notional are invalid")
        if any(not isfinite(x) for x in (self.cap_strike, self.floor_strike) if x is not None):
            raise ValueError("strikes must be finite")


@dataclass(frozen=True, slots=True)
class RawUsdCapFloorCase:
    asof: date
    pricing_market: str
    vol_curve_id: str
    vol_type: str
    index: str
    discount_curve_id: str
    expiries: tuple[str, ...]
    strikes: tuple[float, ...]
    selected_quote_count: int
    trades: tuple[RawUsdCapFloorTrade, ...]
    source_paths: tuple[Path, Path, Path, Path, Path]


@dataclass(frozen=True, slots=True)
class RawCapFloorPrice:
    trade_id: str
    currency: str
    signed_npv: float
    unsigned_ql_npv: float
    source: str = "caller_supplied_ql_market"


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
    input_dir = ore_xml.parent
    portfolio = (input_dir / p["portfolioFile"]).resolve()
    config = (input_dir / p["curveConfigFile"]).resolve()
    market_config = (input_dir / p["marketConfigFile"]).resolve()
    market_data = (input_dir / p["marketDataFile"]).resolve()
    engines = (input_dir / p["pricingEnginesFile"]).resolve()
    eroot = ET.parse(engines).getroot()
    product = eroot.find("./Product[@type='CapFloor']")
    if product is None or (_one(product, "Model"), _one(product, "Engine")) != ("IborCapModel", "IborCapEngine"):
        raise ValueError("unsupported selected CapFloor pricing engine")
    if any(list(product.find(x)) or (product.find(x).text or "").strip()
           for x in ("ModelParameters", "EngineParameters") if product.find(x) is not None):
        raise ValueError("selected CapFloor engine parameters are unsupported")
    troot = ET.parse(market_config).getroot()
    market_vol = troot.find("./CapFloorVolatilities[@id='default']/CapFloorVolatility[@currency='USD']")
    if market_vol is None or (market_vol.text or "").strip() != "CapFloorVolatility/USD/USD_CF_N":
        raise ValueError("unsupported selected USD cap/floor volatility mapping")
    croot = ET.parse(config).getroot()
    entries = [x for x in croot.findall(".//CapFloorVolatility") if x.findtext("CurveId") == "USD_CF_N"]
    if len(entries) != 1:
        raise ValueError("one USD_CF_N cap/floor configuration is required")
    c = entries[0]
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
        if data is None or set(x.tag for x in data) != {"LongShort", "LegData", "Caps", "Floors"}:
            raise ValueError("unsupported CapFloorData fields")
        leg = data.find("LegData")
        if leg is None or set(x.tag for x in leg) != {"LegType", "Payer", "Currency", "DayCounter",
                                                   "PaymentConvention", "Notionals", "ScheduleData", "FloatingLegData"}:
            raise ValueError("unsupported cap/floor leg fields")
        if (_one(leg, "LegType"), _one(leg, "Currency"), _one(leg, "DayCounter"),
            _one(leg, "PaymentConvention")) != ("Floating", "USD", "ACT/360", "MF"):
            raise ValueError("unsupported cap/floor leg convention")
        rules = leg.find("./ScheduleData/Rules")
        floating = leg.find("FloatingLegData")
        if rules is None or floating is None:
            raise ValueError("schedule and floating leg are required")
        if set(x.tag for x in rules) != {"StartDate", "EndDate", "Tenor", "Calendar",
                                        "Convention", "TermConvention", "Rule", "EndOfMonth",
                                        "FirstDate", "LastDate"}:
            raise ValueError("unsupported cap/floor schedule fields")
        if set(x.tag for x in floating) != {"Index", "Spreads", "IsInArrears", "FixingDays"}:
            raise ValueError("unsupported floating leg fields")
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
        trades.append(RawUsdCapFloorTrade(trade.get("id", ""),
                       "collar" if cap is not None and floor is not None else "cap" if cap is not None else "floor",
                       position, _date(_one(rules, "StartDate")), _date(_one(rules, "EndDate")),
                       amount, cap, floor, _one(envelope, "CounterParty"), _one(envelope, "NettingSetId")))
    if not trades or len({x.trade_id for x in trades}) != len(trades):
        raise ValueError("selected portfolio must contain unique cap/floor trade IDs")
    return RawUsdCapFloorCase(asof, m["pricing"], "USD_CF_N", "Normal", "USD-LIBOR-3M",
                              "Yield/USD/USD1D", expiries, strikes, len(selected),
                              tuple(trades), (ore_xml, portfolio, config, market_config, market_data))


def price_raw_usd_capfloor(trade: RawUsdCapFloorTrade, *, asof: date,
                           discount_curve: ql.YieldTermStructureHandle,
                           forwarding_curve: ql.YieldTermStructureHandle,
                           optionlet_volatility: ql.OptionletVolatilityStructureHandle,
                           historical_fixings: dict[date, float]) -> RawCapFloorPrice:
    """Price a supplied market with QL; caller bears all market provenance."""
    q_asof = ql.Date(asof.day, asof.month, asof.year)
    try:
        discount_curve.currentLink()
        forwarding_curve.currentLink()
        optionlet_volatility.currentLink()
    except RuntimeError as exc:
        raise ValueError("discount, forwarding and optionlet-vol handles are required") from exc
    if (discount_curve.referenceDate() != q_asof or forwarding_curve.referenceDate() != q_asof
            or optionlet_volatility.referenceDate() != q_asof):
        raise ValueError("all supplied market references must equal asof")
    if any(day > asof or not isfinite(float(value)) for day, value in historical_fixings.items()):
        raise ValueError("historical_fixings must be finite and no later than asof")
    old = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    index = None
    added_fixings = False
    try:
        ql.Settings.instance().evaluationDate = q_asof
        ql.IborCoupon.createIndexedCoupons()
        calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
        start = ql.Date(trade.start.day, trade.start.month, trade.start.year)
        end = ql.Date(trade.end.day, trade.end.month, trade.end.year)
        schedule = ql.Schedule(start, end, ql.Period("3M"), calendar,
                               ql.ModifiedFollowing, ql.ModifiedFollowing,
                               ql.DateGeneration.Forward, False)
        index = ql.USDLibor(ql.Period("3M"), forwarding_curve)
        if historical_fixings and index.name() in ql.IndexManager.instance().histories():
            raise ValueError("pre-existing USD-LIBOR fixing history prevents isolated caller fixings")
        for day, value in historical_fixings.items():
            index.addFixing(ql.Date(day.day, day.month, day.year), float(value))
            added_fixings = True
        leg = ql.IborLeg([trade.notional], schedule, index, ql.Actual360(),
                         ql.ModifiedFollowing, [2], [1.], [0.],
                         withIndexedCoupons=True)
        if trade.option_type == "cap":
            instrument = ql.Cap(leg, [trade.cap_strike])
        elif trade.option_type == "floor":
            instrument = ql.Floor(leg, [trade.floor_strike])
        else:
            instrument = ql.Collar(leg, [trade.cap_strike], [trade.floor_strike])
        instrument.setPricingEngine(ql.BachelierCapFloorEngine(discount_curve,
                                                                optionlet_volatility))
        unsigned = float(instrument.NPV())
        if not isfinite(unsigned):
            raise ValueError("QuantLib cap/floor NPV is nonfinite")
        return RawCapFloorPrice(trade.trade_id, "USD", trade.position * unsigned, unsigned)
    finally:
        if added_fixings and index is not None:
            index.clearFixings()
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        ql.Settings.instance().evaluationDate = old
