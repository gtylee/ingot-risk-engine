"""Parse supported ORE trade contracts into immutable domain values."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.domain import CapFloorTrade, Swap, SwapLeg, Trade
from ingot.errors import UnsupportedInputError
from ingot.conventions.calendars import has_non_ore_us_calendar_spelling
from ingot.conventions.indices import resolve_index
from .ore_trade_validation import UnsupportedTradeTerm, validate_leg
from .ore_netting_identity import ore_netting_id
from .product_inputs.ore_fx_forward import is_eur_usd_deliverable, parse_fx_forward_data
from .product_inputs.ore_fx_swap import parse_fx_swap_data
from .ore_xml import _date_ore, _single_text, _xml

def _use_at_par_coupons(setup: ET.Element, name: str) -> bool:
    """Resolve an ORE coupon mode using InputParameters' pinned default."""
    rows = setup.findall(f"./Parameter[@name='{name}']")
    if len(rows) > 1:
        raise ValueError(f"duplicate {name} setting")
    if not rows:
        return True
    value = (rows[0].text or "").strip()
    true_values = {"Y", "YES", "TRUE", "True", "true", "1"}
    false_values = {"N", "NO", "FALSE", "False", "false", "0"}
    if value not in true_values | false_values:
        raise ValueError(f"unsupported {name} setting")
    return value in true_values


def _use_at_par_coupons_trades(setup: ET.Element) -> bool:
    """Resolve ORE's trade-coupon projection setting before engine dispatch."""
    return _use_at_par_coupons(setup, "useAtParCouponsTrades")


def _use_at_par_coupons_curves(setup: ET.Element) -> bool:
    """Resolve ORE's curve-helper projection setting before market assembly."""
    return _use_at_par_coupons(setup, "useAtParCouponsCurves")

def _parse_leg(node: ET.Element) -> SwapLeg:
    try:
        validate_leg(node)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    kind = _single_text(node, "./LegType", "leg type").lower()
    if kind not in {"fixed", "floating"}:
        raise UnsupportedInputError(f"unsupported swap leg type {kind!r}")
    if _single_text(node, "./Payer", "payer flag").lower() not in {"true", "false"}:
        raise ValueError("Payer must be true or false")
    payer = _single_text(node, "./Payer", "payer flag").lower() == "true"
    currency = _single_text(node, "./Currency", "currency").upper()

    notionals = node.findall("./Notionals/Notional")
    if len(notionals) != 1 or not notionals[0].text:
        raise UnsupportedInputError("only a single constant notional per leg is supported")
    notional = float(notionals[0].text)

    schedule = node.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("only rule-based schedules are supported")
    rule = _single_text(schedule, "./Rule", "schedule rule")
    if rule.lower() != "forward":
        raise UnsupportedInputError(f"unsupported schedule rule {rule!r}")
    if schedule.find("./FirstDate") is not None and (schedule.findtext("./FirstDate") or "").strip():
        raise UnsupportedInputError("stub first dates are not supported")
    if schedule.find("./LastDate") is not None and (schedule.findtext("./LastDate") or "").strip():
        raise UnsupportedInputError("stub last dates are not supported")
    if schedule.find("./EndOfMonth") is not None and (schedule.findtext("./EndOfMonth") or "").strip().lower() in {"true", "y", "1"}:
        raise UnsupportedInputError("end-of-month schedules are not supported in the initial slice")

    start = _date_ore(_single_text(schedule, "./StartDate", "schedule start"), "schedule start")
    end = _date_ore(_single_text(schedule, "./EndDate", "schedule end"), "schedule end")
    tenor = _single_text(schedule, "./Tenor", "schedule tenor")
    calendar = _single_text(schedule, "./Calendar", "schedule calendar")
    if has_non_ore_us_calendar_spelling(calendar):
        raise UnsupportedInputError(f"unsupported ORE swap ScheduleData/Rules/Calendar {calendar!r}")
    convention = _single_text(schedule, "./Convention", "schedule convention")
    term_convention = _single_text(schedule, "./TermConvention", "schedule term convention")
    day_count = _single_text(node, "./DayCounter", "day counter")
    payment_convention = _single_text(node, "./PaymentConvention", "payment convention")

    if kind == "fixed":
        rates = node.findall("./FixedLegData/Rates/Rate")
        if len(rates) != 1 or not rates[0].text:
            raise UnsupportedInputError("only a single constant fixed rate per leg is supported")
        rate = float(rates[0].text)
        index, spread = None, 0.0
    else:
        if (node.findtext("./FloatingLegData/IsInArrears") or "false").strip().lower() not in {"false", "n", "0"}:
            raise UnsupportedInputError("in-arrears floating coupons are not supported")
        index = _single_text(node, "./FloatingLegData/Index", "floating index")
        spreads = node.findall("./FloatingLegData/Spreads/Spread")
        if len(spreads) > 1:
            raise UnsupportedInputError("only a single constant spread per leg is supported")
        spread = float(spreads[0].text) if spreads and spreads[0].text else 0.0
        rate = None
    fixing_days_node = node.find("./FloatingLegData/FixingDays")
    fixing_days_explicit = (fixing_days_node is not None and bool((fixing_days_node.text or "").strip()))
    fixing_days_text = ((fixing_days_node.text or "2").strip()
                        if fixing_days_node is not None else "2")
    if kind == "fixed":
        fixing_days = 2
    else:
        fixing_days = int(fixing_days_text)

    return SwapLeg(payer, currency, notional, "fixed" if kind == "fixed" else "float",
                   start, end, tenor, calendar, convention, term_convention,
                   day_count, fixed_rate=rate, index=index, spread=spread,
                   fixing_days=fixing_days, fixing_days_explicit=fixing_days_explicit,
                   payment_convention=payment_convention)

def _parse_capfloor_components(trade: ET.Element, trade_id: str, cp: str, ns: str) -> tuple[CapFloorTrade, ...]:
    """Resolve each scalar option component once from the original source leg."""
    data = trade.find("./CapFloorData")
    if data is None:
        raise ValueError("CapFloor trade is missing CapFloorData")
    long_short = _single_text(data, "./LongShort", "cap/floor position").lower()
    if long_short not in {"long", "short"}:
        raise UnsupportedInputError(f"unsupported cap/floor position {long_short!r}")
    leg = data.find("./LegData")
    if leg is None or _single_text(leg, "./LegType", "cap/floor leg type").lower() != "floating":
        raise UnsupportedInputError("only single floating-leg caps and floors are supported")
    try:
        validate_leg(leg, capfloor=True)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    currency = _single_text(leg, "./Currency", "currency").upper()
    index_name=_single_text(leg,"./FloatingLegData/Index","floating index")
    try:
        overnight=resolve_index(index_name).overnight
    except ValueError:
        overnight=False
    flag=(leg.findtext("./FloatingLegData/IsInArrears") or ("true" if overnight else "false")).strip().lower()
    if flag not in {"true","false","y","n","1","0"}:
        raise UnsupportedInputError("invalid cap/floor IsInArrears flag")
    arrears=flag in {"true","y","1"}
    if arrears!=overnight:
        raise UnsupportedInputError("only in-arrears overnight or in-advance term cap/floor coupons are supported")
    caps = data.findall("./Caps/Cap")
    floors = data.findall("./Floors/Floor")
    if not (caps or floors) or len(caps) > 1 or len(floors) > 1:
        raise UnsupportedInputError("a cap/floor trade must contain at most one scalar cap and floor strike")
    choices = tuple((kind, node) for kind, nodes in (("cap", caps), ("floor", floors))
                    for node in nodes)
    if any(not node.text or node.attrib or len(node) for _, node in choices):
        raise UnsupportedInputError("only undated scalar cap/floor strikes are supported")
    notional_nodes = leg.findall("./Notionals/Notional")
    if len(notional_nodes) != 1 or not notional_nodes[0].text:
        raise UnsupportedInputError("only a single constant cap/floor notional is supported")
    schedule = leg.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("cap/floor schedules must use explicit rule-based dates")
    if _single_text(schedule, "./Rule", "schedule rule").lower() != "forward":
        raise UnsupportedInputError("only forward cap/floor schedules are supported")
    if any((schedule.findtext(f"./{name}") or "").strip() for name in ("FirstDate", "LastDate")):
        raise UnsupportedInputError("cap/floor stub dates are not supported")
    if (schedule.findtext("./EndOfMonth") or "false").strip().lower() in {"true", "y", "1"}:
        raise UnsupportedInputError("end-of-month cap/floor schedules are not supported")
    convention = _single_text(schedule, "./Convention", "schedule convention")
    if _single_text(leg, "./PaymentConvention", "payment convention").upper() != convention.upper():
        raise UnsupportedInputError("separate cap/floor payment convention is not supported")
    floating = leg.find("./FloatingLegData")
    assert floating is not None
    spreads = floating.findall("./Spreads/Spread")
    if len(spreads) > 1:
        raise UnsupportedInputError("only a single constant cap/floor spread is supported")
    gearing_nodes = floating.findall("./Gearings/Gearing")
    if len(gearing_nodes) > 1:
        raise UnsupportedInputError("only a single constant cap/floor gearing is supported")
    fixing_days_node = floating.find("./FixingDays")
    fixing_days_explicit = (fixing_days_node is not None and bool((fixing_days_node.text or "").strip()))
    return tuple(CapFloorTrade(
        trade_id, cp, ns, currency, _single_text(floating, "./Index", "floating index"),
        kind, 1.0 if long_short == "long" else -1.0,
        float(notional_nodes[0].text), float(option_node.text),
        float(spreads[0].text) if spreads and spreads[0].text else 0.0,
        float(gearing_nodes[0].text) if gearing_nodes and gearing_nodes[0].text else 1.0,
        _date_ore(_single_text(schedule, "./StartDate", "schedule start"), "schedule start"),
        _date_ore(_single_text(schedule, "./EndDate", "schedule end"), "schedule end"),
        _single_text(schedule, "./Tenor", "schedule tenor"),
        _single_text(schedule, "./Calendar", "schedule calendar"), convention,
        _single_text(schedule, "./TermConvention", "term convention"),
        _single_text(leg, "./DayCounter", "coupon day counter"),
        _single_text(leg, "./DayCounter", "index day counter"),
        int((fixing_days_node.text or "2").strip()) if fixing_days_node is not None else 2,
        fixing_days_explicit, arrears,
    ) for kind, option_node in choices)


def _parse_capfloor(trade: ET.Element, trade_id: str, cp: str, ns: str) -> CapFloorTrade:
    components = _parse_capfloor_components(trade, trade_id, cp, ns)
    if len(components) != 1:
        raise UnsupportedInputError("a cap/floor trade must contain exactly one cap or floor strike")
    return components[0]


def _parse_portfolio(path: Path, *, trade_ids: tuple[str, ...] | None = None,
                     conventions_file: Path | None = None,
                     allow_empty: bool = False,
                     allow_single_fixed: bool = False) -> tuple[Trade, ...]:
    root = _xml(path)
    return _parse_portfolio_document(root, trade_ids=trade_ids,
                                     conventions_file=conventions_file,
                                     allow_empty=allow_empty,
                                     allow_single_fixed=allow_single_fixed)


def _parse_portfolio_document(root: ET.Element, *, trade_ids: tuple[str, ...] | None = None,
                              conventions_file: Path | None = None,
                              allow_empty: bool = False,
                              allow_single_fixed: bool = False) -> tuple[Trade, ...]:
    if root.tag != "Portfolio":
        raise UnsupportedInputError("portfolio root must be <Portfolio>")
    selected_ids = None if trade_ids is None else tuple(trade_ids)
    if selected_ids is not None:
        if ((not selected_ids and not allow_empty) or any(not isinstance(item, str) or not item.strip()
                                    for item in selected_ids)
                or len(set(selected_ids)) != len(selected_ids)):
            raise UnsupportedInputError("trade_ids must be unique non-empty portfolio identifiers")
        source_ids = tuple(trade.get("id", "") for trade in root.findall("./Trade"))
        if len(set(source_ids)) != len(source_ids):
            raise UnsupportedInputError("portfolio contains duplicate trade identifiers")
        missing = set(selected_ids).difference(source_ids)
        if missing:
            raise UnsupportedInputError(f"selected portfolio trade is missing: {sorted(missing)[0]!r}")
    trades: list[Trade] = []
    for trade in root.findall("./Trade"):
        trade_id = trade.attrib.get("id", "")
        if selected_ids is not None and trade_id not in selected_ids:
            continue
        envelope = trade.find("./Envelope")
        cp = _single_text(envelope, "./CounterParty", "counterparty") if envelope is not None else "UNKNOWN"
        ns = "UNKNOWN"
        if envelope is not None:
            ns = (ore_netting_id(envelope) if envelope.find("./NettingSetDetails") is not None
                  else (envelope.findtext("./NettingSetId") or cp).strip())
        kind = _single_text(trade, "./TradeType", "trade type").lower()
        if kind == "swap":
            data = trade.find("./SwapData")
            if data is None:
                raise ValueError("Swap trade is missing SwapData")
            legs = tuple(_parse_leg(leg) for leg in data.findall("./LegData"))
            if allow_single_fixed and len(legs) == 1:
                if (legs[0].leg_type != "fixed" or data.attrib
                        or len(data) != 1 or any(
                            child.tag not in {"Envelope", "TradeType", "SwapData"}
                            for child in trade)):
                    raise UnsupportedInputError(
                        "ordinary single-leg Swap requires one plain fixed coupon leg")
                trades.append(Swap(trade_id, cp, ns, legs))
                continue
            if len(legs) != 2 or {leg.leg_type for leg in legs} != {"fixed", "float"}:
                raise UnsupportedInputError("supported Swap requires exactly one fixed and one floating leg")
            if len({(leg.currency, leg.start, leg.end, leg.notional) for leg in legs}) != 1:
                raise UnsupportedInputError("swap legs must share currency, dates, and constant notional")
            trades.append(Swap(trade_id, cp, ns, legs))
        elif kind == "fxforward":
            data = trade.find("./FxForwardData")
            if data is None:
                raise ValueError("FxForward trade is missing FxForwardData")
            trades.append(parse_fx_forward_data(
                data, trade_id=trade_id, counterparty=cp, netting_set=ns,
                conventions_file=conventions_file))
        elif kind == "fxswap":
            data = trade.find("./FxSwapData")
            if data is None:
                raise ValueError("FxSwap trade is missing FxSwapData")
            trades.append(parse_fx_swap_data(
                data, trade_id=trade_id, counterparty=cp, netting_set=ns))
        elif kind == "capfloor":
            trades.append(_parse_capfloor(trade, trade_id, cp, ns))
        else:
            raise UnsupportedInputError(f"unsupported trade type {kind!r}; supported types are Swap, FxForward, FxSwap and CapFloor")
    single_fixed = sum(isinstance(trade, Swap) and len(trade.legs) == 1 for trade in trades)
    if (single_fixed and single_fixed != len(trades)
            and not (single_fixed == 1 and len(trades) == 2
                     and any(is_eur_usd_deliverable(trade) for trade in trades))):
        raise UnsupportedInputError("ordinary single-fixed-leg swaps require a fixed-leg-only portfolio")
    if selected_ids is not None and {trade.trade_id for trade in trades} != set(selected_ids):
        raise UnsupportedInputError("selected portfolio trades could not be parsed")
    return tuple(trades)
