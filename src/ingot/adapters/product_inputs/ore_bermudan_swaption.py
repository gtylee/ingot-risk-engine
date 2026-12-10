"""Bounded adapter for ORE CallableSwapData with simple fixed/Ibor legs.

Supports rules-based fixed and floating schedules, scheduled notionals/rates,
one explicit Ibor index, physical European or Bermudan exercise, and ORE
ExerciseFees. A single European date uses the same one-event Gaussian engine.
Calendar, day-counter and index construction are caller-resolved dependencies.
Other CallableSwapData features fail closed.
"""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Callable
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.products.bermudan_swaption import (
    BermudanSwaptionSpec,
    BermudanUnderlying,
    ExerciseFee,
)


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError as exc:
        raise ValueError(f"unsupported ORE date {text!r}; expected YYYY-MM-DD") from exc


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _child(node: ET.Element, name: str, *, required: bool = True) -> ET.Element | None:
    matches = node.findall(name)
    if len(matches) > 1 or (required and not matches):
        raise ValueError(f"ORE {node.tag} requires exactly one {name}")
    return matches[0] if matches else None


def _text(node: ET.Element, name: str, *, required: bool = True, default: str = "") -> str:
    child = _child(node, name, required=required)
    if child is None:
        return default
    value = (child.text or "").strip()
    if required and not value:
        raise ValueError(f"ORE {node.tag}/{name} must not be empty")
    return value


def _only_children(node: ET.Element, allowed: set[str]) -> None:
    unknown = sorted({child.tag for child in node if child.tag not in allowed})
    if unknown:
        raise ValueError(f"unsupported ORE {node.tag} fields: {', '.join(unknown)}")


def _bool(value: str) -> bool:
    values = {"Y": True, "YES": True, "TRUE": True, "1": True,
              "N": False, "NO": False, "FALSE": False, "0": False}
    try:
        return values[value.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE boolean {value!r}") from exc


def _bdc(value: str) -> int:
    table = {
        "F": ql.Following, "FOLLOWING": ql.Following,
        "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
        "MODIFIED FOLLOWING": ql.ModifiedFollowing, "MODFOLLOWING": ql.ModifiedFollowing,
        "P": ql.Preceding, "PRECEDING": ql.Preceding,
        "MP": ql.ModifiedPreceding, "MODIFIEDPRECEDING": ql.ModifiedPreceding,
        "MODIFIED PRECEDING": ql.ModifiedPreceding,
        "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted, "INDIFF": ql.Unadjusted,
        "NONE": ql.Unadjusted,
        "HMMF": ql.HalfMonthModifiedFollowing,
        "HALFMONTHMODIFIEDFOLLOWING": ql.HalfMonthModifiedFollowing,
        "NEAREST": ql.Nearest,
    }
    try:
        return table[value.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE business-day convention {value!r}") from exc


def _calendar(name: str, resolver: Callable[[str], ql.Calendar]) -> ql.Calendar:
    try:
        result = resolver(name)
    except Exception as exc:
        raise ValueError(f"ORE calendar {name!r} is not resolved by the supplied registry") from exc
    if not isinstance(result, ql.Calendar):
        raise ValueError(f"calendar resolver did not resolve ORE calendar {name!r}")
    return result


def _schedule(leg: ET.Element, calendar_resolver: Callable[[str], ql.Calendar]) -> ql.Schedule:
    data = _child(leg, "ScheduleData")
    assert data is not None
    _only_children(data, {"Rules"})
    rules = _child(data, "Rules")
    assert rules is not None
    allowed = {"StartDate", "EndDate", "Tenor", "Calendar", "Convention", "TermConvention",
               "Rule", "EndOfMonth", "FirstDate", "LastDate"}
    _only_children(rules, allowed)
    start, end = _date(_text(rules, "StartDate")), _date(_text(rules, "EndDate"))
    tenor_text = _text(rules, "Tenor")
    if tenor_text == "1T":
        raise ValueError("ORE one-time schedule tenor is unsupported for Bermudan swap coupons")
    try:
        tenor = ql.Period(tenor_text)
    except RuntimeError as exc:
        raise ValueError(f"unsupported ORE schedule tenor {tenor_text!r}") from exc
    if tenor.length() <= 0:
        raise ValueError("ORE coupon schedule tenor must be positive")
    calendar = _calendar(_text(rules, "Calendar"), calendar_resolver)
    convention = _bdc(_text(rules, "Convention", required=False, default="ModifiedFollowing"))
    term_text = _text(rules, "TermConvention", required=False, default="")
    term_convention = _bdc(term_text) if term_text else convention
    rule_text = _text(rules, "Rule", required=False, default="Forward")
    rules_map = {"FORWARD": ql.DateGeneration.Forward, "BACKWARD": ql.DateGeneration.Backward}
    try:
        rule = rules_map[rule_text.upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE schedule generation rule {rule_text!r}") from exc
    eom_text = _text(rules, "EndOfMonth", required=False, default="")
    end_of_month = _bool(eom_text) if eom_text else False
    first_text = _text(rules, "FirstDate", required=False, default="")
    last_text = _text(rules, "LastDate", required=False, default="")
    if (first_text and not last_text) or (last_text and not first_text):
        raise ValueError("ORE stub schedules need both FirstDate and LastDate in this adapter")
    first = _ql_date(_date(first_text)) if first_text else ql.Date()
    last = _ql_date(_date(last_text)) if last_text else ql.Date()
    return ql.Schedule(_ql_date(start), _ql_date(end), tenor, calendar, convention,
                       term_convention, rule, end_of_month, first, last)


def _scheduled_values(container: ET.Element | None, item_name: str, schedule: ql.Schedule,
                      default: float | None = None) -> tuple[float, ...]:
    count = len(schedule) - 1
    if container is None:
        if default is None:
            raise ValueError(f"ORE {item_name} values are required")
        return (default,) * count
    _only_children(container, {item_name})
    nodes = container.findall(item_name)
    if not nodes:
        if default is None:
            raise ValueError(f"ORE {item_name} values are required")
        return (default,) * count
    values, starts = [], []
    for node in nodes:
        if set(node.attrib) - {"startDate"}:
            raise ValueError(f"unsupported ORE {item_name} attributes")
        try:
            value = float((node.text or "").strip())
        except ValueError as exc:
            raise ValueError(f"ORE {item_name} must contain numeric values") from exc
        if not isfinite(value):
            raise ValueError(f"ORE {item_name} must contain finite values")
        values.append(value)
        raw_start = node.get("startDate")
        starts.append(_date(raw_start) if raw_start else None)
    if len(values) == 1:
        return (values[0],) * count
    if all(start is None for start in starts):
        if len(values) > count:
            raise ValueError(f"ORE {item_name} count exceeds coupon schedule length")
        return tuple(values + [values[-1]] * (count - len(values)))
    if starts[0] is not None or any(start is None for start in starts[1:]):
        raise ValueError(f"dated ORE {item_name} values need an undated base then dated changes")
    adjusted = [schedule.calendar().adjust(_ql_date(start), schedule.businessDayConvention())
                for start in starts[1:]]
    if any(left >= right for left, right in zip(adjusted, adjusted[1:])):
        raise ValueError(f"ORE {item_name} start dates must be strictly increasing after adjustment")
    result, current, cursor = [], values[0], 0
    for i in range(count):
        while cursor < len(adjusted) and schedule[i] >= adjusted[cursor]:
            cursor += 1
            current = values[cursor]
        result.append(current)
    return tuple(result)


def _leg(leg: ET.Element, *, calendar_resolver: Callable[[str], ql.Calendar],
         day_counter_resolver: Callable[[str], ql.DayCounter],
         index_resolver: Callable[[str], ql.IborIndex] | None = None) -> dict:
    kind = _text(leg, "LegType")
    if kind not in {"Fixed", "Floating"}:
        raise ValueError("CallableSwapData supports exactly one Fixed and one Floating leg")
    nested_name = "FixedLegData" if kind == "Fixed" else "FloatingLegData"
    outer_allowed = {"LegType", "Payer", "Currency", "Notionals", "DayCounter",
                     "PaymentConvention", "PaymentLag", "PaymentCalendar",
                     "ScheduleData", nested_name}
    _only_children(leg, outer_allowed)
    nested = _child(leg, nested_name)
    assert nested is not None
    nested_allowed = {"Rates"} if kind == "Fixed" else {"Index", "Spreads", "Gearings"}
    _only_children(nested, nested_allowed)
    schedule = _schedule(leg, calendar_resolver)
    notionals = _scheduled_values(_child(leg, "Notionals"), "Notional", schedule)
    day_counter_name = _text(leg, "DayCounter")
    day_counter = day_counter_resolver(day_counter_name)
    if not isinstance(day_counter, ql.DayCounter):
        raise ValueError(f"day-counter resolver did not resolve {day_counter_name!r}")
    payment = _bdc(_text(leg, "PaymentConvention"))
    if any(schedule.calendar().adjust(schedule[i], payment) != schedule[i]
           for i in range(1, len(schedule))):
        raise ValueError("leg payment convention would move a resolved ORE coupon payment date")
    payment_calendar_name = _text(leg, "PaymentCalendar", required=False, default="")
    payment_calendar = (_calendar(payment_calendar_name, calendar_resolver)
                        if payment_calendar_name else None)
    result = {"kind": kind, "schedule": schedule, "notionals": notionals,
              "day_counter": day_counter, "payment": payment,
              "payment_lag": _payment_lag_days(leg),
              "payment_calendar": payment_calendar,
              "currency": _text(leg, "Currency"), "payer": _bool(_text(leg, "Payer"))}
    if kind == "Fixed":
        result["rates"] = _scheduled_values(_child(nested, "Rates"), "Rate", schedule)
    else:
        if index_resolver is None:
            raise ValueError("an explicit ORE floating-index resolver is required")
        index_name = _text(nested, "Index")
        index = index_resolver(index_name)
        if not isinstance(index, ql.IborIndex):
            raise ValueError(f"index resolver did not resolve ORE Ibor index {index_name!r}")
        result["index"] = index
        result["index_name"] = index_name
        result["gearings"] = _scheduled_values(_child(nested, "Gearings", required=False),
                                                "Gearing", schedule, 1.0)
        result["spreads"] = _scheduled_values(_child(nested, "Spreads", required=False),
                                               "Spread", schedule, 0.0)
    return result


def _period_days(parent: ET.Element, name: str) -> int:
    raw = _text(parent, name, required=False, default="")
    if not raw:
        return 0
    try:
        period = ql.Period(raw)
    except RuntimeError as exc:
        raise ValueError(f"unsupported ORE period {raw!r}") from exc
    if period.units() != ql.Days or period.length() < 0:
        raise ValueError(f"ORE {name} supports only nonnegative day periods")
    return period.length()


def _payment_lag_days(leg: ET.Element) -> int:
    """Resolve ORE's supported natural or day/week business-day lag."""
    raw = _text(leg, "PaymentLag", required=False, default="").upper()
    if not raw:
        return 0
    if raw.isdecimal():
        return int(raw)
    try:
        period = ql.Period(raw)
    except RuntimeError as exc:
        raise ValueError(f"unsupported ORE payment lag {raw!r}") from exc
    if period.length() < 0:
        raise ValueError("ORE payment lag must be nonnegative")
    if period.units() == ql.Days:
        return period.length()
    if period.units() == ql.Weeks:
        return 7 * period.length()
    raise ValueError("ORE payment lag supports day and week periods")


def _option_node(root: ET.Element | str | bytes) -> tuple[ET.Element, ET.Element]:
    if not isinstance(root, ET.Element):
        try:
            root = ET.fromstring(root)
        except ET.ParseError as exc:
            raise ValueError("malformed ORE CallableSwapData XML") from exc
    data = root if root.tag == "CallableSwapData" else _child(root, "CallableSwapData", required=False)
    if data is None:
        matches = root.findall(".//CallableSwapData")
        if len(matches) != 1:
            raise ValueError("provide one ORE CallableSwapData block")
        data = matches[0]
    _only_children(data, {"OptionData", "LegData"})
    option = _child(data, "OptionData")
    assert option is not None
    return data, option


def resolve_fixed_ibor_underlying(data: ET.Element, *,
        calendar_resolver: Callable[[str], ql.Calendar],
        day_counter_resolver: Callable[[str], ql.DayCounter],
        index_resolver: Callable[[str], ql.IborIndex],
        reverse_option_legs_for_long: bool = False) -> BermudanUnderlying:
    """Resolve the fixed/Ibor leg contract shared by swaps and swaptions."""
    legs = data.findall("LegData")
    if len(legs) != 2:
        raise ValueError("ORE CallableSwapData needs exactly one fixed and one floating leg")
    resolved = [_leg(leg, calendar_resolver=calendar_resolver,
                     day_counter_resolver=day_counter_resolver, index_resolver=index_resolver)
                for leg in legs]
    fixed = next((leg for leg in resolved if leg["kind"] == "Fixed"), None)
    floating = next((leg for leg in resolved if leg["kind"] == "Floating"), None)
    if fixed is None or floating is None:
        raise ValueError("ORE CallableSwapData needs one fixed and one floating leg")
    index = floating["index"]
    currency = fixed["currency"].upper()
    if currency != floating["currency"].upper() or currency != index.currency().code().upper():
        raise ValueError("ORE fixed, floating and explicit Ibor index currencies must match")
    if fixed["payer"] == floating["payer"]:
        raise ValueError("ORE fixed and floating legs must have opposite payer directions")
    if not fixed["rates"]:
        raise ValueError("ORE fixed coupon rate schedule is empty")

    return BermudanUnderlying(
        start=date(min(fixed["schedule"][0], floating["schedule"][0]).year(),
                   min(fixed["schedule"][0], floating["schedule"][0]).month(),
                   min(fixed["schedule"][0], floating["schedule"][0]).dayOfMonth()),
        end=date(max(fixed["schedule"][-1], floating["schedule"][-1]).year(),
                 max(fixed["schedule"][-1], floating["schedule"][-1]).month(),
                 max(fixed["schedule"][-1], floating["schedule"][-1]).dayOfMonth()),
        payer=fixed["payer"], fixed_rate=fixed["rates"][0],
        fixed_notionals=fixed["notionals"], floating_notionals=floating["notionals"],
        index=index, schedule_calendar=floating["schedule"].calendar(),
        fixed_schedule=fixed["schedule"], floating_schedule=floating["schedule"],
        fixed_day_counter=fixed["day_counter"], floating_day_counter=floating["day_counter"],
        fixed_rates=fixed["rates"], floating_gearings=floating["gearings"],
        floating_spreads=floating["spreads"], payment_convention=ql.Unadjusted,
        fixed_payment_lag=fixed["payment_lag"], floating_payment_lag=floating["payment_lag"],
        fixed_payment_calendar=fixed["payment_calendar"],
        floating_payment_calendar=floating["payment_calendar"],
        fixed_payment_convention=fixed["payment"],
        floating_payment_convention=floating["payment"],
        projection_index_id=floating["index_name"], reverse_option_legs_for_long=reverse_option_legs_for_long)


def resolve_ore_callable_swaption(
        xml: ET.Element | str | bytes, *,
        calendar_resolver: Callable[[str], ql.Calendar],
        day_counter_resolver: Callable[[str], ql.DayCounter],
        index_resolver: Callable[[str], ql.IborIndex]) -> BermudanSwaptionSpec:
    """Resolve supported raw ORE CallableSwapData to the Bermudan pricing contract."""
    data, option = _option_node(xml)
    allowed_option = {"LongShort", "OptionType", "Style", "NoticePeriod", "NoticeCalendar", "NoticeConvention",
                      "Settlement", "SettlementMethod", "ExerciseFees", "ExerciseFeeSettlementPeriod",
                      "ExerciseFeeSettlementCalendar", "ExerciseFeeSettlementConvention", "ExerciseDates",
                      "MidCouponExercise", "PayOffAtExpiry"}
    _only_children(option, allowed_option)
    style = _text(option, "Style", required=False, default="Bermudan") or "Bermudan"
    if style not in {"European", "Bermudan"}:
        raise ValueError("ORE CallableSwapData adapter supports only European or Bermudan style")
    exercise_node = _child(option, "ExerciseDates")
    assert exercise_node is not None
    raw_dates = exercise_node.findall("ExerciseDate")
    if not raw_dates or any(not (node.text or "").strip() for node in raw_dates):
        raise ValueError("ORE Bermudan OptionData needs explicit ExerciseDates")
    exercise_dates = tuple(sorted(_date(node.text or "") for node in raw_dates))
    if any(left == right for left, right in zip(exercise_dates, exercise_dates[1:])):
        raise ValueError("ORE exercise dates must be unique")
    if style == "European" and len(exercise_dates) != 1:
        raise ValueError("ORE European CallableSwapData requires exactly one exercise date")

    underlying = resolve_fixed_ibor_underlying(
        data, calendar_resolver=calendar_resolver, day_counter_resolver=day_counter_resolver,
        index_resolver=index_resolver, reverse_option_legs_for_long=True)

    if _bool(_text(option, "MidCouponExercise", required=False, default="false")):
        raise ValueError("ORE MidCouponExercise is unsupported; only whole-coupon Bermudan exercise is priced")
    notice_days = _period_days(option, "NoticePeriod")
    notice_calendar_name = _text(option, "NoticeCalendar", required=False, default="")
    notice_calendar = _calendar(notice_calendar_name, calendar_resolver) if notice_calendar_name else ql.NullCalendar()
    notice_convention_text = _text(option, "NoticeConvention", required=False, default="Unadjusted")
    settlement = _text(option, "Settlement")
    settlement_method = _text(option, "SettlementMethod", required=False, default="")
    if not settlement_method and settlement in {"Physical", "P"}:
        settlement_method = "PhysicalOTC"  # ORE swaption.cpp defaultSettlementMethod.

    fee_nodes = []
    fees_node = _child(option, "ExerciseFees", required=False)
    if fees_node is not None:
        _only_children(fees_node, {"ExerciseFee"})
        for node in fees_node.findall("ExerciseFee"):
            if set(node.attrib) - {"type", "startDate"}:
                raise ValueError("unsupported ORE ExerciseFee attributes")
            try:
                amount = float((node.text or "").strip())
            except ValueError as exc:
                raise ValueError("ORE ExerciseFee must contain a number") from exc
            kind = node.get("type") or "Absolute"
            start_date = _date(node.get("startDate")) if node.get("startDate") else None
            fee_nodes.append(ExerciseFee(amount, kind, currency=underlying.currency,
                                         start_date=start_date))
    fee_days = _period_days(option, "ExerciseFeeSettlementPeriod")
    fee_calendar_name = _text(option, "ExerciseFeeSettlementCalendar", required=False, default="")
    fee_calendar = _calendar(fee_calendar_name, calendar_resolver) if fee_calendar_name else ql.NullCalendar()
    fee_convention_text = _text(option, "ExerciseFeeSettlementConvention", required=False,
                                default="Unadjusted")

    long_short = _text(option, "LongShort")
    if long_short not in {"Long", "Short"}:
        raise ValueError(f"unsupported ORE LongShort value {long_short!r}")
    return BermudanSwaptionSpec(
        underlying=underlying, exercise_dates=exercise_dates, exercise_fees=tuple(fee_nodes),
        long=long_short == "Long", notice_days=notice_days, notice_calendar=notice_calendar,
        notice_convention=_bdc(notice_convention_text), settlement=settlement,
        settlement_method=settlement_method or "PhysicalOTC", fee_settlement_days=fee_days,
        fee_settlement_calendar=fee_calendar, fee_settlement_convention=_bdc(fee_convention_text))
