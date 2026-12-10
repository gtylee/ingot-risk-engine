"""Strict resolver for the exercise subset of ORE OptionData."""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
import re
from typing import Callable
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.lifecycle.exercise import (
    ExerciseFeeTerm,
    ExerciseLifecycleTerms,
    ExercisePeriod,
    ExerciseSettlement,
    ExerciseStyle,
    FeeSettlementReference,
    PaymentRelativeTo,
    SettlementMethod,
)
from ingot.lifecycle.types import CashflowId, ExerciseSettlementObligation


_OPTION_CHILDREN = {
    "LongShort", "OptionType", "PayoffType", "PayoffType2", "Style", "NoticePeriod",
    "NoticeCalendar", "NoticeConvention", "Settlement", "SettlementMethod", "PayOffAtExpiry",
    "PremiumAmount", "PremiumCurrency", "PremiumPayDate", "ExerciseFees",
    "ExerciseFeeSettlementPeriod", "ExerciseFeeSettlementCalendar", "ExerciseFeeSettlementConvention",
    "ExercisePrices", "ExerciseDates", "ExerciseSchedule", "AutomaticExercise", "ExerciseData",
    "PaymentData", "MidCouponExercise", "SettlementData", "ExerciseFraction",
}
_BDCS = {
    "F": (ql.Following, "Following"), "FOLLOWING": (ql.Following, "Following"),
    "MF": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODIFIEDFOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODIFIED FOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "MODFOLLOWING": (ql.ModifiedFollowing, "ModifiedFollowing"),
    "P": (ql.Preceding, "Preceding"), "PRECEDING": (ql.Preceding, "Preceding"),
    "MP": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "MODIFIEDPRECEDING": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "MODIFIED PRECEDING": (ql.ModifiedPreceding, "ModifiedPreceding"),
    "U": (ql.Unadjusted, "Unadjusted"), "UNADJUSTED": (ql.Unadjusted, "Unadjusted"),
    "INDIFF": (ql.Unadjusted, "Unadjusted"), "NONE": (ql.Unadjusted, "Unadjusted"),
    "HMMF": (ql.HalfMonthModifiedFollowing, "HalfMonthModifiedFollowing"),
    "HALFMONTHMODIFIEDFOLLOWING": (ql.HalfMonthModifiedFollowing, "HalfMonthModifiedFollowing"),
    "NEAREST": (ql.Nearest, "Nearest"),
}
_PERIOD_UNITS = {ql.Days: "D", ql.Weeks: "W", ql.Months: "M", ql.Years: "Y"}
_QL_UNITS = {value: key for key, value in _PERIOD_UNITS.items()}
_PERIOD_PATTERN = re.compile(r"^(0|[1-9][0-9]*)([DWMY])$", re.IGNORECASE)
_DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def _calendar_date(value: date, label: str) -> ql.Date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{label} must be a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _python_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _parse_date(text: str, label: str) -> date:
    if not isinstance(text, str) or _DATE_PATTERN.fullmatch(text.strip()) is None:
        raise ValueError(f"ORE {label} must be YYYY-MM-DD")
    try:
        result = date.fromisoformat(text.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ORE {label} must be YYYY-MM-DD") from exc
    return result


def _single(parent: ET.Element, name: str, *, required: bool = False) -> ET.Element | None:
    matches = parent.findall(name)
    if len(matches) > 1 or (required and not matches):
        raise ValueError(f"ORE {parent.tag} requires at most one {name}" if not required
                         else f"ORE {parent.tag} requires exactly one {name}")
    return matches[0] if matches else None


def _text(parent: ET.Element, name: str, default: str | None = None) -> str | None:
    node = _single(parent, name)
    if node is None:
        return default
    value = (node.text or "").strip()
    return value if value else default


def _bool(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    parsed = {"Y": True, "YES": True, "TRUE": True, "1": True,
              "N": False, "NO": False, "FALSE": False, "0": False}
    try:
        return parsed[value.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE boolean {value!r}") from exc


def _period(value: str | None, *, default: str) -> ExercisePeriod:
    raw = default if value is None else value
    match = _PERIOD_PATTERN.fullmatch(raw.strip().upper())
    if match is None:
        raise ValueError(f"unsupported ORE exercise period {raw!r}; expected nonnegative D/W/M/Y")
    length, unit = int(match.group(1)), match.group(2)
    return ExercisePeriod(length, unit)


def _convention(value: str | None, *, default: str) -> tuple[int, str]:
    raw = default if value is None else value
    try:
        return _BDCS[raw.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unsupported ORE business-day convention {raw!r}") from exc


def _calendar(name: str | None, resolver: Callable[[str], ql.Calendar]) -> tuple[ql.Calendar, str | None]:
    if name is None:
        return ql.NullCalendar(), None
    try:
        result = resolver(name)
    except Exception as exc:
        raise ValueError(f"ORE exercise calendar {name!r} is unresolved") from exc
    if not isinstance(result, ql.Calendar):
        raise ValueError(f"calendar resolver did not resolve ORE exercise calendar {name!r}")
    return result, name


def _option_data(value: ET.Element | str | bytes) -> ET.Element:
    if isinstance(value, ET.Element):
        root = value
    else:
        try:
            root = ET.fromstring(value)
        except (ET.ParseError, TypeError) as exc:
            raise ValueError("malformed ORE option XML") from exc
    if root.tag == "OptionData":
        return root
    matches = root.findall(".//OptionData")
    if len(matches) != 1:
        raise ValueError("provide exactly one ORE OptionData node")
    return matches[0]


def _fee_terms(option: ET.Element) -> tuple[ExerciseFeeTerm, ...]:
    container = _single(option, "ExerciseFees")
    if container is None:
        return ()
    if container.attrib:
        raise ValueError("ORE ExerciseFees attributes are unsupported")
    terms = []
    for node in container:
        if node.tag != "ExerciseFee" or list(node) or set(node.attrib) - {"type", "startDate"}:
            raise ValueError("unsupported ORE ExerciseFee structure")
        raw_amount = (node.text or "").strip()
        try:
            amount = float(raw_amount)
        except ValueError as exc:
            raise ValueError("ORE ExerciseFee must contain a number") from exc
        if not isfinite(amount):
            raise ValueError("ORE ExerciseFee amount must be finite")
        kind = node.get("type") or "Absolute"
        start = _parse_date(node.get("startDate"), "ExerciseFee startDate") if node.get("startDate") else None
        terms.append(ExerciseFeeTerm(amount, kind, start))
    return tuple(terms)



def resolve_ore_exercise_terms(
    value: ET.Element | str | bytes,
    *,
    asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
) -> ExerciseLifecycleTerms:
    """Resolve ORE exercise dates, notices, fees, and settlement to an immutable contract.

    This is an input contract only. It does not price exercise, select alive
    dates using underlying coupons, or replay exercise history.
    """
    asof_ql = _calendar_date(asof, "asof")
    option = _option_data(value)
    unknown = sorted({node.tag for node in option if node.tag not in _OPTION_CHILDREN})
    if unknown:
        raise ValueError(f"unsupported ORE OptionData fields: {', '.join(unknown)}")
    if _single(option, "ExerciseFraction") is not None:
        raise ValueError("ORE partial exercise rights are unsupported")
    for name in ("ExercisePrices", "SettlementData"):
        if _single(option, name) is not None:
            raise ValueError(f"ORE {name} is not represented by ExerciseLifecycleTerms")
    for field in ("PayoffType", "PayoffType2"):
        if _text(option, field):
            raise ValueError(f"ORE {field} is outside vanilla swaption exercise terms")

    style_text = _text(option, "Style", "Bermudan")
    try:
        style = ExerciseStyle(style_text)
    except ValueError as exc:
        raise ValueError(f"unsupported ORE exercise style {style_text!r}") from exc
    from ingot.adapters.product_inputs.ore_exercise_schedule import (
        resolve_exercise_dates, resolve_historical_exercise, resolve_option_payment_dates,
    )
    dates = resolve_exercise_dates(option, calendar_resolver)
    if style == ExerciseStyle.EUROPEAN and len(dates) != 1:
        raise ValueError("ORE European exercise requires exactly one date")
    if style == ExerciseStyle.AMERICAN and len(dates) != 2:
        raise ValueError("ORE American exercise requires exactly two interval endpoints")

    notice_period = _period(_text(option, "NoticePeriod"), default="0D")
    notice_calendar, notice_calendar_name = _calendar(_text(option, "NoticeCalendar"), calendar_resolver)
    notice_bdc, notice_bdc_name = _convention(_text(option, "NoticeConvention"), default="Unadjusted")
    effective = list(dates)
    notices: list[date] = []
    for index, exercise_date in enumerate(dates):
        exercise = _calendar_date(exercise_date, "exercise_date")
        notice = notice_calendar.advance(exercise, ql.Period(-notice_period.length, _QL_UNITS[notice_period.unit]),
                                         notice_bdc)
        if style == ExerciseStyle.AMERICAN and index == 0:
            tomorrow = asof_ql + 1
            if notice < tomorrow:
                notice = tomorrow
            if exercise < tomorrow:
                effective[0] = _python_date(tomorrow)
        notices.append(_python_date(notice))

    settlement_text = _text(option, "Settlement", "Cash")
    settlement_aliases = {"C": "Cash", "P": "Physical"}
    settlement_text = settlement_aliases.get(settlement_text, settlement_text)
    try:
        settlement = ExerciseSettlement(settlement_text)
    except ValueError as exc:
        raise ValueError(f"unsupported ORE settlement type {settlement_text!r}") from exc
    method_text = _text(option, "SettlementMethod")
    if method_text is None:
        method_text = "PhysicalOTC" if settlement == ExerciseSettlement.PHYSICAL else "ParYieldCurve"
    try:
        method = SettlementMethod(method_text)
    except ValueError as exc:
        raise ValueError(f"unsupported ORE settlement method {method_text!r}") from exc

    fees = _fee_terms(option)
    if style == ExerciseStyle.AMERICAN and fees and len(fees) != 1:
        raise ValueError("pinned ORE American exercise accepts exactly one exercise fee")
    fee_period = _period(_text(option, "ExerciseFeeSettlementPeriod"), default="0D")
    fee_calendar, fee_calendar_name = _calendar(_text(option, "ExerciseFeeSettlementCalendar"), calendar_resolver)
    fee_bdc, fee_bdc_name = _convention(_text(option, "ExerciseFeeSettlementConvention"), default="Unadjusted")
    fee_reference = (FeeSettlementReference.NOTICE_DATE if style == ExerciseStyle.AMERICAN
                     else FeeSettlementReference.EXERCISE_DATE)
    fee_dates = ()
    if fees:
        reference_dates = notices if fee_reference == FeeSettlementReference.NOTICE_DATE else dates
        fee_dates = tuple(_python_date(fee_calendar.advance(
            _calendar_date(day, "fee settlement reference date"),
            ql.Period(fee_period.length, _QL_UNITS[fee_period.unit]), fee_bdc)) for day in reference_dates)

    payoff = _bool(_text(option, "PayOffAtExpiry"), default=True)
    automatic = _bool(_text(option, "AutomaticExercise"), default=False)
    mid_coupon = _bool(_text(option, "MidCouponExercise"), default=style == ExerciseStyle.AMERICAN)
    payments = resolve_option_payment_dates(option, dates, calendar_resolver)
    history = resolve_historical_exercise(option, dates, calendar_resolver)
    return ExerciseLifecycleTerms(
        style=style, exercise_dates=dates, effective_exercise_dates=tuple(effective),
        notice_dates=tuple(notices), notice_period=notice_period,
        notice_calendar=notice_calendar_name, notice_convention=notice_bdc_name,
        settlement=settlement, settlement_method=method, option_payment_dates=payments,
        payoff_at_expiry=payoff, mid_coupon_exercise=mid_coupon, automatic_exercise=automatic,
        exercise_fees=fees, fee_settlement_period=fee_period,
        fee_settlement_calendar=fee_calendar_name, fee_settlement_convention=fee_bdc_name,
        fee_settlement_reference=fee_reference, fee_payment_dates=fee_dates,
        payment_relative_to=(PaymentRelativeTo(_text(_single(option, "PaymentData")[0], "RelativeTo", "Expiry"))
                             if _single(option, "PaymentData") is not None
                             and _single(option, "PaymentData")[0].tag == "Rules" else PaymentRelativeTo.EXPIRY),
        historical_exercise=history,
    )


def historical_exercise_settlement(
    terms: ExerciseLifecycleTerms,
    *,
    cashflow_id: CashflowId,
    netting_set: str,
    currency: str,
    long_position: bool,
) -> ExerciseSettlementObligation | None:
    """Translate a source-recorded cash exercise into a fixed lifecycle payment.

    The caller supplies trade identity, netting and currency from its resolved
    source contract. No exercise decision or mark is inferred here.
    """
    if not isinstance(terms, ExerciseLifecycleTerms):
        raise TypeError("ExerciseLifecycleTerms required")
    if type(long_position) is not bool:
        raise ValueError("long_position must be bool")
    history = terms.historical_exercise
    if history is None or history.cash_amount is None:
        return None
    if terms.settlement is not ExerciseSettlement.CASH:
        raise ValueError("historical exercise cash amount requires ORE Cash settlement")
    if history.cash_payment_date is None:
        raise ValueError("historical cash exercise is missing its resolved payment date")
    amount = history.cash_amount if long_position else -history.cash_amount
    return ExerciseSettlementObligation(cashflow_id, history.cash_payment_date, netting_set,
                                        currency, amount)
