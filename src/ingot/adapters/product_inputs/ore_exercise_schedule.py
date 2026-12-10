"""Resolve ORE exercise, option payment and historical exercise schedules."""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
from math import isfinite
import re
from typing import Callable
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.lifecycle.exercise import HistoricalExercise, PaymentRelativeTo

def resolve_exercise_dates(option: ET.Element, calendar_resolver: Callable[[str], ql.Calendar]) -> tuple[date, ...]:
    from ingot.adapters.product_inputs.ore_exercise import (
        _bool, _calendar, _calendar_date, _convention, _parse_date, _python_date, _single, _text,
    )
    explicit = _single(option, "ExerciseDates")
    rules = _single(option, "ExerciseSchedule")
    if (explicit is None) == (rules is None):
        raise ValueError("ORE OptionData requires exactly one of ExerciseDates or ExerciseSchedule")
    if rules is not None:
        if rules.attrib:
            raise ValueError("ORE ExerciseSchedule attributes are unsupported")
        if len(rules) != 1 or rules[0].tag != "Rules":
            raise ValueError("ORE ExerciseSchedule requires exactly one Rules block")
        rules_node = _single(rules, "Rules", required=True)
        assert rules_node is not None
        if any(child.attrib or list(child) for child in rules_node):
            raise ValueError("ORE ExerciseSchedule Rules values must be plain text")
        allowed = {"StartDate", "EndDate", "Tenor", "Calendar", "Convention", "TermConvention",
                   "Rule", "EndOfMonth", "FirstDate", "LastDate"}
        unknown = sorted({child.tag for child in rules_node if child.tag not in allowed})
        if unknown or rules_node.attrib:
            raise ValueError("unsupported ORE ExerciseSchedule Rules fields" +
                             (f": {', '.join(unknown)}" if unknown else ""))
        def val(name: str, default: str | None = None) -> str | None:
            return _text(rules_node, name, default)
        start, end = val("StartDate"), val("EndDate")
        tenor_text = val("Tenor")
        calendar_name = val("Calendar")
        if not start or not end or not tenor_text or not calendar_name:
            raise ValueError("ORE ExerciseSchedule requires StartDate, EndDate, Tenor, and Calendar")
        try:
            tenor = ql.Period(tenor_text)
            calendar, _ = _calendar(calendar_name, calendar_resolver)
        except (RuntimeError, ValueError) as exc:
            raise ValueError("invalid or unresolved ORE ExerciseSchedule rule") from exc
        conv, _ = _convention(val("Convention"), default="Unadjusted")
        term_text = val("TermConvention")
        term_conv = _convention(term_text, default="Unadjusted")[0] if term_text else conv
        rule_name = (val("Rule", "Forward") or "Forward").strip().upper()
        generation = {"FORWARD": ql.DateGeneration.Forward, "BACKWARD": ql.DateGeneration.Backward}
        if rule_name not in generation or tenor.length() <= 0:
            raise ValueError("unsupported ORE ExerciseSchedule Rule or nonpositive Tenor")
        eom_text = val("EndOfMonth")
        eom = _bool(eom_text, default=False)
        first_text, last_text = val("FirstDate"), val("LastDate")
        if bool(first_text) != bool(last_text):
            raise ValueError("ORE ExerciseSchedule stubs require both FirstDate and LastDate")
        try:
            schedule = ql.Schedule(_calendar_date(_parse_date(start, "ExerciseSchedule StartDate"), "start"),
                                   _calendar_date(_parse_date(end, "ExerciseSchedule EndDate"), "end"),
                                   tenor, calendar, conv, term_conv, generation[rule_name], eom,
                                   _calendar_date(_parse_date(first_text, "ExerciseSchedule FirstDate"), "first")
                                   if first_text else ql.Date(),
                                   _calendar_date(_parse_date(last_text, "ExerciseSchedule LastDate"), "last")
                                   if last_text else ql.Date())
        except RuntimeError as exc:
            raise ValueError("cannot construct ORE ExerciseSchedule") from exc
        dates = tuple(_python_date(day) for day in schedule)
        if not dates:
            raise ValueError("ORE ExerciseSchedule resolved to no dates")
        return tuple(sorted(set(dates)))
    node = explicit
    assert node is not None
    if node.attrib:
        raise ValueError("ORE ExerciseDates attributes are unsupported")
    children = list(node)
    if not children or any(child.tag != "ExerciseDate" or child.attrib or list(child) for child in children):
        raise ValueError("ORE ExerciseDates must contain explicit ExerciseDate values only")
    dates = tuple(sorted(_parse_date(child.text or "", "ExerciseDate") for child in children))
    if any(a == b for a, b in zip(dates, dates[1:])):
        raise ValueError("ORE exercise dates must be unique")
    return dates



def resolve_option_payment_dates(option: ET.Element, exercises: tuple[date, ...],
                   calendar_resolver: Callable[[str], ql.Calendar]) -> tuple[date, ...]:
    from ingot.adapters.product_inputs.ore_exercise import (
        _bool, _calendar, _calendar_date, _convention, _parse_date, _python_date, _single, _text,
    )
    node = _single(option, "PaymentData")
    if node is None:
        return exercises
    if node.attrib or len(node) != 1:
        raise ValueError("ORE PaymentData requires exactly one Dates or Rules block")
    child = node[0]
    if child.tag == "Dates":
        if child.attrib or not len(child) or any(x.tag != "Date" or x.attrib or len(x) for x in child):
            raise ValueError("ORE PaymentData/Dates must contain explicit Date values only")
        values = tuple(_parse_date(x.text or "", "PaymentData Date") for x in child)
        if len(values) != len(exercises):
            raise ValueError("ORE explicit payment dates must align with exercise dates")
        return values
    if child.tag != "Rules" or child.attrib:
        raise ValueError("ORE PaymentData must contain Dates or Rules")
    allowed = {"Lag", "Calendar", "Convention", "RelativeTo"}
    unknown = sorted({x.tag for x in child if x.tag not in allowed})
    if unknown:
        raise ValueError(f"unsupported ORE payment rules fields: {', '.join(unknown)}")
    lag_text = _text(child, "Lag")
    if lag_text is None or not re.fullmatch(r"0|[1-9][0-9]*", lag_text):
        raise ValueError("ORE PaymentData Rules Lag must be a nonnegative integer")
    calendar_name = _text(child, "Calendar")
    if calendar_name is None:
        raise ValueError("ORE PaymentData Rules Calendar is required")
    calendar, _ = _calendar(calendar_name, calendar_resolver)
    convention_text = _text(child, "Convention")
    if convention_text is None:
        raise ValueError("ORE PaymentData Rules Convention is required")
    convention, _ = _convention(convention_text, default="Following")
    relative = _text(child, "RelativeTo", "Expiry")
    try:
        relative_to = PaymentRelativeTo(relative)
    except ValueError as exc:
        raise ValueError(f"unsupported ORE payment RelativeTo {relative!r}") from exc
    # Match ORE 1P OptionData::ExerciseBuilder: despite the general
    # OptionPaymentData RelativeTo field, its exercise schedule advances each
    # contractual exercise date. Preserve the field for downstream audit.
    return tuple(_python_date(calendar.advance(_calendar_date(day, "payment reference date"),
                                               int(lag_text), ql.Days, convention)) for day in exercises)



def resolve_historical_exercise(option: ET.Element, exercises: tuple[date, ...],
                                calendar_resolver: Callable[[str], ql.Calendar]
                                ) -> HistoricalExercise | None:
    from ingot.adapters.product_inputs.ore_exercise import (
        _bool, _calendar, _calendar_date, _convention, _parse_date, _python_date, _single, _text,
    )
    node = _single(option, "ExerciseData")
    if node is None:
        return None
    if node.attrib or {x.tag for x in node} - {"Date", "Price"}:
        raise ValueError("unsupported ORE ExerciseData structure")
    recorded = _parse_date(_text(node, "Date") or "", "ExerciseData Date")
    raw_price = _text(node, "Price")
    amount = None
    if raw_price is not None:
        try:
            amount = float(raw_price)
        except ValueError as exc:
            raise ValueError("ORE ExerciseData Price must be finite numeric data") from exc
        if not isfinite(amount):
            raise ValueError("ORE ExerciseData Price must be finite numeric data")
    index = bisect_left(exercises, recorded)
    if index >= len(exercises):
        raise ValueError("ORE ExerciseData Date does not match an available exercise event")
    matched = (recorded if (_text(option, "Style", "Bermudan") or "Bermudan") == "American"
               else exercises[index])
    if amount is None:
        return HistoricalExercise(recorded, matched)
    payment = None
    payment_data = _single(option, "PaymentData")
    if payment_data is None:
        payment = recorded
    else:
        data = payment_data[0]
        if data.tag == "Rules":
            cal_name = _text(data, "Calendar")
            if cal_name is None:
                raise ValueError("ORE PaymentData Rules Calendar is required")
            cal, _ = _calendar(cal_name, calendar_resolver)
            convention_text = _text(data, "Convention")
            if convention_text is None:
                raise ValueError("ORE PaymentData Rules Convention is required")
            conv, _ = _convention(convention_text, default="Following")
            lag = int(_text(data, "Lag") or "0")
            payment = _python_date(cal.advance(_calendar_date(recorded, "exercise data date"), lag,
                                               ql.Days, conv))
        else:
            explicit = tuple(_parse_date(x.text or "", "PaymentData Date") for x in data)
            candidate = bisect_left(explicit, recorded)
            payment = explicit[candidate] if candidate < len(explicit) else recorded
    return HistoricalExercise(recorded, matched, amount, payment)

