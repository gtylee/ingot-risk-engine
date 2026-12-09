"""Configured QuantLib helper construction for selected CCS curves."""
from __future__ import annotations

import re
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_helper_policy import source_helper_policy
from ingot.adapters.ore_index_inputs import index_override
from ingot.adapters.ore_term_curve_inputs import _swap_convention
from ingot.conventions.indices import make_index, resolve_index
from ingot.market_builders.term_helper import build_term_swap_helper, build_term_fra_helper
from ingot.market.ql_conventions import _bday, _day_counter, _period, _source_calendar


def _one(node: ET.Element, tag: str, *, optional: bool = False) -> str | None:
    matches = node.findall(f"./{tag}")
    if optional and not matches:
        return None
    if len(matches) == 1 and optional and not (matches[0].text or "").strip():
        return None
    if len(matches) != 1 or not (matches[0].text or "").strip():
        raise UnsupportedInputError(f"{node.tag} requires one nonempty {tag}")
    return (matches[0].text or "").strip()


def _convention(root: ET.Element, tag: str, identifier: str) -> ET.Element:
    matches = [node for node in root.findall(f"./{tag}")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(
            f"selected {tag} convention {identifier!r} is missing or duplicated")
    return matches[0]


def _frequency(name: str) -> int:
    values = {"annual": ql.Annual, "semiannual": ql.Semiannual,
              "quarterly": ql.Quarterly, "monthly": ql.Monthly}
    try:
        return values[name.strip().casefold()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported selected frequency {name!r}") from exc


def _curve_calendar(name: str | None, *, fallback: ql.Calendar | None = None) -> ql.Calendar | None:
    """Resolve configured ORE calendar codes used by the selected CCS curves."""
    if not name or not name.strip():
        return fallback
    calendars = []
    for token in (item.strip() for item in name.split(",")):
        if token == "ZUB":
            calendars.append(ql.Switzerland())
        elif token == "JP":
            calendars.append(ql.Japan())
        else:
            calendar = _source_calendar(token)
            if calendar is None:
                raise UnsupportedInputError(f"selected curve has an empty calendar token in {name!r}")
            calendars.append(calendar)
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _term_index(name: str, handle: ql.YieldTermStructureHandle,
                tenor: str | None = None, *, conventions: ET.Element | None = None) -> ql.IborIndex:
    if conventions is not None:
        try:
            resolved = resolve_index(name, tenor=tenor)
            if resolved.overnight:
                raise ValueError("expected term index")
            return make_index(resolved.name, forwarding_curve=handle,
                              override=index_override(conventions, resolved.name))
        except ValueError as exc:
            raise UnsupportedInputError(f"unsupported selected term index {name!r}") from exc
    parts = name.strip().upper().split("-")
    configured_tenor = parts[-1] if parts and re.fullmatch(r"\d+[DWMY]", parts[-1]) else None
    family = "-".join(parts[:-1]) if configured_tenor else "-".join(parts)
    index_tenor = tenor or configured_tenor
    if index_tenor is None:
        raise UnsupportedInputError(f"selected term index {name!r} has no tenor")
    if family.endswith("-EURIBOR"):
        class_name = "Euribor"
    elif family.endswith("-LIBOR") and len(parts[0]) == 3:
        # QuantLib names these constructors with the ISO code capitalized
        # (e.g. GBPLibor, JPYLibor), not Python title case (GbpLibor).
        class_name = f"{parts[0].upper()}Libor"
    else:
        raise UnsupportedInputError(f"unsupported selected term index family {family!r}")
    constructor = getattr(ql, class_name, None)
    if constructor is None:
        raise UnsupportedInputError(f"QuantLib index constructor {class_name!r} is unavailable")
    try:
        return constructor(_period(index_tenor), handle)
    except (RuntimeError, TypeError) as exc:
        raise UnsupportedInputError(f"cannot construct selected index {name!r}") from exc


def _overnight_index(name: str, handle: ql.YieldTermStructureHandle) -> ql.OvernightIndex:
    try:
        from ingot.conventions.indices import make_overnight_index
        return make_overnight_index(name, forwarding_curve=handle)
    except ValueError:
        token = name.strip().split("-")[-1].upper()
    if token == "TONAR":
        constructor = getattr(ql, token.title(), None)
        if constructor is not None:
            index = constructor(handle)
            if isinstance(index, ql.OvernightIndex):
                return index
    if token == "TOIS":
        # ORE's CHFTois source constructor uses one fixing day, Switzerland,
        # CHF, and Actual/360; QL 1.44 does not expose CHFTois directly.
        currency_code = name.strip().split("-")[0].upper()
        currency_type = getattr(ql, f"{currency_code}Currency", None)
        if currency_type is not None:
            return ql.OvernightIndex(name, 1, currency_type(), ql.Switzerland(),
                                     ql.Actual360(), handle)
    raise UnsupportedInputError(f"unsupported selected overnight index {name!r}")


def _day_token(token: str) -> int:
    match = re.fullmatch(r"(\d+)D", token.strip().upper())
    if match is None:
        raise UnsupportedInputError(f"unsupported selected quote start-day token {token!r}")
    return int(match.group(1))


def _curve_reference(currency: str, curve_id: str) -> str:
    return f"Yield/{currency.upper()}/{curve_id}"


def _deposit_index_and_terms(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    forwarding: ql.YieldTermStructureHandle,
) -> tuple[ql.IborIndex, str, int]:
    convention = _convention(conventions, "Deposit", _one(segment, "Conventions"))
    if (_one(convention, "IndexBased").casefold() not in {"true", "yes", "1", "y"}
            or not quote_id.startswith("MM/RATE/")):
        raise UnsupportedInputError("CCS raw curve recipe requires an index-based money-market deposit")
    fields = quote_id.split("/")
    if len(fields) != 5:
        raise UnsupportedInputError(f"unsupported selected deposit quote {quote_id!r}")
    tenor, start_days = fields[-1], _day_token(fields[-2])
    index_name = _one(convention, "Index")
    if index_name.strip().upper().endswith(("-TOIS", "-TONAR")):
        index = _overnight_index(index_name, forwarding)
    else:
        index = _term_index(index_name, forwarding, tenor, conventions=conventions)
    return index, tenor, start_days


def _deposit_helper(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    forwarding: ql.YieldTermStructureHandle,
) -> ql.RateHelper:
    index, tenor, start_days = _deposit_index_and_terms(
        segment, conventions, quote_id, value, forwarding)
    return ql.DepositRateHelper(
        value, _period(tenor), start_days, index.fixingCalendar(),
        index.businessDayConvention(), index.endOfMonth(), index.dayCounter(),
    )


def _ois_helper(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    forwarding: ql.YieldTermStructureHandle,
) -> ql.RateHelper:
    convention = _convention(conventions, "OIS", _one(segment, "Conventions"))
    index = _overnight_index(_one(convention, "Index"), forwarding)
    fields = quote_id.split("/")
    if len(fields) != 6 or fields[0] != "IR_SWAP":
        raise UnsupportedInputError(f"unsupported selected OIS quote {quote_id!r}")
    fixed_calendar = _curve_calendar(
        _one(convention, "FixedCalendar", optional=True), fallback=index.fixingCalendar())
    payment_calendar = _curve_calendar(_one(convention, "PaymentCalendar", optional=True))
    arguments = {
        "paymentLag": int(_one(convention, "PaymentLag", optional=True) or "0"),
        "paymentConvention": _bday(_one(convention, "FixedPaymentConvention", optional=True) or "Following"),
        "paymentFrequency": _frequency(_one(convention, "FixedFrequency", optional=True) or "Annual"),
        "endOfMonth": (_one(convention, "EOM", optional=True) or "false").casefold()
        in {"true", "yes", "1", "y"},
        "fixedCalendar": fixed_calendar,
        "convention": _bday(_one(convention, "FixedConvention", optional=True) or "Following"),
        "fixedDayCount": _day_counter(_one(convention, "FixedDayCounter")),
        "rule": {"backward": ql.DateGeneration.Backward,
                 "forward": ql.DateGeneration.Forward}.get(
                     (_one(convention, "Rule", optional=True) or "Backward").casefold()),
    }
    if arguments["rule"] is None:
        raise UnsupportedInputError("unsupported selected OIS schedule rule")
    if payment_calendar is not None:
        arguments["paymentCalendar"] = payment_calendar
    return ql.OISRateHelper(
        int(_one(convention, "SpotLag")), _period(fields[-1]), value, index, **arguments)


def _fra_helper(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    forwarding: ql.YieldTermStructureHandle,
) -> ql.RateHelper:
    convention = _convention(conventions, "FRA", _one(segment, "Conventions"))
    fields = quote_id.split("/")
    if len(fields) != 5 or fields[0] != "FRA":
        raise UnsupportedInputError(f"unsupported selected FRA quote {quote_id!r}")
    index = _term_index(_one(convention, "Index"), forwarding, conventions=conventions)
    if (index.tenor() != _period(fields[-1]) or fields[1] != "RATE"
            or fields[2] != index.currency().code()):
        raise UnsupportedInputError(f"selected FRA index tenor differs from quote {quote_id!r}")
    return build_term_fra_helper(value, _period(fields[-2]), index,
                                 pillar_choice=source_helper_policy(segment).pillar_choice)


def _swap_helper(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    forwarding: ql.YieldTermStructureHandle, discount: ql.YieldTermStructureHandle,
    *, at_par_coupons: bool = True,
) -> ql.RateHelper:
    terms = _swap_convention(conventions, _one(segment, "Conventions"))
    fields = quote_id.split("/")
    if len(fields) != 6 or fields[:2] != ["IR_SWAP", "RATE"]:
        raise UnsupportedInputError(f"unsupported selected swap quote {quote_id!r}")
    _day_token(fields[3])  # Source quote label, not the term helper's effective lag.
    index = _term_index(terms.index_name, forwarding, conventions=conventions)
    if index.tenor() != _period(fields[-2]) or index.currency().code() != fields[2]:
        raise UnsupportedInputError(f"selected swap index role differs from quote {quote_id!r}")
    return build_term_swap_helper(
        value, _period(fields[-1]), index, discount, terms,
        pillar_choice=source_helper_policy(segment).pillar_choice,
        at_par_coupons=at_par_coupons,
    )


def _basis_helper(
    segment: ET.Element, conventions: ET.Element, quote_id: str, value: float,
    curve_id: str, currency: str, forward: ql.YieldTermStructureHandle,
    available_curves: Mapping[str, ql.YieldTermStructure],
    discount: ql.YieldTermStructureHandle,
    *, at_par_coupons: bool = True,
) -> ql.RateHelper:
    convention = _convention(conventions, "TenorBasisSwap", _one(segment, "Conventions"))
    pay_name, receive_name = _one(convention, "PayIndex"), _one(convention, "ReceiveIndex")
    pay_curve_id = _one(segment, "ProjectionCurvePay", optional=True) or ""
    receive_curve_id = _one(segment, "ProjectionCurveReceive", optional=True) or ""
    if pay_curve_id == curve_id or not pay_curve_id:
        pay_forward = forward
        pay_unknown = True
    elif pay_curve_id:
        pay_reference = _curve_reference(currency, pay_curve_id)
        if pay_reference not in available_curves:
            raise UnsupportedInputError(f"tenor-basis recipe requires selected curve {pay_reference!r}")
        pay_forward = ql.YieldTermStructureHandle(available_curves[pay_reference])
        pay_unknown = False
    else:
        raise UnsupportedInputError("tenor-basis recipe lacks ProjectionCurvePay")
    if receive_curve_id == curve_id or not receive_curve_id:
        receive_forward = forward
        receive_unknown = True
    else:
        receive_reference = _curve_reference(currency, receive_curve_id)
        if receive_reference not in available_curves:
            raise UnsupportedInputError(f"tenor-basis recipe requires selected curve {receive_reference!r}")
        receive_forward = ql.YieldTermStructureHandle(available_curves[receive_reference])
        receive_unknown = False
    if pay_unknown == receive_unknown:
        raise UnsupportedInputError("tenor-basis recipe must select exactly one bootstrap curve")

    pay_index = _term_index(pay_name, pay_forward, conventions=conventions)
    receive_index = _term_index(receive_name, receive_forward, conventions=conventions)
    if pay_index.currency().code() != currency or receive_index.currency().code() != currency:
        raise UnsupportedInputError("tenor-basis selected index currency differs from curve")
    pay_frequency = _one(convention, "PayFrequency", optional=True)
    receive_frequency = _one(convention, "ReceiveFrequency", optional=True)
    if (pay_frequency and _period(pay_frequency) != pay_index.tenor()) or (
            receive_frequency and _period(receive_frequency) != receive_index.tenor()):
        raise UnsupportedInputError("tenor-basis frequency override is not supported by QL helper")
    spread_on_receive = (_one(convention, "SpreadOnRec", optional=True) or "true").casefold()
    if spread_on_receive not in {"true", "false", "yes", "no", "1", "0", "y", "n"}:
        raise UnsupportedInputError("invalid tenor-basis SpreadOnRec value")
    spread_on_receive = spread_on_receive in {"true", "yes", "1", "y"}
    include_spread = (_one(convention, "IncludeSpread", optional=True) or "false").casefold()
    if include_spread not in {"false", "no", "0", "n"}:
        raise UnsupportedInputError("tenor-basis IncludeSpread is unsupported by QL helper")
    coupon_type = (_one(convention, "SubPeriodsCouponType", optional=True) or "Compounding").casefold()
    if coupon_type != "compounding":
        raise UnsupportedInputError(f"unsupported tenor-basis coupon type {coupon_type!r}")

    spread_index = receive_index if spread_on_receive else pay_index
    other_index = pay_index if spread_on_receive else receive_index
    spread_unknown = receive_unknown if spread_on_receive else pay_unknown
    fields = quote_id.split("/")
    if (len(fields) != 6 or fields[:2] != ["BASIS_SWAP", "BASIS_SPREAD"]
            or fields[-2] != currency
            or tuple(_period(f) for f in fields[2:4]) not in (
                (pay_index.tenor(), receive_index.tenor()), (receive_index.tenor(), pay_index.tenor()))):
        raise UnsupportedInputError(f"unsupported selected tenor-basis quote {quote_id!r}")
    fixing_index = pay_index
    helper = ql.IborIborBasisSwapRateHelper(
        ql.QuoteHandle(ql.SimpleQuote(value)), _period(fields[-1]),
        fixing_index.fixingDays(), fixing_index.fixingCalendar(),
        fixing_index.businessDayConvention(), fixing_index.endOfMonth(),
        spread_index, other_index, discount, spread_unknown, not at_par_coupons,
    )
    if (source_helper_policy(segment).pillar_choice == "MaturityDate"
            and helper.pillarDate() != helper.maturityDate()):
        raise UnsupportedInputError("QL tenor-basis helper cannot select requested MaturityDate pillar")
    return helper


__all__ = [
    "_basis_helper", "_convention", "_curve_reference", "_day_token",
    "_deposit_helper", "_fra_helper", "_one", "_ois_helper", "_swap_helper",
]
