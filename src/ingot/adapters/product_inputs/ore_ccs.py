"""Source-selected ORE CCS product-input adapter for supported contract terms."""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from math import isfinite
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.products.ccs import (CCSCoupon, CCSContract, CCSContractBook,
    CCSPrincipalEvent, ResetNotional)
from ingot.domain.cashflows import CashflowSpec
from ingot.cashflows.schedules import _calendar
from ingot.conventions.indices import make_index
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import resolve_ore_fx_fixing_conventions
from ingot.adapters.ore_exercise_conventions import validate_standard_index_declarations
from ingot.adapters.ore_netting_identity import ore_netting_id
from ingot.errors import UnsupportedInputError


class UnsupportedCCSContract(ValueError):
    pass



def _date(text: str) -> date:
    for pattern in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            pass
    raise UnsupportedCCSContract(f"unsupported date {text!r}")


def _ql(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _py(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


def _text(node: ET.Element, path: str) -> str:
    matches = node.findall(path)
    if len(matches) != 1 or not (matches[0].text or "").strip():
        raise UnsupportedCCSContract(f"one nonempty {path} is required")
    return matches[0].text.strip()


def _optional(node: ET.Element, path: str) -> str:
    matches = node.findall(path)
    if len(matches) > 1:
        raise UnsupportedCCSContract(f"duplicate {path}")
    return (matches[0].text or "").strip() if matches else ""


def _bool(node: ET.Element, path: str) -> bool:
    value = _text(node, path).lower()
    if value not in {"true", "false"}:
        raise UnsupportedCCSContract(f"unsupported boolean {path}")
    return value == "true"


def _number(text: str, label: str, *, positive: bool = False) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise UnsupportedCCSContract(f"invalid {label}") from exc
    if not isfinite(value) or (positive and value <= 0):
        raise UnsupportedCCSContract(f"nonfinite or invalid {label}")
    return value


def _convention(text: str) -> int:
    table = {"MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "F": ql.Following, "FOLLOWING": ql.Following}
    try:
        return table[text.upper()]
    except KeyError as exc:
        raise UnsupportedCCSContract(f"unsupported convention {text!r}") from exc



def _fields(node: ET.Element, allowed: set[str], *, repeated: set[str] = frozenset()):
    """Reject originally unrepresented economics instead of ignoring XML."""
    tags = [child.tag for child in node]
    if set(tags) - allowed or any(tags.count(tag) > 1 for tag in set(tags) - repeated):
        raise UnsupportedCCSContract(f"unsupported or duplicate field in {node.tag}")


def _index(name: str) -> ql.IborIndex:
    try:
        index = make_index(name)
    except ValueError as exc:
        raise UnsupportedCCSContract(f"unsupported CCS floating index {name!r}") from exc
    if isinstance(index, ql.OvernightIndex):
        raise UnsupportedCCSContract("overnight CCS accrual is unsupported")
    return index

def compile_exposure_ccs(portfolio_xml: bytes, conventions_xml: bytes, *,
                         trade_ids: tuple[str, ...] | None = None) -> CCSContractBook:
    """Compile source CCS swaps with explicit supported schedules and reset terms."""
    try:
        validate_standard_index_declarations(ET.fromstring(conventions_xml), lane="CCS term lane")
    except UnsupportedInputError as exc:
        raise UnsupportedCCSContract(str(exc)) from exc
    convention_sha = sha256(conventions_xml).hexdigest()
    root = ET.fromstring(portfolio_xml)
    if root.tag != "Portfolio":
        raise UnsupportedCCSContract("Portfolio root required")
    _fields(root, {"Trade"}, repeated={"Trade"})
    if trade_ids is not None:
        source_ids = tuple(trade.get("id", "") for trade in root.findall("Trade"))
        if (not trade_ids or len(set(source_ids)) != len(source_ids)
                or len(set(trade_ids)) != len(trade_ids)
                or not set(trade_ids) <= set(source_ids)):
            raise UnsupportedCCSContract("selected CCS identities differ from source portfolio")
        for trade in tuple(root):
            if trade.get("id") not in trade_ids:
                root.remove(trade)
    containers = {"Portfolio", "Trade", "Envelope", "NettingSetDetails", "AdditionalFields", "SwapData",
                  "LegData", "Notionals", "Exchanges", "FXReset", "FixedLegData",
                  "FloatingLegData", "Rates", "Spreads", "ScheduleData", "Rules"}
    for node in root.iter():
        if node.tag not in containers and len(node):
            raise UnsupportedCCSContract(f"unsupported nested CCS source field {node.tag}")
        if node.attrib and (node.tag != "Trade" or set(node.attrib) != {"id"}):
            raise UnsupportedCCSContract(f"unsupported CCS source attributes on {node.tag}")
    contracts = []
    ids = set()
    for trade in root.findall("./Trade"):
        _fields(trade, {"TradeType", "Envelope", "SwapData"})
        trade_id = trade.get("id", "")
        if not trade_id or trade_id in ids or _text(trade, "./TradeType") != "Swap":
            raise UnsupportedCCSContract("named Swap trade required")
        ids.add(trade_id)
        envelope = trade.find("./Envelope")
        swap = trade.find("./SwapData")
        if envelope is None or swap is None:
            raise UnsupportedCCSContract("CCS envelope and SwapData required")
        _fields(envelope, {"CounterParty", "NettingSetId", "NettingSetDetails", "AdditionalFields"})
        _fields(swap, {"LegData"}, repeated={"LegData"})
        additional = envelope.find("AdditionalFields")
        if additional is not None and (len(additional) or (additional.text or "").strip()):
            raise UnsupportedCCSContract("CCS additional envelope fields are unsupported")
        counterparty = _text(trade, "./Envelope/CounterParty")
        netting = ore_netting_id(envelope, error=UnsupportedCCSContract)
        legs = trade.findall("./SwapData/LegData")
        if len(legs) != 2:
            raise UnsupportedCCSContract("CCS requires exactly two legs")
        coupons: list[CCSCoupon] = []
        principal: list[CCSPrincipalEvent] = []
        currencies = []
        reset_count = 0
        for leg_no, leg in enumerate(legs):
            _fields(leg, {"LegType", "Payer", "Currency", "Notionals", "DayCounter",
                          "PaymentConvention", "PaymentLag", "NotionalPaymentLag", "PaymentCalendar",
                          "FixedLegData", "FloatingLegData", "ScheduleData"})
            kind = _text(leg, "./LegType")
            if kind not in {"Fixed", "Floating"}:
                raise UnsupportedCCSContract("only fixed and floating CCS legs are supported")
            payer = _bool(leg, "./Payer")
            currency = _text(leg, "./Currency")
            if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
                raise UnsupportedCCSContract("explicit CCS leg currency is required")
            currency = currency.upper()
            currencies.append(currency)
            notionals = leg.find("./Notionals")
            if notionals is None:
                raise UnsupportedCCSContract("CCS notionals are required")
            _fields(notionals, {"Notional", "Exchanges", "FXReset"})
            notional = _number(_text(leg, "./Notionals/Notional"), "notional", positive=True)
            exchanges = leg.find("./Notionals/Exchanges")
            if exchanges is not None:
                _fields(exchanges, {"NotionalInitialExchange", "NotionalFinalExchange",
                                    "NotionalAmortizingExchange"})
            if (exchanges is None or not _bool(exchanges, "./NotionalInitialExchange")
                    or not _bool(exchanges, "./NotionalFinalExchange")
                    or _optional(exchanges, "./NotionalAmortizingExchange")):
                raise UnsupportedCCSContract("only initial/final source principal exchanges are supported")
            reset_node = leg.find("./Notionals/FXReset")
            fx_convention = None
            if reset_node is not None:
                reset_count += 1
                _fields(reset_node, {"ForeignCurrency", "ForeignAmount", "FXIndex",
                                     "FixingDays", "StartDate"})
                foreign_currency = _text(reset_node, "./ForeignCurrency").upper()
                fx_reference = _text(reset_node, "./FXIndex")
                try:
                    fx_convention = resolve_ore_fx_fixing_conventions(
                        conventions_xml, {fx_reference})[fx_reference]
                    fixing_days = int(_text(reset_node, "./FixingDays"))
                except (ValueError, KeyError) as exc:
                    raise UnsupportedCCSContract(f"unsupported selected FX reset convention: {exc}") from exc
                if ({currency, foreign_currency} != {fx_convention.base_currency,
                                                      fx_convention.quote_currency}
                        or fixing_days != fx_convention.settlement_days
                        or _optional(reset_node, "./StartDate") or reset_count > 1):
                    raise UnsupportedCCSContract("unsupported FX reset terms")
                source_tokens = fx_reference.split("-")
                if source_tokens[-2:] != [fx_convention.base_currency, fx_convention.quote_currency]:
                    raise UnsupportedCCSContract("FX index name differs from selected currency convention")
                resolved_fx_reference = "-".join((*source_tokens[:-2], foreign_currency, currency))
                foreign_amount = _number(_text(reset_node, "./ForeignAmount"),
                                         "foreign amount", positive=True)
            else:
                foreign_amount = None
            rules = leg.find("./ScheduleData/Rules")
            if rules is None:
                raise UnsupportedCCSContract("rule schedule required")
            _fields(leg.find("./ScheduleData"), {"Rules"})
            _fields(rules, {"Calendar", "Rule", "StartDate", "EndDate", "Tenor", "Convention",
                            "TermConvention", "FirstDate", "LastDate", "EndOfMonth"})
            rule_name = _text(rules, "./Rule")
            if (rule_name not in {"Forward", "Backward"} or
                    any(_optional(rules, f"./{field}") for field in ("FirstDate", "LastDate", "EndOfMonth"))):
                raise UnsupportedCCSContract("unsupported schedule rule or calendar")
            try:
                schedule_calendar = _calendar(_text(rules, "./Calendar"))
            except ValueError as exc:
                raise UnsupportedCCSContract("unsupported source CCS schedule calendar") from exc
            start, end = _date(_text(rules, "./StartDate")), _date(_text(rules, "./EndDate"))
            tenor = ql.Period(_text(rules, "./Tenor"))
            convention = _convention(_text(rules, "./Convention"))
            term_convention = _convention(_text(rules, "./TermConvention"))
            payment_convention = _convention(_text(leg, "./PaymentConvention"))
            if _optional(leg, "./PaymentLag") or _optional(leg, "./NotionalPaymentLag") or _optional(leg, "./PaymentCalendar"):
                raise UnsupportedCCSContract("payment lag/calendar override is unsupported")
            generation_rule = (ql.DateGeneration.Forward if rule_name == "Forward"
                               else ql.DateGeneration.Backward)
            schedule = list(ql.Schedule(_ql(start), _ql(end), tenor, schedule_calendar, convention,
                                        term_convention, generation_rule, False))
            if len(schedule) < 2:
                raise UnsupportedCCSContract("empty CCS schedule")
            dc = _text(leg, "./DayCounter")
            if dc not in {"A360", "ACT/ACT"}:
                raise UnsupportedCCSContract("unsupported CCS coupon day counter")
            day_counter = ql.Actual360() if dc == "A360" else ql.ActualActual(ql.ActualActual.ISDA)
            if kind == "Fixed":
                fixed = leg.find("./FixedLegData")
                if fixed is None or leg.find("./FloatingLegData") is not None:
                    raise UnsupportedCCSContract("fixed CCS leg data differs from its type")
                _fields(fixed, {"Rates"})
                rates = fixed.find("./Rates")
                if rates is None:
                    raise UnsupportedCCSContract("fixed CCS rate required")
                _fields(rates, {"Rate"})
                fixed_rate = _number(_text(leg, "./FixedLegData/Rates/Rate"), "fixed rate")
                index_name, spread, ibor = None, 0.0, None
            else:
                floating = leg.find("./FloatingLegData")
                if floating is None or leg.find("./FixedLegData") is not None:
                    raise UnsupportedCCSContract("floating CCS leg data differs from its type")
                _fields(floating, {"Index", "Spreads", "IsInArrears", "FixingDays"})
                spreads = floating.find("./Spreads")
                if spreads is None:
                    raise UnsupportedCCSContract("floating CCS spread required")
                _fields(spreads, {"Spread"})
                index_name = _text(leg, "./FloatingLegData/Index")
                ibor = _index(index_name)
                if ibor.currency().code() != currency:
                    raise UnsupportedCCSContract("floating index currency differs from leg")
                spread = _number(_text(leg, "./FloatingLegData/Spreads/Spread"), "spread")
                fixed_rate = None
                if _optional(leg, "./FloatingLegData/IsInArrears").lower() not in {"", "false"}:
                    raise UnsupportedCCSContract("in-arrears CCS leg is unsupported")
                if _optional(leg, "./FloatingLegData/FixingDays") not in {"", str(ibor.fixingDays())}:
                    raise UnsupportedCCSContract("floating fixing lag differs from named index")
            for number, (left, right) in enumerate(zip(schedule, schedule[1:]), 1):
                accrual_start, accrual_end = _py(left), _py(right)
                payment = _py(schedule_calendar.advance(right, 0, ql.Days, payment_convention))
                fx_reset = None
                if reset_node is not None and number > 1:
                    assert fx_convention is not None
                    fx_fixing = _py(fx_convention.fixing_calendar.advance(left, -fixing_days, ql.Days))
                    fx_reset = ResetNotional(foreign_currency=foreign_currency,
                        foreign_amount=foreign_amount, source_fx_index=fx_reference,
                        resolved_fx_index=resolved_fx_reference, fixing_date=fx_fixing,
                        domestic_currency=currency, fx_base_currency=fx_convention.base_currency,
                        fx_quote_currency=fx_convention.quote_currency)
                fixed_notional = notional if fx_reset is None else None
                fixing = (_py(ibor.fixingCalendar().advance(left, -ibor.fixingDays(), ql.Days, ql.Preceding))
                          if ibor is not None else None)
                accrual = float(day_counter.yearFraction(left, right))
                spec = (CashflowSpec(trade_id, leg_no, number, payment, accrual_start,
                                     accrual_end, accrual, notional, payer, currency,
                                     fixed_rate, index_name, spread, fixing,
                                     coupon_day_count="ACT/ACT.ISDA" if dc == "ACT/ACT" else dc)
                        if fixed_notional is not None else None)
                coupons.append(CCSCoupon(trade_id, leg_no, number, accrual_start,
                                         accrual_end, payment, accrual, currency, payer,
                                         fixed_rate, index_name, spread, fixing,
                                         fixed_notional, fx_reset, spec))
                # ORE's reset leg creates start/end flows for each coupon using
                # the same FX fixing. The first coupon uses explicit domestic N.
                if number == 1 or reset_node is not None:
                    for kind_name, direction, flow_day in (("start", -1, accrual_start),
                                                           ("end", 1, accrual_end)):
                        principal.append(CCSPrincipalEvent(
                            trade_id, leg_no, f"{trade_id}:{leg_no}:{number}:{kind_name}",
                            kind_name, flow_day, currency, payer, direction,
                            fixed_notional, fx_reset))
            if reset_node is None and len(schedule) > 2:
                # Nonresetting leg has only one initial/final pair, already
                # emitted for period one; move its final event to maturity.
                last = principal[-1]
                principal[-1] = CCSPrincipalEvent(last.trade_id, last.leg_no, last.event_id,
                                                 last.kind, _py(schedule[-1]), last.currency,
                                                 last.payer, last.leg_direction,
                                                 last.fixed_notional, last.reset_notional)
        if len(set(currencies)) != 2:
            raise UnsupportedCCSContract("CCS legs must have distinct currencies")
        if any({coupon.reset_notional.foreign_currency, coupon.currency} != set(currencies)
               for coupon in coupons if coupon.reset_notional is not None):
            raise UnsupportedCCSContract("FX reset currencies must match both CCS legs")
        contracts.append(CCSContract(trade_id, counterparty, netting, tuple(coupons),
                                     tuple(principal), tuple(currencies)))
    if not contracts:
        raise UnsupportedCCSContract("CCS portfolio must contain source trades")
    return CCSContractBook(tuple(contracts), sha256(portfolio_xml).hexdigest(), convention_sha)
