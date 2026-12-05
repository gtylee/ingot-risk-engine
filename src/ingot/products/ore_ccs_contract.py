"""Bounded original ORE Exposure CCS schedules and symbolic principal ledger.

The contract is market-independent. FX-reset principal and coupon notionals
remain formulas until a caller supplies the exact indexed FX fixings.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.domain.cashflows import CashflowSpec


class UnsupportedCCSContract(ValueError):
    pass


# ORE bf423b2bfe863914618ff8062a28c58038a0d0ab raw source bytes.
_PORTFOLIO_SHA256 = "42d5eebd7d8ec7926571312009419703968c983d4b595c003f6dfcbfa1cdde73"
_CONVENTIONS_SHA256 = "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef"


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


def _fx_calendar() -> ql.Calendar:
    # FX-ECB-EUR-USD convention: TARGET,US,UK, SpotDays=2.
    return ql.JointCalendar(ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement),
                            ql.UnitedKingdom())


@dataclass(frozen=True, slots=True)
class ResetNotional:
    foreign_currency: str
    foreign_amount: float
    source_fx_index: str  # FX-ECB-EUR-USD quotes USD per EUR
    resolved_fx_index: str  # ORE resolves USD foreign into EUR domestic
    fixing_date: date
    domestic_currency: str

    def amount(self, source_usd_per_eur: float) -> float:
        return self.foreign_amount / _number(source_usd_per_eur, "source FX fixing", positive=True)


@dataclass(frozen=True, slots=True)
class CCSCoupon:
    trade_id: str
    leg_no: int
    number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual: float
    currency: str
    payer: bool
    fixed_rate: float | None
    index: str | None
    spread: float
    fixing_date: date | None
    fixed_notional: float | None
    reset_notional: ResetNotional | None
    cashflow_spec: CashflowSpec | None


@dataclass(frozen=True, slots=True)
class CCSPrincipalEvent:
    trade_id: str
    leg_no: int
    event_id: str
    kind: str
    payment_date: date
    currency: str
    payer: bool
    leg_direction: int  # -1 at period start, +1 at period end before payer sign
    fixed_notional: float | None
    reset_notional: ResetNotional | None

    def signed_amount(self, source_usd_per_eur: float | None = None) -> float:
        if self.fixed_notional is not None:
            amount = self.fixed_notional
        elif self.reset_notional is not None and source_usd_per_eur is not None:
            amount = self.reset_notional.amount(source_usd_per_eur)
        else:
            raise ValueError("FX-reset principal requires a keyed source USD-per-EUR fixing")
        return self.leg_direction * (-1 if self.payer else 1) * amount


@dataclass(frozen=True, slots=True)
class CCSContract:
    trade_id: str
    counterparty: str
    netting_set: str
    coupons: tuple[CCSCoupon, ...]
    principal_events: tuple[CCSPrincipalEvent, ...]
    currencies: tuple[str, str]


@dataclass(frozen=True, slots=True)
class CCSContractBook:
    contracts: tuple[CCSContract, ...]
    source_sha256: str
    fx_convention_sha256: str

    def resolve_principal(self, fx_fixings: Mapping[tuple[str, date], float]
                          ) -> tuple[tuple[str, str, date, str, float], ...]:
        """Signed ledger keyed by source USD-per-EUR fixings; no valuation FX."""
        rows = []
        for contract in self.contracts:
            for event in contract.principal_events:
                reset = event.reset_notional
                fixing = None if reset is None else fx_fixings.get(
                    (reset.source_fx_index, reset.fixing_date))
                rows.append((contract.trade_id, event.event_id, event.payment_date,
                             event.currency, event.signed_amount(fixing)))
        return tuple(rows)


def _fx_convention(xml: bytes) -> str:
    root = ET.fromstring(xml)
    matches = [node for node in root.iter() if node.findtext("Id") == "FX-ECB-EUR-USD"]
    if len(matches) != 1 or matches[0].tag != "FX":
        raise UnsupportedCCSContract("FX-ECB-EUR-USD convention is missing or duplicate")
    fields = {child.tag: (child.text or "").strip() for child in matches[0]}
    expected = {"Id": "FX-ECB-EUR-USD", "SpotDays": "2", "SourceCurrency": "EUR",
                "TargetCurrency": "USD", "PointsFactor": "10000",
                "AdvanceCalendar": "TARGET,US, UK", "SpotRelative": "true"}
    if fields != expected:
        raise UnsupportedCCSContract("FX reset convention differs from pinned source")
    return sha256(xml).hexdigest()


def _index(name: str) -> ql.IborIndex:
    return {"EUR-EURIBOR-3M": ql.Euribor3M,
            "EUR-EURIBOR-6M": ql.Euribor6M,
            "USD-LIBOR-6M": lambda: ql.USDLibor(ql.Period("6M"))}[name]()


def compile_exposure_ccs(portfolio_xml: bytes, conventions_xml: bytes) -> CCSContractBook:
    """Compile only the three original Exposure CCS swaps, without market values."""
    if (sha256(portfolio_xml).hexdigest() != _PORTFOLIO_SHA256 or
            sha256(conventions_xml).hexdigest() != _CONVENTIONS_SHA256):
        raise UnsupportedCCSContract("raw Exposure CCS source differs from pinned ORE revision")
    convention_sha = _fx_convention(conventions_xml)
    root = ET.fromstring(portfolio_xml)
    if root.tag != "Portfolio":
        raise UnsupportedCCSContract("Portfolio root required")
    contracts = []
    for trade in root.findall("./Trade"):
        trade_id = trade.get("id", "")
        if not trade_id or _text(trade, "./TradeType") != "Swap":
            raise UnsupportedCCSContract("named Swap trade required")
        counterparty = _text(trade, "./Envelope/CounterParty")
        netting = _text(trade, "./Envelope/NettingSetId")
        legs = trade.findall("./SwapData/LegData")
        if len(legs) != 2:
            raise UnsupportedCCSContract("CCS requires exactly two legs")
        coupons: list[CCSCoupon] = []
        principal: list[CCSPrincipalEvent] = []
        currencies = []
        for leg_no, leg in enumerate(legs):
            kind = _text(leg, "./LegType")
            if kind not in {"Fixed", "Floating"}:
                raise UnsupportedCCSContract("only fixed and floating CCS legs are supported")
            payer = _bool(leg, "./Payer")
            currency = _text(leg, "./Currency")
            if currency not in {"EUR", "USD"}:
                raise UnsupportedCCSContract("only source EUR/USD legs are supported")
            currencies.append(currency)
            notional = _number(_text(leg, "./Notionals/Notional"), "notional", positive=True)
            exchanges = leg.find("./Notionals/Exchanges")
            if (exchanges is None or not _bool(exchanges, "./NotionalInitialExchange")
                    or not _bool(exchanges, "./NotionalFinalExchange")
                    or _optional(exchanges, "./NotionalAmortizingExchange")):
                raise UnsupportedCCSContract("only initial/final source principal exchanges are supported")
            reset_node = leg.find("./Notionals/FXReset")
            if reset_node is not None:
                if (currency != "EUR" or _text(reset_node, "./ForeignCurrency") != "USD"
                        or _text(reset_node, "./FXIndex") != "FX-ECB-EUR-USD"
                        or _text(reset_node, "./FixingDays") != "2"
                        or _optional(reset_node, "./StartDate")):
                    raise UnsupportedCCSContract("unsupported FX reset terms")
                foreign_amount = _number(_text(reset_node, "./ForeignAmount"),
                                         "foreign amount", positive=True)
            else:
                foreign_amount = None
            rules = leg.find("./ScheduleData/Rules")
            if rules is None:
                raise UnsupportedCCSContract("rule schedule required")
            if (_text(rules, "./Calendar") != "TARGET" or
                    _text(rules, "./Rule") != "Forward" or
                    any(_optional(rules, f"./{field}") for field in ("FirstDate", "LastDate", "EndOfMonth"))):
                raise UnsupportedCCSContract("unsupported schedule rule or calendar")
            start, end = _date(_text(rules, "./StartDate")), _date(_text(rules, "./EndDate"))
            tenor = ql.Period(_text(rules, "./Tenor"))
            convention = _convention(_text(rules, "./Convention"))
            term_convention = _convention(_text(rules, "./TermConvention"))
            payment_convention = _convention(_text(leg, "./PaymentConvention"))
            if _optional(leg, "./PaymentLag") or _optional(leg, "./NotionalPaymentLag") or _optional(leg, "./PaymentCalendar"):
                raise UnsupportedCCSContract("payment lag/calendar override is unsupported")
            schedule = list(ql.Schedule(_ql(start), _ql(end), tenor, ql.TARGET(), convention,
                                        term_convention, ql.DateGeneration.Forward, False))
            if len(schedule) < 2:
                raise UnsupportedCCSContract("empty CCS schedule")
            dc = _text(leg, "./DayCounter")
            if dc not in {"A360", "ACT/ACT"}:
                raise UnsupportedCCSContract("unsupported CCS coupon day counter")
            day_counter = ql.Actual360() if dc == "A360" else ql.ActualActual(ql.ActualActual.ISDA)
            if kind == "Fixed":
                fixed_rate = _number(_text(leg, "./FixedLegData/Rates/Rate"), "fixed rate")
                index_name, spread, ibor = None, 0.0, None
            else:
                index_name = _text(leg, "./FloatingLegData/Index")
                if index_name not in {"EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M"}:
                    raise UnsupportedCCSContract("unsupported CCS floating index")
                ibor = _index(index_name)
                spread = _number(_text(leg, "./FloatingLegData/Spreads/Spread"), "spread")
                fixed_rate = None
                if _optional(leg, "./FloatingLegData/IsInArrears").lower() not in {"", "false"}:
                    raise UnsupportedCCSContract("in-arrears CCS leg is unsupported")
                if _optional(leg, "./FloatingLegData/FixingDays") not in {"", "2"}:
                    raise UnsupportedCCSContract("floating fixing lag differs from named index")
            for number, (left, right) in enumerate(zip(schedule, schedule[1:]), 1):
                accrual_start, accrual_end = _py(left), _py(right)
                payment = _py(ql.TARGET().advance(right, 0, ql.Days, payment_convention))
                fx_reset = None
                if reset_node is not None and number > 1:
                    fx_fixing = _py(_fx_calendar().advance(left, -2, ql.Days))
                    fx_reset = ResetNotional("USD", foreign_amount, "FX-ECB-EUR-USD",
                                             "FX-ECB-USD-EUR", fx_fixing, "EUR")
                fixed_notional = notional if fx_reset is None else None
                fixing = _py(ibor.fixingDate(left)) if ibor is not None else None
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
        if set(currencies) != {"EUR", "USD"}:
            raise UnsupportedCCSContract("CCS legs must have distinct EUR and USD currencies")
        contracts.append(CCSContract(trade_id, counterparty, netting, tuple(coupons),
                                     tuple(principal), tuple(currencies)))
    if len(contracts) != 3 or {item.trade_id for item in contracts} != {
            "CCSwap", "XCCY_Swap_EUR_USD", "XCCY_Swap_EUR_USD_RESET"}:
        raise UnsupportedCCSContract("only the three original Exposure CCS trades are accepted")
    return CCSContractBook(tuple(contracts), sha256(portfolio_xml).hexdigest(), convention_sha)
