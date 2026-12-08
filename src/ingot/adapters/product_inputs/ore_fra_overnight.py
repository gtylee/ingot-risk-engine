"""Resolve simple advance-settled FRA and fixed/averaged/compounded overnight legs from raw ORE terms."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_trade_validation import validate_leg, UnsupportedTradeTerm
from ingot.adapters.ore_xml import _date_ore
from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError


def text(node: ET.Element, path: str) -> str:
    children=node.findall(path)
    if len(children)!=1 or not (children[0].text or "").strip():
        raise UnsupportedInputError(f"FRA/overnight source field {path!r} missing or ambiguous")
    return children[0].text.strip()


def _number(node,path):
    value=float(text(node,path))
    if not isfinite(value):raise UnsupportedInputError(f"nonfinite source term {path}")
    return value


def _bool(value):
    if value.casefold() not in {"true","false"}:
        raise UnsupportedInputError("source boolean must be true or false")
    return value.casefold()=="true"


def _date(node,path):
    return _date_ore(text(node,path),path)


def _py(day):
    return date(day.year(),day.month(),day.dayOfMonth())


def _validate_trade_envelope(trade: ET.Element, product: str, data_tag: str) -> None:
    """Accept only the represented source contract and inactive envelope metadata.

    ORE interprets material AdditionalFields (including discount_curve)
    and trade actions. The default market cannot replace those economics.
    """
    identifier=(trade.get("id") or "").strip()
    required={"TradeType","Envelope",data_tag}
    if (not identifier or set(trade.attrib)!={"id"} or len(trade)!=len(required)
            or {child.tag for child in trade}!=required
            or any(child.attrib for child in trade)
            or len(trade.find("TradeType"))):
        raise UnsupportedInputError(f"unsupported or duplicate source {product} trade fields in {identifier!r}")
    if text(trade,"TradeType")!=product:
        raise UnsupportedInputError(f"source trade {identifier!r} is not {product}")
    envelope=trade.find("Envelope")
    if envelope is None:
        raise UnsupportedInputError(f"source {product} trade {identifier!r} requires an Envelope")
    names=[child.tag for child in envelope]
    if (len(set(names))!=len(names)
            or not {"CounterParty","NettingSetId"}<=set(names)
            or set(names)-{"CounterParty","NettingSetId","AdditionalFields"}
            or (envelope.text or "").strip()
            or any(child.attrib or len(child) for child in envelope if child.tag!="AdditionalFields")):
        raise UnsupportedInputError(f"unsupported source {product} Envelope in {identifier!r}")
    for field in ("CounterParty","NettingSetId"):
        text(envelope,field)
    extras=envelope.find("AdditionalFields")
    if extras is not None and (extras.attrib or (extras.text or "").strip() or len(extras)):
        raise UnsupportedInputError(f"unsupported material source {product} AdditionalFields in {identifier!r}")


@dataclass(frozen=True,slots=True)
class FraTerms:
    currency: str
    index_name: str
    notional: float
    strike: float
    long: bool
    start: date
    end: date
    adjusted_end: date
    fixing: date
    accrual: float


def resolve_fra(trade: ET.Element)->FraTerms:
    _validate_trade_envelope(trade,"ForwardRateAgreement","ForwardRateAgreementData")
    data=trade.find("ForwardRateAgreementData")
    required={"StartDate","EndDate","Currency","Index","LongShort","Strike","Notional"}
    if data is None or len(data)!=len(required) or {child.tag for child in data}!=required or any(child.attrib or len(child) for child in data):
        raise UnsupportedInputError("FRA terms are missing, duplicated or unsupported")
    start,end=_date(data,"StartDate"),_date(data,"EndDate")
    ccy,name=text(data,"Currency").upper(),text(data,"Index")
    convention=resolve_index(name)
    index=make_index(name)
    if convention.currency!=ccy or not isinstance(index,ql.IborIndex) or isinstance(index,ql.OvernightIndex):
        raise UnsupportedInputError("FRA requires the named term index in its own currency")
    if end<=start or _number(data,"Notional")<=0:
        raise UnsupportedInputError("FRA dates and notional must be positive")
    position=text(data,"LongShort").casefold()
    if position not in {"long","short"}:raise UnsupportedInputError("FRA position must be Long or Short")
    qstart=ql.Date.from_date(start)
    qend=index.fixingCalendar().adjust(ql.Date.from_date(end),index.businessDayConvention())
    accrual=float(index.dayCounter().yearFraction(qstart,qend))
    if accrual<=0:raise UnsupportedInputError("FRA accrual must be positive")
    return FraTerms(ccy,name,_number(data,"Notional"),_number(data,"Strike"),position=="long",
                    start,end,_py(qend),_py(index.fixingDate(qstart)),accrual)


@dataclass(frozen=True,slots=True)
class OvernightCoupon:
    start: date
    end: date
    payment: date
    accrual: float
    value_dates: tuple[date,...]=()
    fixing_dates: tuple[date,...]=()


@dataclass(frozen=True,slots=True)
class OvernightLegTerms:
    currency: str
    notional: float
    payer: bool
    fixed_rate: float | None
    index_name: str | None
    spread: float
    coupons: tuple[OvernightCoupon,...]
    averaged: bool | None


def resolve_overnight_leg(leg: ET.Element)->OvernightLegTerms:
    if leg.attrib:
        raise UnsupportedInputError("unsupported overnight LegData attributes")
    kind=text(leg,"LegType")
    if kind not in {"Fixed","Floating"}:raise UnsupportedInputError("only fixed or overnight swap legs supported")
    # Consume the one extra product term explicitly and validate all other
    # leg terms with the shared ordinary coupon validation. No unsupported
    # economics (principal exchange, payment lag, reset, cap/floor) are ignored.
    checked=deepcopy(leg)
    averaged = None
    if kind=="Floating":
        floating=checked.find("FloatingLegData")
        if floating is None:
            raise UnsupportedInputError("overnight floating leg data is required")
        # Native defaults IsAveraged=false and overnight IsInArrears=true.
        # In-advance means a different rate-computation period, not merely a
        # fixing-lag change. Only the current coupon's computation period is
        # represented here.
        flags=floating.findall("IsAveraged")
        if len(flags)>1 or any(node.attrib or len(node) for node in flags):
            raise UnsupportedInputError("invalid or ambiguous overnight averaging flag")
        averaged=_bool(text(floating,"IsAveraged")) if flags else False
        if flags:
            floating.remove(flags[0])
        arrears=floating.findall("IsInArrears")
        if len(arrears)>1 or any(node.attrib or len(node) for node in arrears):
            raise UnsupportedInputError("invalid or ambiguous overnight arrears flag")
        if arrears and not _bool(text(floating,"IsInArrears")):
            raise UnsupportedInputError("overnight in-advance computation period is unsupported")
    try:validate_leg(checked)
    except UnsupportedTradeTerm as error:raise UnsupportedInputError(str(error)) from error
    currency=text(leg,"Currency").upper()
    payer=_bool(text(leg,"Payer"))
    notional=_number(leg,"./Notionals/Notional")
    if notional<=0:raise UnsupportedInputError("swap notional must be positive")
    day_count=day_counter(text(leg,"DayCounter"))
    rules=leg.find("./ScheduleData/Rules")
    if rules is None:raise UnsupportedInputError("overnight leg requires rule-based schedule")
    start,end=_date(rules,"StartDate"),_date(rules,"EndDate")
    if end<=start:raise UnsupportedInputError("invalid swap schedule range")
    calendar=_calendar(text(rules,"Calendar"))
    convention=_convention(text(rules,"Convention"))
    terminal=_convention(text(rules,"TermConvention"))
    payment_convention=_convention(text(leg,"PaymentConvention"))
    rule=text(rules,"Rule").casefold()
    if rule not in {"forward","backward"}:raise UnsupportedInputError("unsupported swap schedule direction")
    direction=ql.DateGeneration.Forward if rule=="forward" else ql.DateGeneration.Backward
    eom=_bool(rules.findtext("EndOfMonth","false"))
    first=rules.findtext("FirstDate","").strip();last=rules.findtext("LastDate","").strip()
    schedule=ql.Schedule(ql.Date.from_date(start),ql.Date.from_date(end),ql.Period(text(rules,"Tenor")),
        calendar,convention,terminal,direction,eom,
        ql.Date.from_date(_date_ore(first,"FirstDate")) if first else ql.Date(),
        ql.Date.from_date(_date_ore(last,"LastDate")) if last else ql.Date())
    fixed_rate=None;name=None;spread=0.;index=None;lag=None
    if kind=="Fixed":
        fixed_rate=_number(leg,"./FixedLegData/Rates/Rate")
    else:
        floating=leg.find("FloatingLegData")
        name=text(floating,"Index"); index=make_index(name)
        if not isinstance(index,ql.OvernightIndex) or resolve_index(name).currency!=currency:
            raise UnsupportedInputError("overnight floating leg requires matching overnight index currency")
        spread=float(floating.findtext("./Spreads/Spread","0"))
        lag=int(text(floating,"FixingDays"))
        if lag<0 or not isfinite(spread):raise UnsupportedInputError("overnight spread/fixing lag invalid")
    coupons=[]
    for left,right in zip(tuple(schedule),tuple(schedule)[1:]):
        payment=calendar.adjust(right,payment_convention)
        accrual=float(day_count.yearFraction(left,right))
        if accrual<=0:raise UnsupportedInputError("invalid overnight swap accrual")
        values=();fixings=()
        if index is not None:
            index_calendar=index.fixingCalendar()
            grid=tuple(ql.Schedule(left,right,ql.Period(1,ql.Days),index_calendar,
                                  ql.Following,ql.Following,ql.DateGeneration.Backward,False))
            # Both native overnight coupon families use these accrual-boundary
            # value dates in their supported in-arrears configuration. Reject mismatched calendars until truncation is supported.
            if grid[0]!=left or grid[-1]!=right:
                raise UnsupportedInputError("overnight coupon accrual endpoints must be index business days")
            values=tuple(_py(value) for value in grid)
            fixings=tuple(_py(index_calendar.advance(value,-lag,ql.Days,ql.Preceding)) for value in grid[:-1])
        coupons.append(OvernightCoupon(_py(left),_py(right),_py(payment),accrual,values,fixings))
    return OvernightLegTerms(currency,notional,payer,fixed_rate,name,spread,tuple(coupons),averaged)


def resolve_overnight_swap(trade: ET.Element):
    _validate_trade_envelope(trade,"Swap","SwapData")
    data=trade.find("SwapData")
    if data is None or not len(data) or any(child.tag!="LegData" for child in data):
        raise UnsupportedInputError("overnight swap requires explicit simple LegData")
    legs=tuple(resolve_overnight_leg(leg) for leg in data)
    if len({leg.currency for leg in legs})!=1:
        raise UnsupportedInputError("overnight swap must be same-currency; use CCS adapter for cross-currency")
    return legs



def source_fixings(path: Path, asof: date, index_names) -> dict[tuple[str,date],float]:
    """Bind selected index histories once; reject conflicting or invalid source fixings."""
    names=set(index_names)
    result={}
    for line in path.read_text().splitlines():
        fields=line.partition("#")[0].split()
        if len(fields)!=3 or fields[1] not in names:
            continue
        raw_day,name,raw_value=fields
        day=_date_ore(raw_day,"fixing date")
        if day>asof:
            continue
        value=float(raw_value)
        key=(name,day)
        if not isfinite(value) or (key in result and result[key]!=value):
            raise UnsupportedInputError("invalid or conflicting source fixing history")
        result[key]=value
    return result
