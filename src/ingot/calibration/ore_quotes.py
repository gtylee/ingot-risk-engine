"""Strict parser for raw ORE-format normal-volatility swaption quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path

import QuantLib as ql

from ingot.calibration.lgm.swaption import (
    DateDiscountCurve, _calendar_from_name, _configured_ibor_index,
    compile_instrument,
)
from ingot.calibration.lgm.types import SwaptionConvention, SwaptionQuote, _conventions_for_basket


@dataclass(frozen=True, slots=True)
class SwaptionQuoteSpec:
    expiry: str
    term: str
    strike: str = "ATM"
    payer: bool = True

    def __post_init__(self):
        if not self.expiry.strip() or not self.term.strip(): raise ValueError("expiry and term specs must be non-empty")
        if not isinstance(self.payer,bool): raise ValueError("payer must be boolean")
        object.__setattr__(self,"expiry",self.expiry.strip().upper())
        object.__setattr__(self,"term",self.term.strip().upper())
        object.__setattr__(self,"strike",self.strike.strip())


def _date(value: str) -> date:
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try: return datetime.strptime(value,fmt).date()
        except ValueError: pass
    raise ValueError(f"unsupported market-data date {value!r}")


def parse_ore_swaption_quotes(source: str | Path, asof: date, specs: tuple[SwaptionQuoteSpec, ...] | list[SwaptionQuoteSpec], curve: DateDiscountCurve, convention: SwaptionConvention | tuple[SwaptionConvention, ...] | list[SwaptionConvention], *, settlement_days: int | None = None, volatility_reference_date: date | None = None, volatility_day_counter: str = "ACT/365F", projection_curve: DateDiscountCurve | None = None) -> tuple[SwaptionQuote, ...]:
    """Read explicit ``SWAPTION/RATE_NVOL/<CCY>/expiry/term/ATM`` raw quotes.

    Specs are explicit so missing entries fail closed; no volatility surface
    interpolation or native/reference calibration output is consulted.
    """
    if not specs: raise ValueError("at least one explicit swaption quote spec is required")
    if settlement_days is not None and (isinstance(settlement_days,bool)
            or not isinstance(settlement_days,int) or settlement_days<0):
        raise ValueError("settlement_days must be a non-negative integer")
    resolved_conventions = _conventions_for_basket(convention, len(specs))
    currency = resolved_conventions[0].profile.currency
    if any(item.profile.currency != currency for item in resolved_conventions):
        raise ValueError("one raw ORE quote basket must use one configured currency")
    if volatility_reference_date is not None and volatility_reference_date != asof:
        raise ValueError("volatility reference date must match quote asof")
    if isinstance(source,Path) or (isinstance(source,str) and "\n" not in source and Path(source).exists()):
        lines=Path(source).read_text(encoding="utf-8").splitlines()
    else:
        lines=str(source).splitlines()
    date_tokens={asof.strftime("%Y%m%d"),asof.isoformat()}
    prefix=f"SWAPTION/RATE_NVOL/{currency}/"
    raw: dict[tuple[str,str,str],tuple[float,str]]={}
    for line in lines:
        fields=line.split()
        if len(fields)<3 or fields[0] not in date_tokens or not fields[1].startswith(prefix): continue
        key=fields[1][len(prefix):].split("/")
        if len(key)!=3 or key[2].upper()!="ATM": continue
        value=float(fields[2])
        if not isfinite(value) or value<0: raise ValueError(f"invalid normal volatility quote {fields[1]!r}")
        quote_key=(key[0].upper(),key[1].upper(),key[2].upper())
        if quote_key in raw: raise ValueError(f"duplicate market quote {fields[1]!r}")
        line_digest=sha256(" ".join(fields[:3]).encode("utf-8")).hexdigest()
        raw[quote_key]=(value,f"ore-line-sha256:{line_digest}")
    result=[]; seen=set()
    for spec, resolved_convention in zip(specs, resolved_conventions):
        profile = resolved_convention.profile
        calendar = _calendar_from_name(profile.calendar)
        index = _configured_ibor_index(profile)
        swap_calendar = index.fixingCalendar()
        if settlement_days is not None and settlement_days != index.fixingDays():
            raise ValueError("settlement_days must match the configured swap index fixing days")
        bdc={"FOLLOWING":ql.Following,"MODIFIEDFOLLOWING":ql.ModifiedFollowing,"MODIFIED FOLLOWING":ql.ModifiedFollowing}.get(resolved_convention.business_day_convention.upper())
        if bdc is None: raise ValueError(f"unsupported business-day convention {resolved_convention.business_day_convention!r}")
        k=(spec.expiry,spec.term,"ATM")
        if k in seen: raise ValueError(f"duplicate quote specification {spec.expiry} x {spec.term}")
        seen.add(k)
        try: volatility,quote_provenance=raw[k]
        except KeyError as exc: raise ValueError(f"missing normal swaption quote {currency} {spec.expiry} x {spec.term}") from exc
        expiry_q=calendar.advance(ql.Date(asof.day,asof.month,asof.year),ql.Period(spec.expiry),bdc)
        start_q=swap_calendar.advance(expiry_q,index.fixingDays(),ql.Days,
                                      index.businessDayConvention())
        end_q=swap_calendar.advance(start_q,ql.Period(spec.term),
                                    index.businessDayConvention())
        def pydate(d): return date(d.year(),d.month(),d.dayOfMonth())
        expiry,start,end=pydate(expiry_q),pydate(start_q),pydate(end_q)
        strike_text=spec.strike.strip()
        if strike_text.upper()!="ATM":
            if resolved_convention.smile_policy != "flat_normal": raise ValueError("numeric strikes on ATM market quotes require smile_policy='flat_normal'")
            try: strike=float(strike_text)
            except ValueError as exc: raise ValueError(f"unsupported strike {strike_text!r}; use ATM or a numeric rate") from exc
        else:
            provisional=SwaptionQuote(f"{currency}-{spec.expiry}x{spec.term}-ATM",expiry,start,end,None,volatility,spec.payer,provenance=quote_provenance,volatility_reference_date=volatility_reference_date or asof,volatility_day_counter=volatility_day_counter)
            strike=compile_instrument(provisional,asof,curve,resolved_convention,projection_curve=projection_curve).forward
        qid=f"{currency}-{spec.expiry}x{spec.term}-{strike_text.upper()}"
        result.append(SwaptionQuote(qid,expiry,start,end,strike,volatility,spec.payer,provenance=quote_provenance,volatility_reference_date=volatility_reference_date or asof,volatility_day_counter=volatility_day_counter))
    return tuple(result)
