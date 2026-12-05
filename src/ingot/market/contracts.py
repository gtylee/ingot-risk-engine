"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from ingot.conventions.indices import make_index, resolve_index, resolve_index_dates
from .conventions import _bday, _calendar, _date, _day_counter, _period, _pydate


def _schedules(leg: SwapLeg) -> tuple[list[tuple[date, date, date]], ql.Calendar]:
    calendar = _calendar(leg.calendar)
    schedule = ql.Schedule(_date(leg.start), _date(leg.end), _period(leg.tenor), calendar,
                           _bday(leg.convention), _bday(leg.term_convention),
                           ql.DateGeneration.Forward, False)
    dates = [_pydate(d) for d in schedule]
    periods = []
    payment_convention = _bday(leg.convention)
    for start, end in zip(dates, dates[1:]):
        pay = _pydate(calendar.adjust(_date(end), payment_convention))
        periods.append((start, end, pay))
    return periods, calendar


def compile_cashflow_specs(request: RunRequest) -> tuple[CashflowSpec, ...]:
    """Compile swap dates and contractual amounts without market evaluation.

    ``accrual`` is the paid coupon's day-count fraction. Floating-index accrual
    is kept separate where the contract has a distinct index convention. The
    resulting immutable specs can be evaluated against a deterministic market
    or reused by the supported pathwise swap pricer.
    """
    specs: list[CashflowSpec] = []
    for trade in request.portfolio:
        if not isinstance(trade, Swap):
            continue
        for leg_no, leg in enumerate(trade.legs):
            periods, calendar = _schedules(leg)
            dc = _day_counter(leg.day_count)
            for cashflow_no, (start, end, pay) in enumerate(periods, start=1):
                accrual = dc.yearFraction(_date(start), _date(end))
                fixing_date = None
                index_maturity_date = None
                index_value_date = None
                index_accrual = None
                index_day_count = None
                if leg.leg_type == "float":
                    try:
                        convention = resolve_index(leg.index)
                        if convention.overnight:
                            raise ValueError("overnight indexes are not supported by this term-swap compiler")
                        index = make_index(leg.index)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"unsupported floating index {leg.index!r}: {exc}"
                        ) from exc
                    fixing_calendar = index.fixingCalendar()
                    start_date = _date(start)
                    fixing_qld = (index.fixingDate(start_date)
                                  if leg.fixing_days == index.fixingDays()
                                  else fixing_calendar.advance(start_date, -leg.fixing_days,
                                                               ql.Days, ql.Preceding))
                    fixing_date = _pydate(fixing_qld)
                    try:
                        named = resolve_index_dates(leg.index, fixing_date)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"cannot resolve fixing date for {leg.index!r}: {exc}"
                        ) from exc
                    index_value_date = named.value_date
                    index_maturity_date = named.maturity_date
                    index_accrual = named.index_accrual
                    index_day_count = named.convention.day_count
                specs.append(CashflowSpec(
                    trade.trade_id, leg_no, cashflow_no, pay, start, end,
                    accrual, leg.notional, leg.payer, leg.currency,
                    fixed_rate=leg.fixed_rate, index=leg.index,
                    spread=leg.spread, fixing_date=fixing_date,
                    index_maturity_date=index_maturity_date,
                    index_value_date=index_value_date,
                    index_accrual=index_accrual,
                    index_day_count=index_day_count,
                    coupon_day_count=leg.day_count,
                ))
    return tuple(specs)


def compile_capfloor_contracts(context: ValuationContext, trades: tuple[CapFloorTrade, ...]):
    """Compile contractual cap/floor optionlet dates without market quotes.

    Each row retains both index accrual (for the forward rate) and coupon
    accrual (for the paid amount); conflating those fractions changes the
    payoff when the conventions differ.
    """
    from ingot.capfloor import CapFloorContract, CapFloorOptionlet

    contracts = []
    for trade in trades:
        try:
            convention = resolve_index(trade.index, tenor=trade.index_period)
            if convention.overnight:
                raise ValueError("overnight indexes are not supported for cap/floor optionlets")
            index = make_index(convention.name)
        except ValueError as exc:
            raise UnsupportedInputError(
                f"unsupported cap/floor index {trade.index!r}: {exc}"
            ) from exc
        index_dc = _day_counter(trade.index_day_count)
        if index_dc.name() != index.dayCounter().name():
            raise UnsupportedInputError(
                f"cap/floor index day count {trade.index_day_count!r} does not match "
                f"registered {trade.index!r} convention {index.dayCounter().name()!r}"
            )
        calendar = _calendar(trade.calendar)
        schedule = ql.Schedule(_date(trade.start), _date(trade.end), _period(trade.index_period),
            calendar, _bday(trade.convention), _bday(trade.term_convention),
            ql.DateGeneration.Forward, False)
        dates = [_pydate(d) for d in schedule]
        coupon_dc = _day_counter(trade.coupon_day_count)
        rows = []
        for start, end in zip(dates, dates[1:]):
            start_date = _date(start)
            fixing_qld = (index.fixingDate(start_date)
                          if trade.fixing_days == index.fixingDays()
                          else index.fixingCalendar().advance(start_date, -trade.fixing_days,
                                                              ql.Days, ql.Preceding))
            fixing = _pydate(fixing_qld)
            pay = _pydate(calendar.adjust(_date(end), _bday(trade.convention)))
            rows.append(CapFloorOptionlet(
                fixing, pay, start, end,
                index_dc.yearFraction(_date(start), _date(end)),
                coupon_dc.yearFraction(_date(start), _date(end)),
                trade.notional, trade.strike, trade.gearing, trade.spread,
            ))
        contracts.append(CapFloorContract(
            trade.trade_id, trade.currency, trade.index, trade.option_type,
            trade.position, tuple(rows), trade.index_day_count,
            trade.coupon_day_count, trade.index_period,
        ))
    return tuple(contracts)


def capfloor_calibration_specs(request: RunRequest):
    """Read explicit supported cap/floor surface settings from curve config."""
    from ingot.capfloor import CapFloorCalibrationSpec

    root = ET.parse(request.curve_config_file).getroot()
    supported = {trade.index.upper() for trade in request.portfolio if isinstance(trade, CapFloorTrade)}
    result = {}
    for node in root.findall("./CapFloorVolatilities/CapFloorVolatility"):
        index = (node.findtext("./IborIndex") or "").strip().upper()
        if index not in supported:
            continue
        curve_id = (node.findtext("./CurveId") or "").strip()
        if not curve_id:
            raise ValueError("cap/floor volatility configuration is missing CurveId")
        volatility_type = (node.findtext("./VolatilityType") or "Normal").strip()
        calendar = (node.findtext("./Calendar") or "").strip()
        bdc = (node.findtext("./BusinessDayConvention") or "").strip()
        dc = (node.findtext("./DayCounter") or "").strip()
        include_atm = (node.findtext("./IncludeAtm") or "false").strip().lower() in {"true", "y", "1"}
        period = index.rsplit("-", 1)[-1]
        interpolate_on = (node.findtext("./InterpolateOn") or "TermVolatilities").strip()
        time_interpolation = (node.findtext("./TimeInterpolation") or "LinearFlat").strip()
        strike_interpolation = (node.findtext("./StrikeInterpolation") or "LinearFlat").strip()
        if interpolate_on.lower() not in {"optionletvolatilities", "optionlet"}:
            raise UnsupportedInputError("cap/floor config must explicitly select OptionletVolatilities")
        if time_interpolation.lower() not in {"linear", "linearflat"} or strike_interpolation.lower() not in {"linear", "linearflat"}:
            raise UnsupportedInputError("only linear cap/floor optionlet time/strike interpolation is supported")
        if (node.findtext("./VolatilityType") or "Normal").strip().lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        result[index] = CapFloorCalibrationSpec(
            index, curve_id, period, calendar, bdc, dc,
            input_type="TermVolatilities", volatility_type=volatility_type,
            interpolate_on=interpolate_on, include_atm=include_atm,
            settlement_days=int((node.findtext("./SettlementDays") or "0").strip()),
            quote_currency=(node.findtext("./Currency") or index[:3]).strip(),
        )
    missing = supported - set(result)
    if missing:
        raise UnsupportedInputError(f"missing explicit cap/floor volatility settings for {', '.join(sorted(missing))}")
    return result
