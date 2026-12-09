"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from datetime import date
from typing import Mapping
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, IndexOverrideSpec, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from ingot.conventions.indices import find_index_override, make_index, resolve_index, resolve_index_dates
from .ql_conventions import _bday, _source_calendar, _date, _day_counter, _period, _pydate


def _schedules(leg: SwapLeg) -> tuple[list[tuple[date, date, date]], ql.Calendar]:
    calendar = _source_calendar(leg.calendar)
    schedule = ql.Schedule(_date(leg.start), _date(leg.end), _period(leg.tenor), calendar,
                           _bday(leg.convention), _bday(leg.term_convention),
                           ql.DateGeneration.Forward, False)
    dates = [_pydate(d) for d in schedule]
    periods = []
    payment_convention = _bday(leg.payment_convention or leg.convention)
    for start, end in zip(dates, dates[1:]):
        pay = _pydate(calendar.adjust(_date(end), payment_convention))
        periods.append((start, end, pay))
    return periods, calendar


def compile_cashflow_specs(request: RunRequest, *,
                           index_overrides: Mapping[str, IndexOverrideSpec] | None = None
                           ) -> tuple[CashflowSpec, ...]:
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
                        override = find_index_override(leg.index, tenor=leg.tenor, overrides=index_overrides)
                        convention = resolve_index(leg.index, tenor=leg.tenor, override=override)
                        if convention.overnight:
                            raise ValueError("overnight indexes are not supported by this term-swap compiler")
                        if convention.currency != leg.currency:
                            raise ValueError("floating index currency differs from the local leg currency")
                        index = make_index(leg.index, tenor=leg.tenor, override=override)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"unsupported floating index {leg.index!r}: {exc}"
                        ) from exc
                    fixing_calendar = index.fixingCalendar()
                    start_date = _date(start)
                    fixing_days = (leg.fixing_days if leg.fixing_days_explicit
                                   else index.fixingDays())
                    fixing_qld = (index.fixingDate(start_date)
                                  if fixing_days == index.fixingDays()
                                  else fixing_calendar.advance(start_date, -fixing_days,
                                                               ql.Days, ql.Preceding))
                    fixing_date = _pydate(fixing_qld)
                    try:
                        named = resolve_index_dates(convention.name, fixing_date, override=override)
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


def compile_capfloor_contracts(context: ValuationContext, trades: tuple[CapFloorTrade, ...], *,
                               index_overrides: Mapping[str, IndexOverrideSpec] | None = None):
    """Compile contractual cap/floor optionlet dates without market quotes.

    Each row retains both index accrual (for the forward rate) and coupon
    accrual (for the paid amount); conflating those fractions changes the
    payoff when the conventions differ.
    """
    from ingot.capfloor import CapFloorContract, CapFloorOptionlet
    from ingot.capfloor.overnight import overnight_coupon

    contracts = []
    for trade in trades:
        try:
            tenor = None if trade.in_arrears else trade.index_period
            override = find_index_override(trade.index, tenor=tenor, overrides=index_overrides)
            convention = resolve_index(trade.index, tenor=tenor, override=override)
            if convention.currency != trade.currency:
                raise ValueError("cap/floor index currency differs from trade currency")
            if convention.overnight!=trade.in_arrears:
                raise ValueError("overnight cap/floor requires explicit in-arrears coupon convention")
            index = make_index(convention.name, override=override)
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
        calendar = _source_calendar(trade.calendar)
        schedule = ql.Schedule(_date(trade.start), _date(trade.end), _period(trade.index_period),
            calendar, _bday(trade.convention), _bday(trade.term_convention),
            ql.DateGeneration.Forward, False)
        dates = [_pydate(d) for d in schedule]
        coupon_dc = _day_counter(trade.coupon_day_count)
        rows = []
        for start, end in zip(dates, dates[1:]):
            start_date = _date(start)
            fixing_days = (trade.fixing_days if trade.fixing_days_explicit
                           else index.fixingDays())
            pay = _pydate(calendar.adjust(_date(end), _bday(trade.convention)))
            first_fixing=None
            if convention.overnight:
                if (fixing_days!=index.fixingDays() or trade.gearing!=1. or trade.spread!=0.):
                    raise UnsupportedInputError("overnight cap/floor requires native fixing lag and unit gearing/zero spread")
                coupon=overnight_coupon(index,start,end,pay,trade.notional,coupon_dc)
                first_fixing=_pydate(coupon.fixingDates()[0])
                fixing=_pydate(coupon.fixingDates()[-1])
                if first_fixing<=context.asof:
                    raise UnsupportedInputError("started or historical overnight cap/floor coupons are unsupported")
            else:
                fixing_qld = (index.fixingDate(start_date)
                              if fixing_days == index.fixingDays()
                              else index.fixingCalendar().advance(start_date, -fixing_days,
                                                                  ql.Days, ql.Preceding))
                fixing = _pydate(fixing_qld)
            rows.append(CapFloorOptionlet(
                fixing, pay, start, end,
                index_dc.yearFraction(_date(start), _date(end)),
                coupon_dc.yearFraction(_date(start), _date(end)),
                trade.notional, trade.strike, trade.gearing, trade.spread,
                first_fixing_date=first_fixing,
            ))
        contracts.append(CapFloorContract(
            trade.trade_id, trade.currency, trade.index, trade.option_type,
            trade.position, tuple(rows), trade.index_day_count,
            trade.coupon_day_count, trade.index_period, index_override=override,
            fixing_days=fixing_days,
        ))
    return tuple(contracts)
