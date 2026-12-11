"""Resolve native swap fixing and payment terms on requested valuation rows."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import NamedTuple

from ingot.domain.cashflows import CashflowSpec
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment


@dataclass(frozen=True, slots=True)
class IndexPeriod:
    value_date: date
    maturity_date: date
    accrual: float

    def __post_init__(self) -> None:
        if (self.maturity_date <= self.value_date or not isfinite(self.accrual)
                or self.accrual <= 0):
            raise ValueError("LGM swap index period must have positive dates and accrual")


@dataclass(frozen=True, slots=True)
class IndexBackfill:
    update_date: date
    forecast_fixing_date: date
    period: IndexPeriod


CashflowKey = tuple[str, int, int]


class ResolvedForwardSource(NamedTuple):
    """The actual forecast valuation date and index period, including backfills."""
    index: str
    valuation_date: date
    period: IndexPeriod


class ResolvedCouponTerm(NamedTuple):
    """One live coupon on an exact date/trade, in native addition order."""
    row: int
    ordinal: int
    flow: CashflowSpec
    rate: float | ResolvedForwardSource
    backfill_key: CashflowKey | None


def _backfill_sources(cashflows, index_backfills):
    by_key = {}
    for flow in cashflows:
        by_key.setdefault((flow.trade_id, flow.leg_no, flow.cashflow_no), flow)
    return {
        key: ResolvedForwardSource(by_key[key].index, update.update_date, update.period)
        for key, update in index_backfills.items()
    }


def iter_resolved_swap_terms(cashflows, dates, observed_fixings, index_periods,
                             index_backfills, asof_fixing_treatment, *, backfill_sources=None,
                             valuation_row=None):
    """Resolve fixing/payment branches without touching scenario vectors."""
    if (valuation_row is not None
            and (type(valuation_row) is not int or not 0 <= valuation_row < len(dates))):
        raise ValueError("selected swap valuation row must lie on the scenario grid")
    asof = dates[0]
    backfill_sources = (_backfill_sources(cashflows, index_backfills)
                        if backfill_sources is None else backfill_sources)
    by_trade = {}
    for flow in cashflows:
        by_trade.setdefault(flow.trade_id, []).append(
            (flow, (flow.trade_id, flow.leg_no, flow.cashflow_no)))
    for row, valuation_date in enumerate(dates):
        if valuation_row is not None and row != valuation_row:
            continue
        for trade_flows in by_trade.values():
            ordinal = 0
            for flow, key in trade_flows:
                if flow.pay_date <= valuation_date:
                    continue
                backfill_key = None
                if flow.fixed_rate is not None:
                    rate = flow.fixed_rate
                else:
                    assert flow.index is not None and flow.fixing_date is not None
                    resolved_today = (flow.fixing_date == asof
                        and (asof_fixing_treatment is AsOfFixingTreatment.RESOLVED_AT_T0
                             or valuation_date == asof and (flow.index, flow.fixing_date) in observed_fixings))
                    if flow.fixing_date < asof or resolved_today:
                        rate = observed_fixings[(flow.index, flow.fixing_date)]
                    elif flow.fixing_date < valuation_date:
                        try:
                            rate = backfill_sources[key]
                        except KeyError as exc:
                            raise ValueError(f"missing ORE pseudo-fixing for swap coupon {key}") from exc
                        backfill_key = key
                    else:
                        rate = ResolvedForwardSource(flow.index, valuation_date, index_periods[key])
                yield ResolvedCouponTerm(row, ordinal, flow, rate, backfill_key)
                ordinal += 1
