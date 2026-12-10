"""Single-currency swap marks on the source-configured LGM scenario market."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from heapq import merge
from types import MappingProxyType
from typing import Mapping, Sequence, NamedTuple

import numpy as np
import QuantLib as ql

from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_pricing.lgm_overnight_path_marks import (
    iter_overnight_path_contributions, validate_overnight_path_source,
)

from ingot.domain.cashflows import CashflowSpec
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_identity import ScenarioIdentity


CashflowKey = tuple[str, int, int]
FixingKey = tuple[str, date]



def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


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


@dataclass(frozen=True, slots=True)
class LgmCouponPathBindings:
    """Resolved dated coupon bindings shared by single-leg bonds and swaps."""

    market: LgmScenarioMarket
    cashflows: tuple[CashflowSpec, ...]
    ibor_indices: Mapping[str, ql.IborIndex]
    fixing_days_by_leg: Mapping[tuple[str, int], int]
    observed_fixings: Mapping[FixingKey, float]
    index_periods: Mapping[CashflowKey, IndexPeriod]
    index_backfills: Mapping[CashflowKey, IndexBackfill]
    asof_fixing_treatment: AsOfFixingTreatment

    def __post_init__(self) -> None:
        self._validate_term_bindings()

    def require_term_only(self) -> None:
        """Explicit term-ledger consumer boundary."""

    def _validate_term_bindings(self, *, allow_empty: bool = False) -> None:
        flows = tuple(self.cashflows)
        if (not flows and not allow_empty) or any(not isinstance(item, CashflowSpec) for item in flows):
            raise ValueError("LGM coupon path bindings require compiled cashflows")
        trade_legs: dict[str, dict[int, set[str]]] = {}
        for flow in flows:
            trade_legs.setdefault(flow.trade_id, {}).setdefault(flow.leg_no, set()).add(flow.currency)
        if any(len(currencies) != 1 for legs in trade_legs.values() for currencies in legs.values()):
            raise ValueError("pathwise coupon bindings require one currency per leg")
        asof = self.market.paths.identity.clock_reference_date
        needed_indices = {
            flow.index for flow in flows
            if flow.index is not None and flow.pay_date > asof
        }
        indices = dict(self.ibor_indices)
        if (set(indices) != needed_indices
                or any(not isinstance(index, ql.IborIndex) for index in indices.values())):
            raise ValueError("resolved Ibor indices must exactly cover future floating swap coupons")
        fixing_days = dict(self.fixing_days_by_leg)
        required_legs = {
            (flow.trade_id, flow.leg_no) for flow in flows
            if flow.index is not None and flow.pay_date > asof
        }
        if (set(fixing_days) != required_legs
                or any(type(value) is not int or value < 0 for value in fixing_days.values())):
            raise ValueError("fixing-day settings must exactly cover floating swap legs")
        if not isinstance(self.asof_fixing_treatment, AsOfFixingTreatment):
            raise ValueError("explicit as-of fixing treatment is required")
        resolved_t0 = self.asof_fixing_treatment is AsOfFixingTreatment.RESOLVED_AT_T0
        observed = {key: float(value) for key, value in self.observed_fixings.items()}
        if any(not isfinite(value) for value in observed.values()):
            raise ValueError("historical swap fixings must be finite")
        for flow in flows:
            if (flow.index is not None and flow.pay_date > asof
                    and flow.fixing_date is not None
                    and (flow.fixing_date < asof or resolved_t0 and flow.fixing_date == asof)
                    and (flow.index, flow.fixing_date) not in observed):
                raise ValueError(f"missing historical swap fixing: {(flow.index, flow.fixing_date)}")
        periods = dict(self.index_periods)
        backfills = dict(self.index_backfills)
        expected_periods = {
            (flow.trade_id, flow.leg_no, flow.cashflow_no) for flow in flows
            if flow.index is not None and flow.pay_date > asof
            and flow.fixing_date is not None
            and (flow.fixing_date > asof or not resolved_t0 and flow.fixing_date == asof)
        }
        if set(periods) != expected_periods or not set(backfills) <= expected_periods:
            raise ValueError("swap index periods or pseudo-fixing backfills do not match the coupons")
        object.__setattr__(self, "cashflows", flows)
        for name, value in (("ibor_indices", indices), ("fixing_days_by_leg", fixing_days),
                            ("observed_fixings", observed), ("index_periods", periods),
                            ("index_backfills", backfills)):
            object.__setattr__(self, name, MappingProxyType(value))


@dataclass(frozen=True, slots=True)
class LgmSwapPathBindings(LgmCouponPathBindings):
    """Swap-only binding, including scoped native simple compounded ON."""

    overnight_coupons: tuple[OvernightPathCoupon,...] = ()
    overnight_observed_fixings: Mapping[FixingKey,float] = field(default_factory=dict)

    def require_term_only(self) -> None:
        if self.overnight_coupons:
            raise ValueError("term-only coupon consumer cannot drop native overnight coupons")

    def __post_init__(self) -> None:
        flows,overnight = tuple(self.cashflows),tuple(self.overnight_coupons)
        on_history = {key:float(value) for key,value in self.overnight_observed_fixings.items()}
        validate_overnight_path_source(self.market,overnight,on_history,self.asof_fixing_treatment)
        if overnight:
            keys=[(c.trade_id,c.leg_no,c.cashflow_no) for c in (*flows,*overnight)]
            if len(set(keys))!=len(keys):
                raise ValueError("native term and overnight path coupon identities must be unique")
        if flows or overnight:
            legs: dict[str,dict[int,set[str]]] = {}
            for flow in (*flows,*overnight):
                if not isinstance(flow,(CashflowSpec,OvernightPathCoupon)):
                    raise ValueError("LGM swap path bindings require compiled cashflows")
                legs.setdefault(flow.trade_id,{}).setdefault(flow.leg_no,set()).add(flow.currency)
            if (any(len(numbers)<2 for numbers in legs.values()) or
                    any(len(currencies)!=1 for numbers in legs.values() for currencies in numbers.values())):
                raise ValueError("pathwise swap contracts require at least two legs in one currency per trade")
        object.__setattr__(self,"cashflows",flows)
        object.__setattr__(self,"overnight_coupons",overnight)
        object.__setattr__(self,"overnight_observed_fixings",MappingProxyType(on_history))
        self._validate_term_bindings(allow_empty=bool(overnight))


@dataclass(frozen=True, slots=True)
class LgmSwapPathMarks:
    """Raw measure-currency NPV for each trade on the exact LGM event grid."""

    dates: tuple[date, ...]
    identity: ScenarioIdentity
    marks: Mapping[str, np.ndarray]
    model_spec_fingerprint: str

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or self.identity.measure != "LGM" or not self.model_spec_fingerprint):
            raise ValueError("LGM swap marks require an ordered exact-grid identity")
        shape = (len(dates), len(self.identity.path_ids))
        values = {}
        for trade, matrix in self.marks.items():
            result = np.array(matrix, dtype=float, copy=True)
            if not trade or result.shape != shape or not np.isfinite(result).all():
                raise ValueError("LGM swap mark matrices must be finite [date,path]")
            result.setflags(write=False)
            values[trade] = result
        if not values:
            raise ValueError("LGM swap marks require at least one trade")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "marks", MappingProxyType(values))


def _next_valid_fixing(index: ql.IborIndex, update_date: date) -> date:
    candidate = index.fixingCalendar().adjust(_qdate(update_date), ql.Following)
    for _ in range(15):
        if index.isValidFixingDate(candidate):
            return _pydate(candidate)
        candidate += 1
    raise ValueError("selected index has no valid fixing shortly after the ORE scenario update")


def _index_period(index: ql.IborIndex, fixing_date: date) -> IndexPeriod:
    fixing = _qdate(fixing_date)
    if not index.isValidFixingDate(fixing):
        raise ValueError(f"invalid source fixing date {fixing_date} for {index.name()}")
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    accrual = float(index.dayCounter().yearFraction(value, maturity))
    return IndexPeriod(_pydate(value), _pydate(maturity), accrual)


def _coupon_period(index: ql.IborIndex, flow: CashflowSpec, fixing_days: int, *,
                   at_par: bool = True) -> IndexPeriod:
    if flow.fixing_date is None:
        raise ValueError("floating swap cashflow has no fixing date")
    # Match native IborCouponPricer lag rules; reuse deterministic convention.
    value, maturity, accrual = ql_ibor_coupon_projection_period(
        index, _qdate(flow.fixing_date), _qdate(flow.accrual_end),
        fixing_days=fixing_days, at_par=at_par)
    return IndexPeriod(_pydate(value), _pydate(maturity), accrual)


def build_lgm_swap_path_bindings(
    cashflows: Sequence[CashflowSpec], market: LgmScenarioMarket, *,
    ibor_indices: Mapping[str, ql.IborIndex],
    fixing_days_by_leg: Mapping[tuple[str, int], int],
    observed_fixings: Mapping[FixingKey, float],
    use_at_par_coupons: bool = True,
) -> LgmSwapPathBindings:
    """Bind selected fixings and the pinned ORE next-grid-update backfill rule.

    Native FixingManager applies fixings on [previous date, current date),
    including today's fixing on the first update. At t0 use a loaded today's
    fixing if present; otherwise forecast it on the t0 scenario market.
    """
    flows = tuple(cashflows)
    if type(use_at_par_coupons) is not bool:
        raise TypeError("explicit ORE coupon projection mode must be boolean")
    if not isinstance(market, LgmScenarioMarket):
        raise TypeError("source-configured LgmScenarioMarket is required")
    asof, dates = market.paths.grid.calendar_dates[0], market.paths.grid.calendar_dates
    update_dates = tuple(market.fixing_update_dates)
    indices = dict(ibor_indices)
    fixing_days = dict(fixing_days_by_leg)
    periods: dict[CashflowKey, IndexPeriod] = {}
    backfills: dict[CashflowKey, IndexBackfill] = {}
    for flow in flows:
        if (flow.index is None or flow.pay_date <= asof or flow.fixing_date is None
                or flow.fixing_date < asof):
            continue
        try:
            index = indices[flow.index]
            days = fixing_days[(flow.trade_id, flow.leg_no)]
        except KeyError as exc:
            raise ValueError(f"missing resolved swap index or fixing-day setting: {exc.args[0]}") from exc
        key = flow.trade_id, flow.leg_no, flow.cashflow_no
        periods[key] = _coupon_period(index, flow, days, at_par=use_at_par_coupons)
        if flow.fixing_date < update_dates[-1]:
            update_index = bisect_right(update_dates, flow.fixing_date)
            if update_index >= len(update_dates):
                raise ValueError("future swap fixing has no later ORE scenario update")
            update_date = update_dates[update_index]
            forecast_date = _next_valid_fixing(index, update_date)
            backfills[key] = IndexBackfill(update_date, forecast_date,
                                           _index_period(index, forecast_date))
    return LgmSwapPathBindings(
        market, flows, indices, fixing_days, observed_fixings, periods, backfills,
        AsOfFixingTreatment.ORE_UPDATE_INTERVAL,
    )


def price_lgm_swap_path_marks(bindings: LgmSwapPathBindings) -> LgmSwapPathMarks:
    """Revalue complete swap coupons in the domestic LGM measure."""
    if not isinstance(bindings, LgmSwapPathBindings):
        raise TypeError("swap path pricing requires LgmSwapPathBindings; generic bond coupons omit principal")
    with bindings.market.reuse_bonds_by_row():
        return _price_lgm_swap_path_marks(bindings)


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
    """Resolve fixing/payment branches without touching any scenario vectors.

    Terms are date-major, then original trade-major and coupon order; the
    ordinal counts only live coupon contributions for each trade/date.
    """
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


def _evaluate_forward(market, source):
    index, valuation, period = source
    return market.forward_rate(index, valuation, period.value_date,
                               period.maturity_date, period.accrual)


def local_swap_coupon_amount(scale, rate, spread, gearing=1.0):
    """Exact signed nominal-accrual times geared index rate plus spread."""
    return scale * (gearing * rate + spread)


def _iter_term_path_contributions(cashflows, dates, market, observed_fixings,
                                 index_periods, index_backfills, asof_fixing_treatment,
                                 *, backfill_market=None, valuation_row=None):
    sources = _backfill_sources(cashflows, index_backfills)
    # Preserve the native eager backfill evaluation order and errors.
    fixing_market = market if backfill_market is None else backfill_market
    backfilled = {key: _evaluate_forward(fixing_market, source) for key, source in sources.items()}
    for term in iter_resolved_swap_terms(cashflows, dates, observed_fixings, index_periods,
            index_backfills, asof_fixing_treatment, backfill_sources=sources,
            valuation_row=valuation_row):
        flow, rate = term.flow, term.rate
        if term.backfill_key is not None:
            rate = backfilled[term.backfill_key]
        elif isinstance(rate, ResolvedForwardSource):
            rate = (market.projected_coupon_rate(flow, rate) if hasattr(market,"projected_coupon_rate")
                    else _evaluate_forward(market, rate))
        scale = flow.notional * flow.accrual
        amount = local_swap_coupon_amount(-scale if flow.payer else scale, rate, flow.spread,
                                          flow.gearing)
        yield flow, term.row, market.cashflow_mark(
            flow.currency, amount, dates[term.row], flow.pay_date)



def iter_swap_path_contributions(cashflows, dates, market, observed_fixings,
                                 index_periods, index_backfills, asof_fixing_treatment):
    """Shared exact term fixing/payment selection and coupon contributions."""
    for flow,row,mark in _iter_term_path_contributions(cashflows,dates,market,
            observed_fixings,index_periods,index_backfills,asof_fixing_treatment):
        yield flow.trade_id,row,mark


def _price_lgm_swap_path_marks(bindings: LgmSwapPathBindings) -> LgmSwapPathMarks:
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    count = len(market.paths.path_ids)
    trades = dict.fromkeys(flow.trade_id for flow in (*bindings.cashflows, *bindings.overnight_coupons))
    results = {trade: np.zeros((len(dates), count), dtype=float) for trade in trades}
    if bindings.overnight_coupons:
        ranks = {trade:i for i,trade in enumerate(trades)}
        def order(item):
            flow,row,_mark = item
            return row,ranks[flow.trade_id],flow.leg_no,flow.cashflow_no
        overnight = sorted(bindings.overnight_coupons,
                           key=lambda c:(ranks[c.trade_id],c.leg_no,c.cashflow_no))
        terms = _iter_term_path_contributions(bindings.cashflows,dates,market,bindings.observed_fixings,
                    bindings.index_periods,bindings.index_backfills,bindings.asof_fixing_treatment)
        on = iter_overnight_path_contributions(overnight,dates,market,bindings.overnight_observed_fixings)
        for flow,row,mark in merge(terms,on,key=order):
            results[flow.trade_id][row] += mark
    else:
        for trade, row, contribution in iter_swap_path_contributions(
                bindings.cashflows, dates, market, bindings.observed_fixings,
                bindings.index_periods, bindings.index_backfills, bindings.asof_fixing_treatment):
            results[trade][row] += contribution
    return LgmSwapPathMarks(dates, market.paths.identity, results, market.paths.model_spec_fingerprint)


__all__ = [
    "IndexPeriod", "IndexBackfill", "LgmCouponPathBindings", "LgmSwapPathBindings", "LgmSwapPathMarks",
    "build_lgm_swap_path_bindings", "price_lgm_swap_path_marks",
    "ResolvedForwardSource", "ResolvedCouponTerm", "iter_resolved_swap_terms",
]
