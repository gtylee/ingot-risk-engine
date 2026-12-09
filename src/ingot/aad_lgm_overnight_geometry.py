"""Resolved native daily prefix DAG geometry for sparse LGM date/path blocks."""
from __future__ import annotations

from bisect import bisect_right
from heapq import merge
from typing import NamedTuple

from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_pricing.lgm_swap_paths import (
    IndexPeriod, ResolvedForwardSource, iter_resolved_swap_terms,
)


class ResolvedOvernightTerm(NamedTuple):
    row: int
    ordinal: int
    flow: OvernightPathCoupon
    historical_compound: float
    first_future: int
    released_count: int


class CompoundPrefixGeometry(NamedTuple):
    """Immutable ordered multiplication node; initial nodes are constants."""
    initial: float | None
    previous: int | None
    forward: int | None
    weight: float


class CompoundedRateGeometry(NamedTuple):
    prefix: int
    remaining_start_bond: int | None
    remaining_end_bond: int | None
    rate_accrual: float


def _overnight_terms(bindings, dates, coupons):
    asof = dates[0]
    history = bindings.overnight_observed_fixings
    initial = []
    for c in coupons:
        number = bisect_right(c.fixing_dates,asof)
        value = 1.
        if c.pay_date > asof:
            for i in range(number):
                value *= 1.+history[c.index,c.fixing_dates[i]]*c.weights[i]
        initial.append((number,value))
    for row,day in enumerate(dates):
        for c,(first,compound) in zip(coupons,initial,strict=True):
            if c.pay_date > day:
                yield ResolvedOvernightTerm(row,0,c,compound,first,
                                           bisect_right(c.fixing_dates,day))


def iter_sparse_native_book_terms(bindings, dates, trade_ids):
    """Merge genuine term and ON coupons in the original live coupon ordinal."""
    term = iter_resolved_swap_terms(
        bindings.cashflows,dates,bindings.observed_fixings,bindings.index_periods,
        bindings.index_backfills,bindings.asof_fixing_treatment)
    if not bindings.overnight_coupons:
        yield from term
        return
    ranks={trade:i for i,trade in enumerate(trade_ids)}
    # Native compiler preserves trade order. The ON-only subset must share
    # that same order rather than reconnecting coupons by schedule shape.
    coupons=sorted(bindings.overnight_coupons,
                   key=lambda c:(ranks[c.trade_id],c.leg_no,c.cashflow_no))
    def order(t):
        f=t.flow
        return t.row,ranks[f.trade_id],f.leg_no,f.cashflow_no
    previous=None
    ordinal=0
    for t in merge(term,_overnight_terms(bindings,dates,coupons),key=order):
        key=t.row,t.flow.trade_id
        if key!=previous:
            ordinal=0
            previous=key
        yield t._replace(ordinal=ordinal)
        ordinal+=1


class CompoundRateCompiler:
    """Deduplicated prefix DAG per independently differentiable date block."""
    def __init__(self, bond, forward, projections, dates):
        self.bond,self.forward,self.projections,self.dates=bond,forward,projections,dates
        self.prefixes=[]
        self.rates=[]
        self.prefix_ids={}
        self.rate_ids={}
        self.chains={}

    def _prefix(self,node):
        if node not in self.prefix_ids:
            self.prefix_ids[node]=len(self.prefixes)
            self.prefixes.append(node)
        return self.prefix_ids[node]

    def add(self,term):
        c=term.flow
        # All historical entries are fixed constants. Identical source daily
        # sequences share graph prefixes, regardless of notional or payer.
        key=(c.index,c.fixing_dates,c.value_dates,c.weights,
             term.first_future,term.historical_compound)
        chain=self.chains.get(key)
        if chain is None:
            chain=[self._prefix(CompoundPrefixGeometry(term.historical_compound,None,None,0.))]
            self.chains[key]=chain
        count=term.released_count-term.first_future
        while len(chain)<=count:
            i=term.first_future+len(chain)-1
            source=ResolvedForwardSource(c.index,c.fixing_dates[i],
                        IndexPeriod(c.value_dates[i],c.value_dates[i+1],c.weights[i]))
            forward=self.forward(source)
            chain.append(self._prefix(CompoundPrefixGeometry(None,chain[-1],forward,c.weights[i])))
        start=end=None
        if term.released_count < len(c.weights):
            ref=self.projections[c.index]
            day=self.dates[term.row]
            start=self.bond(ref,day,c.value_dates[term.released_count])
            end=self.bond(ref,day,c.value_dates[-1])
        rate=CompoundedRateGeometry(chain[count],start,end,c.rate_accrual)
        if rate not in self.rate_ids:
            self.rate_ids[rate]=len(self.rates)
            self.rates.append(rate)
        return self.rate_ids[rate]
