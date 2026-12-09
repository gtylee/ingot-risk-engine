"""Native resolved CCS composition on a shared exact-event LGM market.

The contractual CCS book is already compiled (native or ORE adapter). This
route does not alter the ORE monthly FixingManager or ordinary AAD contracts.
FX reset dates and value dates are explicit; no settlement lag is inferred.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.native_path_book import compile_native_swap_path_book
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import FXForward, Swap
from ingot.exposure.native import (CounterpartyMarkAssignment, exposure_from_mark_assignments,
                                   validate_credit_coverage, xva_for_assignments)
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.native_scenarios import _bindings, prepare_native_lgm_market
from ingot.products.ccs import CCSContractBook
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks
from ingot.scenario_pricing.ccs_lgm_types import (
    LgmCCSPathBindings, LgmCCSIndexPeriod, LgmCCSIndexBackfill,
    LgmCCSFXResetPeriod, LgmCCSFXBackfill, source_fx_fixing_pairs,
)
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks


@dataclass(frozen=True, slots=True)
class NativeCcsComposition:
    """Explicit resolved additional contracts and contractual FX value dates.

    Value-date FX reset quotes follow the native spot-start forward relation.
    In particular a zero-lag reset publishes spot on its fixing date.
    ORE spot-settlement-index carry is a separate existing XML route.
    """
    request: CrossCurrencyLgmRequest
    book: CCSContractBook
    fx_value_dates: Mapping[tuple[str, date], date]
    observed_fx_fixings: Mapping[tuple[str, date], float]

    def __post_init__(self):
        if not isinstance(self.request, CrossCurrencyLgmRequest) or not isinstance(self.book, CCSContractBook):
            raise TypeError("typed native source and resolved CCS book required")
        req = self.request
        if not self.book.contracts:
            raise ValueError("at least one resolved CCS contract required")
        ids = [t.trade_id for t in (*req.portfolio.trades, *self.book.contracts)]
        if len(ids) != len(set(ids)):
            raise ValueError("native composition trade IDs must be unique")
        codes = set(req.model.currencies)
        for c in self.book.contracts:
            if len(set(c.currencies)) != 2 or not set(c.currencies) <= codes:
                raise ValueError("CCS requires two distinct explicitly modeled currencies")
            if not c.coupons and not c.principal_events:
                raise ValueError("CCS contract must contain a cashflow")
            keys = [(f.leg_no, f.number) for f in c.coupons]
            if len(keys) != len(set(keys)):
                raise ValueError("CCS coupon identities must be unique")
            principal_ids = [f.event_id for f in c.principal_events]
            if len(principal_ids) != len(set(principal_ids)):
                raise ValueError("CCS principal identities must be unique")
            for f in (*c.coupons, *c.principal_events):
                if f.trade_id != c.trade_id or f.currency not in c.currencies:
                    raise ValueError("CCS cashflow ownership differs from contract")
                reset = f.reset_notional
                if (f.fixed_notional is None) == (reset is None):
                    raise ValueError("CCS requires exactly one fixed or reset notional")
                if reset is not None and (set(c.currencies) !=
                    {reset.domestic_currency, reset.foreign_currency}
                    or f.currency != reset.domestic_currency or reset.fixing_date > f.payment_date):
                    raise ValueError("CCS reset currencies/fixing differ from flow")
                if f.fixed_notional is not None and (not isfinite(f.fixed_notional) or f.fixed_notional <= 0):
                    raise ValueError("CCS fixed notional must be positive and finite")
        pairs = source_fx_fixing_pairs(self.book, req.context.asof)
        dates, hist = dict(self.fx_value_dates), dict(self.observed_fx_fixings)
        future = {k for k in pairs if k[1] > req.context.asof}
        observed = set(pairs) - future
        if set(dates) != future or any(type(v) is not date or v < k[1] for k,v in dates.items()):
            raise ValueError("explicit FX value dates must cover every future reset")
        if set(hist) != observed or any(isinstance(v,bool) or not isfinite(v) or v <= 0 for v in hist.values()):
            raise ValueError("observed FX fixings must cover all historical/today live resets")
        for c in self.book.contracts:
            for f in (*c.coupons,*c.principal_events):
                reset=f.reset_notional
                if f.payment_date<=req.context.asof or reset is None:
                    continue
                key=(reset.source_fx_index,reset.fixing_date)
                if key in dates and dates[key]>f.payment_date:
                    raise ValueError("CCS FX value date cannot follow a reset-dependent payment")
        object.__setattr__(self,"fx_value_dates",MappingProxyType(dates))
        object.__setattr__(self,"observed_fx_fixings",MappingProxyType(hist))
        validate_credit_coverage(credit=req.credit,assignments=self.assignments,asof=req.context.asof)

    @property
    def assignments(self):
        return tuple(CounterpartyMarkAssignment(trade_id=t.trade_id,netting_set=t.netting_set,
                                                counterparty=t.counterparty)
                     for t in (*self.request.portfolio.trades,*self.book.contracts))


def _ccs_term_geometry(composition):
    """Reconstruct index geometry from declared source index, not currency guesswork."""
    req = composition.request
    registry = req.market.index_conventions
    rows = []
    for c in composition.book.contracts:
        for f in c.coupons:
            kw = {}
            if f.index is not None:
                spec = registry.resolve(f.index)
                if spec.overnight or spec.currency != f.currency or f.fixing_date is None:
                    raise ValueError("resolved CCS requires matching term index and fixing date")
                idx = registry.make(f.index)
                fixing = ql.Date.from_date(f.fixing_date)
                if not idx.isValidFixingDate(fixing):
                    raise ValueError("invalid contractual CCS index fixing date")
                value,maturity,accrual=ql_ibor_coupon_projection_period(
                    idx,fixing,ql.Date.from_date(f.accrual_end),
                    fixing_days=idx.fixingDays(),at_par=False)
                kw = dict(index_value_date=value.to_date(),index_maturity_date=maturity.to_date(),
                          index_accrual=accrual,
                          index_day_count=spec.day_count)
            notional = f.fixed_notional if f.reset_notional is None else f.reset_notional.foreign_amount
            rows.append(CashflowSpec(f.trade_id,f.leg_no,f.number,f.payment_date,f.accrual_start,
                f.accrual_end,f.accrual,notional,f.payer,f.currency,fixed_rate=f.fixed_rate,
                index=f.index,spread=f.spread,fixing_date=f.fixing_date,**kw))
    return tuple(rows)


def resolve_native_ccs_composition(composition: NativeCcsComposition):
    """Return one market, full signed marks and the exact-event CCS bindings."""
    if not isinstance(composition,NativeCcsComposition):
        raise TypeError("typed native CCS composition required")
    req=composition.request
    asof=req.context.asof
    local=tuple(t for t in req.portfolio.trades if isinstance(t,Swap))
    forwards=tuple(t for t in req.portfolio.trades if isinstance(t,FXForward))
    book=compile_native_swap_path_book(local,req.settings,req.market.index_conventions,allow_overnight=True)
    ccs_rows=_ccs_term_geometry(composition)
    reset_events=tuple(k[1] for k in composition.fx_value_dates)
    payment_dates=tuple(f.payment_date for c in composition.book.contracts for f in c.principal_events)
    prepared=prepare_native_lgm_market(
        req,book.term_cashflows+ccs_rows,{c.curve_id:c.resolve(asof) for c in req.market.curves},
        initial_fx_spots={f.pair:s.rate for f,s in zip(req.model.fx_factors,req.spots,strict=True)},
        additional_payment_dates=tuple(t.maturity for t in forwards)+payment_dates+reset_events,
        additional_curve_query_dates=tuple(composition.fx_value_dates.values()),
        overnight_coupons=book.overnight_coupons)
    market,_samples=prepared.generate()
    dates=market.paths.grid.calendar_dates
    periods,backfills,observed={}, {}, {}
    for f in ccs_rows:
        if f.index is None or f.pay_date<=asof:
            continue
        p=LgmCCSIndexPeriod(f.index_value_date,f.index_maturity_date,f.index_accrual)
        if f.fixing_date<=asof:
            key=(f.index,f.fixing_date)
            if f.fixing_date==asof and req.settings.today_fixing=="projected":
                observed[key]=float(market.forward_rate(f.index,asof,p.value_date,p.maturity_date,p.accrual)[0])
            else:
                observed[key]=req.market.fixings[key]
        else:
            key=(f.trade_id,f.leg_no,f.cashflow_no)
            periods[key]=p
            if f.fixing_date<dates[-1]:
                backfills[key]=LgmCCSIndexBackfill(f.fixing_date,f.fixing_date,
                                                 p.value_date,p.maturity_date,p.accrual)
    fx_periods={key:LgmCCSFXResetPeriod(key[1],value)
                for key,value in composition.fx_value_dates.items()}
    fx_backfills={key:LgmCCSFXBackfill(key[1],key[1],p.value_date)
                  for key,p in fx_periods.items() if key[1]<dates[-1]}
    ccs=LgmCCSPathBindings(composition.book,market,periods,observed,
        composition.observed_fx_fixings,fx_periods,backfills,fx_backfills,
        source_sha256=(("native_exact_fixings",sha256(repr((
            tuple(sorted(periods.items())),tuple(sorted(observed.items())),
            tuple(sorted(composition.fx_value_dates.items())),
            tuple(sorted(composition.observed_fx_fixings.items())),
            req.market.index_conventions.binding_identity,
        )).encode()).hexdigest()),),
        asof_fixing_treatment=AsOfFixingTreatment.NATIVE_EXACT_EVENT)
    marks={}
    if book.term_cashflows or book.overnight_coupons:
        binding=_bindings(req,book.term_cashflows,market,overnight_coupons=book.overnight_coupons)
        marks.update(price_lgm_swap_path_marks(binding).marks)
    marks.update({t.trade_id:price_lgm_fx_forward(t,t.maturity,market) for t in forwards})
    marks.update(price_ccs_lgm_marks(ccs).marks)
    return market,marks,ccs


def run_native_ccs_composition(composition: NativeCcsComposition):
    """Return exact shared paths, legally netted exposure, and static-credit XVA."""
    market,marks,_=resolve_native_ccs_composition(composition)
    req=composition.request
    exposure=exposure_from_mark_assignments(paths=market.paths,marks=marks,
        assignments=composition.assignments,quantile=req.scenario.pfe_quantile,
        observations=req.scenario.observation_dates)
    return market.paths,exposure,xva_for_assignments(credit=req.credit,exposure=exposure,
                                                   assignments=composition.assignments)
