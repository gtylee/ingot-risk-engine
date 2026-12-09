"""Source-derived sparse ordered coupon geometry for float64 LGM forward blocks."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from itertools import groupby
from typing import NamedTuple

from ingot.aad_lgm_plan import _resolve_lgm_source
from ingot.aad_lgm_overnight_geometry import (
    CompoundedRateGeometry, CompoundPrefixGeometry, CompoundRateCompiler,
    ResolvedOvernightTerm, iter_sparse_native_book_terms,
)
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.valuation_ir import ValuationIR
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.kernels import CreditInputs, NettingAssignments
from ingot.native_scenarios import _netting, native_credit_inputs
from ingot.numerical.lgm_path_geometry import ConditionalBondGeometry, NumeraireGeometry
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_swap_paths import ResolvedForwardSource
from ingot.simulation.lgm import LGM1F


class ForwardGeometry(NamedTuple):
    """Both bond IDs carry exact physical curve/date/state/clock geometry."""
    source: ResolvedForwardSource
    start_bond: int
    end_bond: int
    accrual: float


class ConstantTerm(NamedTuple):
    target: int
    payment_bond: int
    amount: float
    conversion_row: int | None = None  # block-local FX factor × date row


class FloatingTerm(NamedTuple):
    target: int
    payment_bond: int
    forward: int
    signed_nominal_accrual: float
    spread: float
    conversion_row: int | None = None  # block-local FX factor × date row


@dataclass(frozen=True, slots=True)
class CouponOrdinal:
    """Disjoint live targets, one original-ordinal term per trade/date."""
    ordinal: int
    constants: tuple[ConstantTerm, ...]
    floating: tuple[FloatingTerm, ...]


@dataclass(frozen=True, slots=True)
class CouponDateBlock:
    start: int
    stop: int
    bonds: tuple[ConditionalBondGeometry, ...]
    forwards: tuple[ForwardGeometry, ...]
    ordinals: tuple[CouponOrdinal, ...]
    compound_prefixes: tuple[CompoundPrefixGeometry,...] = field(default=(),repr=False)
    compounded_rates: tuple[CompoundedRateGeometry,...] = field(default=(),repr=False)


class _GeometryResolver:
    """Resolve actual source clocks once per distinct coordinate, not per coupon."""
    def __init__(self, market, physical):
        self.market, self.physical = market, physical
        self.models = {code:LGM1F(params) for code,params in market.spec.rate_params}
        self.points, self.hs, self.zetas = {}, {}, {}

    def point(self, curve, day):
        key = curve, day
        if key not in self.points:
            self.points[key] = self.physical[curve].point(day)
        return self.points[key]

    def h(self, t, currency=None):
        code=currency or self.market.measure_currency
        key=code,t
        if key not in self.hs:
            self.hs[key] = self.models[code].H(t)
        return self.hs[key]

    def zeta(self, t, currency=None):
        code=currency or self.market.measure_currency
        key=code,t
        if key not in self.zetas:
            self.zetas[key] = self.models[code].zeta(t)
        return self.zetas[key]

    def bond(self, ref, valuation, maturity):
        code=self.physical[ref].currency
        row, t, end = self.market._coordinates(code, valuation, maturity)
        return ConditionalBondGeometry(ref, valuation, maturity, row, self.h(t,code), self.h(end,code),
                                       self.zeta(t,code), self.point(ref, valuation), self.point(ref, maturity))


class _BlockCompiler:
    def __init__(self, resolver, start, stop, dates, assignments, projection_ids, discount_id):
        self.resolver, self.start, self.stop = resolver, start, stop
        self.dates, self.projections = dates, dict(projection_ids)
        self.discount_ids=({resolver.market.measure_currency:discount_id}
                           if isinstance(discount_id,str) else dict(discount_id))
        self.trade_ids = {t: i for i, t in enumerate(assignments.trade_ids)}
        self.fx_index={f.base_currency:j for j,f in enumerate(resolver.market.spec.fx_factors)}
        self.bond_ids, self.bonds = {}, []
        self.forward_ids, self.forwards = {}, []
        self.ordinals = {}
        self.compounds = CompoundRateCompiler(self.bond,self.forward,self.projections,self.dates)

    def bond(self, ref, valuation, maturity):
        key = ref, valuation, maturity
        if key not in self.bond_ids:
            self.bond_ids[key] = len(self.bonds)
            self.bonds.append(self.resolver.bond(*key))
        return self.bond_ids[key]

    def forward(self, source):
        # The actual forecast/backfill state date, index identity and index
        # accrual are retained by the source key. The bonds additionally
        # bind the selected physical curve and interpolation/clock geometry.
        if source not in self.forward_ids:
            ref = self.projections[source.index]
            period = source.period
            self.forward_ids[source] = len(self.forwards)
            self.forwards.append(ForwardGeometry(
                source, self.bond(ref, source.valuation_date, period.value_date),
                self.bond(ref, source.valuation_date, period.maturity_date),
                period.accrual))
        return self.forward_ids[source]

    def conversion(self,currency,row):
        if currency==self.resolver.market.measure_currency:
            return None
        # Native market has one explicit direct FX conversion factor per
        # foreign currency; retain that factor and actual observation date.
        return self.fx_index[currency]*(self.stop-self.start)+(row-self.start)

    def add(self, term):
        f = term.flow
        target = (term.row-self.start)*len(self.trade_ids)+self.trade_ids[f.trade_id]
        payment = self.bond(self.discount_ids[f.currency], self.dates[term.row], f.pay_date)
        conversion=self.conversion(f.currency,term.row)
        constants, floating = self.ordinals.setdefault(term.ordinal, ([], []))
        scale=f.notional*f.accrual
        if isinstance(term,ResolvedOvernightTerm):
            # Compound-rate IDs are finalized after all simple forward IDs.
            floating.append(FloatingTerm(target,payment,-1-self.compounds.add(term),
                                         -scale if f.payer else scale,f.spread,conversion))
        elif isinstance(term.rate, ResolvedForwardSource):
            floating.append(FloatingTerm(target, payment, self.forward(term.rate),
                                         -scale if f.payer else scale, f.spread,conversion))
        else:
            amount=scale*(term.rate+f.spread)
            constants.append(ConstantTerm(target, payment, -amount if f.payer else amount,conversion))

    def add_deliverable_cashflow(self,trade_id,row,currency,payment_date,amount,ordinal):
        """Known FX delivery leg with native local discount/report conversion."""
        if payment_date<=self.dates[row]:
            return
        target=(row-self.start)*len(self.trade_ids)+self.trade_ids[trade_id]
        payment=self.bond(self.discount_ids[currency],self.dates[row],payment_date)
        conversion=self.conversion(currency,row)
        constants,_=self.ordinals.setdefault(ordinal,([],[]))
        constants.append(ConstantTerm(target,payment,float(amount),conversion))

    def finish(self):
        ordinals=[]
        for ordinal,(constants,floating) in sorted(self.ordinals.items()):
            targets=[x.target for x in (*constants,*floating)]
            if len(targets)!=len(set(targets)):
                raise ValueError("a coupon ordinal cannot contain repeated targets")
            floating=tuple(t._replace(forward=len(self.forwards)-1-t.forward)
                           if t.forward < 0 else t for t in floating)
            ordinals.append(CouponOrdinal(ordinal,tuple(constants),floating))
        return CouponDateBlock(self.start,self.stop,tuple(self.bonds),tuple(self.forwards),tuple(ordinals),
                               tuple(self.compounds.prefixes),tuple(self.compounds.rates))


@dataclass(frozen=True, slots=True)
class PreparedSparseLgmForward:
    """Immutable compiler-only source plan. No path-valued coupon or bond cache."""
    request: AnalyticsRequest
    date_block_size: int = 4
    selection: ValuationIR = field(init=False)
    node_times: tuple[float,...] = field(init=False)
    zero_rates: tuple[float,...] = field(init=False)
    scenario_identity: ScenarioIdentity = field(init=False)
    dates: tuple[date,...] = field(init=False)
    path_ids: tuple[int,...] = field(init=False)
    state: Float64Array = field(init=False,repr=False)
    assignments: NettingAssignments = field(init=False)
    credits: tuple[tuple[str,CreditInputs],...] = field(init=False)
    blocks: tuple[CouponDateBlock,...] = field(init=False,repr=False)
    numeraire_geometry: tuple[NumeraireGeometry,...] = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if type(self.date_block_size) is not int or self.date_block_size<=0:
            raise ValueError("positive contiguous date block size required")
        r=self.request
        (selection,physical,times,rates,market,bindings,flows,dates,paths,
         projection_ids,discount_id)=_resolve_lgm_source(r,allow_overnight=True)
        assignments=_netting(r)
        credit=native_credit_inputs(r,dates,market.paths.grid.model_clock,
                                    tuple(dict.fromkeys(assignments.netting_sets)))
        resolver=_GeometryResolver(market,physical)
        terms=iter_sparse_native_book_terms(bindings,dates,assignments.trade_ids)
        blocks=[]
        for block_number, rows in groupby(terms,key=lambda term:term.row//self.date_block_size):
            start=block_number*self.date_block_size
            compiler=_BlockCompiler(resolver,start,min(start+self.date_block_size,len(dates)),
                                    dates,assignments,projection_ids,discount_id)
            for term in rows:
                compiler.add(term)
            blocks.append(compiler.finish())
        numeraire=tuple(NumeraireGeometry(day,i,resolver.h(t),resolver.zeta(t),
                          resolver.point(discount_id,day)) for i,(day,t) in
                          enumerate(zip(dates,market.paths.grid.model_times,strict=True)))
        state=Float64Array.from_values(market.paths.rate_states[r.context.base_currency],
                                       (len(dates),len(paths)),name="sparse frozen LGM state")
        payload=(selection.identity,market.paths.identity,r.model,r.scenario,flows,
                 tuple(bindings.observed_fixings.items()),tuple(bindings.index_periods.items()),
                 tuple(bindings.index_backfills.items()),assignments,tuple(credit.items()),
                 numeraire,self.date_block_size,sha256(state.array.tobytes()).hexdigest())
        digest=sha256(repr(payload).encode())
        if bindings.overnight_coupons:
            digest.update(repr((bindings.overnight_coupons,
                                tuple(bindings.overnight_observed_fixings.items()))).encode())
        for block in blocks:
            digest.update(repr(block).encode())
            if block.compounded_rates:
                digest.update(repr((block.compound_prefixes,block.compounded_rates)).encode())
        for name,value in (
            ("selection",selection),("node_times",times),("zero_rates",rates),
            ("scenario_identity",market.paths.identity),("dates",dates),("path_ids",paths),
            ("state",state),("assignments",assignments),("credits",tuple(credit.items())),
            ("blocks",tuple(blocks)),("numeraire_geometry",numeraire),("identity",digest.hexdigest())):
            object.__setattr__(self,name,value)

    @property
    def risk_axis(self):
        return self.selection.risk_axis

    @property
    def factor_values(self):
        return self.zero_rates
