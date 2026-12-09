"""Sparse multicurrency source plan with explicit frozen-state FX carry leaves."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import exp

import numpy as np

from ingot.aad_lgm_sparse_plan import CouponDateBlock, _BlockCompiler, _GeometryResolver
from ingot.cashflows.resolved_curve_selection import prepare_physical_curves
from ingot.errors import UnsupportedAnalyticsError
from ingot.domain.valuation_ir import CurveBinding, ValuationIR
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.kernels import CreditInputs, NettingAssignments
from ingot.native_cross_currency import CrossCurrencyLgmRequest, resolve_cross_currency_source
from ingot.native_scenarios import _netting, native_credit_inputs
from ingot.numerical.lgm_path_geometry import NumeraireGeometry
from ingot.numerical.log_discount import LogDiscountPoint
from ingot.scenario_identity import ScenarioIdentity
from ingot.aad_lgm_overnight_geometry import iter_sparse_native_book_terms


@dataclass(frozen=True, slots=True)
class FxCarryGeometry:
    """The two model discount roles evaluated on the exact FX state date."""
    date: date
    domestic: LogDiscountPoint
    foreign: LogDiscountPoint


@dataclass(frozen=True, slots=True)
class PreparedCrossCurrencyLgm:
    """Immutable multicurrency sparse fixed-CRN plan and oriented spot axes.

    Native full rate states are frozen under the stated model parameters,
    FX volatility and correlations. FX log spot retains the exact base
    native path; shifted curve carry and initial oriented spot are graph
    dependencies, not frozen scenario FX marks.
    """
    request: CrossCurrencyLgmRequest
    date_block_size: int = 4
    selection: ValuationIR = field(init=False)
    node_times: tuple[float,...] = field(init=False)
    zero_rates: tuple[float,...] = field(init=False)
    currencies: tuple[str,...] = field(init=False)
    scenario_identity: ScenarioIdentity = field(init=False)
    dates: tuple[date,...] = field(init=False)
    path_ids: tuple[int,...] = field(init=False)
    state: Float64Array = field(init=False,repr=False) # [currency*date,path], reporting first
    base_fx_log: Float64Array = field(init=False,repr=False)
    carry_geometry: tuple[tuple[FxCarryGeometry,...],...] = field(init=False)
    assignments: NettingAssignments = field(init=False)
    credits: tuple[tuple[str,CreditInputs],...] = field(init=False)
    blocks: tuple[CouponDateBlock,...] = field(init=False,repr=False)
    numeraire_geometry: tuple[NumeraireGeometry,...] = field(init=False)
    foreign_numeraire_geometry: tuple[tuple[NumeraireGeometry,...],...] = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        r=self.request
        if not isinstance(r,CrossCurrencyLgmRequest):
            raise TypeError("typed CrossCurrencyLgmRequest required")
        if type(self.date_block_size) is not int or self.date_block_size<=0:
            raise ValueError("positive contiguous date block size required")
        market,samples,bindings,fx_trades=resolve_cross_currency_source(r,allow_overnight=True)
        if (bindings and r.settings.today_fixing=="projected"
                and any(r.context.asof in c.fixing_dates and c.pay_date>r.context.asof
                        for c in bindings.overnight_coupons)):
            raise UnsupportedAnalyticsError("overnight AAD requires explicit observed today fixing or strictly future fixing")
        codes=r.model.currencies
        dom=codes[0]
        foreign=codes[1:]
        path=market.paths
        dates,paths=path.grid.calendar_dates,path.path_ids
        discounts={code:b.reference for code,b in market.discount_curves.items()}
        projections={name:b.reference for name,b in market.projection_curves.items()}
        roles=tuple(CurveBinding(code,"discount",ref) for code,ref in discounts.items())+tuple(
            CurveBinding(market.projection_curves[name].currency,"projection",ref,name)
            for name,ref in projections.items())
        selection,physical,times,rates=prepare_physical_curves(
            r.context,r.market,r.market_configuration.configuration_id,roles,
            extra_definitions=tuple(spot.definition for spot in r.spots),measure="LGM")
        assignments=_netting(r)
        credits=native_credit_inputs(r,dates,path.grid.model_clock,
                                     tuple(dict.fromkeys(assignments.netting_sets)))
        resolver=_GeometryResolver(market,physical)
        compilers={}
        def compiler(row):
            start=(row//self.date_block_size)*self.date_block_size
            if start not in compilers:
                compilers[start]=_BlockCompiler(resolver,start,min(start+self.date_block_size,len(dates)),
                     dates,assignments,tuple(projections.items()),discounts)
            return compilers[start]
        flows=bindings.cashflows if bindings is not None else ()
        if bindings is not None:
            for term in iter_sparse_native_book_terms(bindings,dates,assignments.trade_ids):
                compiler(term.row).add(term)
        for trade in fx_trades:
            for row,day in enumerate(dates):
                if day>=trade.maturity:
                    break
                # Same ordered bought local cashflow minus sold local cashflow
                # as price_lgm_fx_forward, both ex-delivery.
                c=compiler(row)
                c.add_deliverable_cashflow(trade.trade_id,row,trade.bought_currency,
                                           trade.maturity,trade.bought_amount,0)
                c.add_deliverable_cashflow(trade.trade_id,row,trade.sold_currency,
                                           trade.maturity,-trade.sold_amount,1)
        blocks=tuple(compilers[i].finish() for i in sorted(compilers))
        nums={code:tuple(NumeraireGeometry(day,i,resolver.h(t,code),resolver.zeta(t,code),
                            resolver.point(discounts[code],day)) for i,(day,t) in
                            enumerate(zip(dates,path.grid.model_times,strict=True))) for code in codes}
        # FX factor order is exactly the foreign currency order in the
        # native spec, with one direct oriented domestic conversion per factor.
        carry=tuple(tuple(FxCarryGeometry(day,resolver.point(discounts[dom],day),
                          resolver.point(discounts[code],day)) for day in dates) for code in foreign)
        # Authenticate the exact process-time carry evaluations against the
        # native source dated/log-linear curve points used by the graph.
        log_nodes=(0.0,*(-t*z for t,z in zip(times,rates,strict=True)))
        def df(point):
            left,right=log_nodes[point.left],log_nodes[point.right]
            return exp(left+point.weight*(right-left))
        model_curves=dict(market.spec.rate_curves)
        for i,code in enumerate(foreign):
            for g,t in zip(carry[i],path.grid.model_times,strict=True):
                for ccy,point in ((dom,g.domestic),(code,g.foreign)):
                    if not np.isclose(df(point),model_curves[ccy].discount(t),rtol=1e-12,atol=1e-12):
                        raise ValueError("physical FX carry point differs from native process curve")
        state=Float64Array.from_values(np.vstack([path.rate_states[code] for code in codes]),
                       (len(codes)*len(dates),len(paths)),name="frozen ordered rate states")
        log_fx_rows=tuple(samples.fx_log_spot(f.pair) for f in r.model.fx_factors)
        if any(not np.array_equal(np.exp(logs),path.fx_spots[f.pair])
               for logs,f in zip(log_fx_rows,r.model.fx_factors,strict=True)):
            raise ValueError("base log FX path differs from the native modeled spot source")
        log_fx=Float64Array.from_values(np.vstack(log_fx_rows),
                        (len(foreign)*len(dates),len(paths)),name="ordered native base FX log paths")
        payload=(selection.identity,path.identity,r.spots,r.model,r.scenario,r.portfolio,
                 flows,tuple(bindings.observed_fixings.items()) if bindings else (),
                 tuple(bindings.index_periods.items()) if bindings else (),
                 tuple(bindings.index_backfills.items()) if bindings else (),
                 assignments,tuple(credits.items()),carry,tuple(nums.items()),self.date_block_size,
                 sha256(state.array.tobytes()).hexdigest(),sha256(log_fx.array.tobytes()).hexdigest())
        digest=sha256(repr(payload).encode())
        if bindings and bindings.overnight_coupons:
            digest.update(repr((bindings.overnight_coupons,
                                tuple(bindings.overnight_observed_fixings.items()))).encode())
        for b in blocks:
            digest.update(repr(b).encode())
            if b.compounded_rates:
                digest.update(repr((b.compound_prefixes,b.compounded_rates)).encode())
        for name,value in (
            ("selection",selection),("node_times",times),("zero_rates",rates),("currencies",codes),
            ("scenario_identity",path.identity),("dates",dates),("path_ids",paths),
            ("state",state),("base_fx_log",log_fx),("carry_geometry",carry),
            ("assignments",assignments),("credits",tuple(credits.items())),("blocks",blocks),
            ("numeraire_geometry",nums[dom]),("foreign_numeraire_geometry",tuple(nums[code] for code in foreign)),
            ("identity",digest.hexdigest())):
            object.__setattr__(self,name,value)

    @property
    def risk_axis(self):
        return self.selection.risk_axis

    @property
    def factor_values(self):
        """Physical zero rates followed by oriented spots in native FX order."""
        return (*self.zero_rates,*(spot.rate for spot in self.request.spots))

    def rate_state(self,currency):
        """Exact frozen state rows in the selected model currency order."""
        i=self.currencies.index(currency)
        n=len(self.dates)
        return self.state.array[i*n:(i+1)*n]

    def fx_log_path(self,pair):
        """Exact native log path in the explicitly modeled pair orientation."""
        i=tuple(f.pair for f in self.request.model.fx_factors).index(pair)
        n=len(self.dates)
        return self.base_fx_log.array[i*n:(i+1)*n]
