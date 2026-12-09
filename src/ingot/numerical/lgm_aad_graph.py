"""Graph-bearing LGM conditional marks and contiguous global-weight path slabs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.exposure.kernels import cva_dva_endpoint_range
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.log_discount import interpolate_discounts, log_discount_nodes
from ingot.scenario_pricing.lgm_swap_paths import iter_swap_path_contributions
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.lgm import lgm_conditional_bond_value, lgm_numeraire_value


class _GraphMarket:
    """Use exact frozen source geometry; retain only graph-bearing slab vectors."""
    def __init__(self, plan, ops, rates, start, stop):
        self.plan, self.ops = plan, ops
        self.states = ops.array(np.array(plan.state.array[:,start:stop],copy=True))
        self.logs = log_discount_nodes(rates,plan.node_times,ops)
        self.geometry = {b.key:b for b in plan.bond_geometry}
        self.projections = dict(plan.projection_ids)
        self.cache = {}

    def bond(self, curve_id, valuation, maturity):
        key = curve_id, valuation, maturity
        if key not in self.cache:
            p = self.geometry[key]
            ds, de = interpolate_discounts(self.logs,(p.start,p.end),self.ops)
            # Array indexing on NumPy can return scalar floats, but all graph
            # operations ultimately broadcast against the immutable state row.
            result = lgm_conditional_bond_value(ds,de,p.h_t,p.h_maturity,p.zeta,
                                                self.states[p.row],exp_fn=self.ops.exp)
            self.ops.validate_positive(result)
            self.cache[key] = result
        return self.cache[key]

    def forward_rate(self,index,valuation,value_date,maturity,accrual):
        ref = self.projections[index]
        return simple_forward_from_discounts(self.bond(ref,valuation,value_date),self.bond(ref,valuation,maturity),accrual)

    def cashflow_mark(self,currency,amount,valuation,payment):
        if currency != self.plan.selection.valuation_currency:
            raise ValueError("graph LGM mark currency differs from sole measure currency")
        return amount*self.bond(self.plan.discount_id,valuation,payment)

    def numeraires(self):
        rows=[]
        for p in self.plan.numeraire_geometry:
            discount=interpolate_discounts(self.logs,(p.discount,),self.ops)
            rows.append(lgm_numeraire_value(discount,p.h,p.zeta,self.states[p.row],exp_fn=self.ops.exp))
        result=self.ops.stack(rows).T
        self.ops.validate_positive(result)
        return result


@dataclass(frozen=True, slots=True)
class LgmGraphValues:
    """Graph-bearing path values; exposures/XVA are global-weight slab contributions.

    CRN source identity describes the frozen base state coordinates, not a
    claim that a re-evaluated bumped zero-rate vector has the base curve hash.
    """
    plan_identity: str
    crn_source_identity: ScenarioIdentity
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    path_ids: tuple[int, ...]
    raw_marks: object  # [trade,path,date]
    numeraires: object  # [path,date]
    deflated_marks: object
    netting_sets: tuple[str,...]
    raw_epe: object  # [net,date]
    raw_ene: object
    deflated_epe: object
    deflated_ene: object
    deflated_net_marks: tuple  # each [path,date], kink guard
    npv: object
    cva: object  # [net]
    dva: object
    total_path_count: int


def _profile(net, ops, total_paths):
    zero=ops.array(0.0)
    positive=ops.where(net>0,net,zero)
    negative=ops.where(net<0,-net,zero)
    return (ops.sum_axis(positive,0)/total_paths,
            ops.sum_axis(negative,0)/total_paths)


def evaluate_lgm_graph(plan, *, backend: NumericalBackend, zero_rates=None,
                       start: int=0, stop: int|None=None) -> LgmGraphValues:
    """One contiguous path slab, with a global denominator for all path means."""
    n=len(plan.path_ids)
    stop=n if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0<=start<stop<=n:
        raise ValueError("LGM risk slab must be a nonempty contiguous path range")
    rates=backend.array(plan.zero_rates) if zero_rates is None else zero_rates
    market=_GraphMarket(plan,backend,rates,start,stop)
    zero=backend.array(np.zeros(stop-start,dtype=np.float64))
    rows={trade:[zero for _ in plan.dates] for trade in plan.assignments.trade_ids}
    for trade,row,value in iter_swap_path_contributions(plan.cashflows,plan.dates,market,
            dict(plan.observed_fixings),dict(plan.index_periods),dict(plan.index_backfills),
            AsOfFixingTreatment.RESOLVED_AT_T0):
        rows[trade][row]=rows[trade][row]+value
    raw=backend.stack(tuple(backend.stack(rows[trade]).T for trade in plan.assignments.trade_ids))
    numeraires=market.numeraires()
    return complete_lgm_graph(plan,backend,raw,numeraires,start,stop)


def complete_lgm_graph(plan,backend,raw,numeraires,start,stop,*,date_start=0):
    """Shared output/profile and exact endpoint contributions for a date slice."""
    n=len(plan.path_ids)
    date_stop=date_start+raw.shape[2]
    if (type(date_start) is not int or not 0<=date_start<date_stop<=len(plan.dates)
            or raw.shape!=(len(plan.assignments.trade_ids),stop-start,date_stop-date_start)
            or numeraires.shape!=(stop-start,date_stop-date_start)):
        raise ValueError("LGM marks/numeraires must match exact path/date axes")
    deflated=raw/numeraires[None,:,:]
    backend.validate(deflated)
    raw_epe,raw_ene,depe,dene,cvas,dvas,net_marks=[],[],[],[],[],[],[]
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    credit=dict(plan.credits)
    # Split the trade dimension once. Torch unbind collects all trade-row
    # cotangents into one stack in backward, rather than a full-cube
    # SelectBackward zero/scatter for each individual row. Keep the exact
    # original ordered net accumulation and deflated trade arithmetic.
    if backend.identity.name == "torch":
        raw_rows, deflated_rows = raw.unbind(0), deflated.unbind(0)
    else:
        raw_rows, deflated_rows = raw, deflated
    for net in nets:
        inds=[i for i,value in enumerate(plan.assignments.netting_sets) if value==net]
        raw_net,deflated_net=raw_rows[inds[0]],deflated_rows[inds[0]]
        for i in inds[1:]:
            raw_net=raw_net+raw_rows[i]
            deflated_net=deflated_net+deflated_rows[i]
        pe,ne=_profile(raw_net,backend,n)
        dpe,dne=_profile(deflated_net,backend,n)
        cva,dva=cva_dva_endpoint_range(dpe,dne,credit[net],date_start=date_start)
        raw_epe.append(pe);raw_ene.append(ne);depe.append(dpe);dene.append(dne)
        cvas.append(backend.array(cva));dvas.append(backend.array(dva));net_marks.append(deflated_net)
    npv=backend.array(backend.sum(raw[:,:,0])/n if date_start==0 else 0.0)
    return LgmGraphValues(plan.identity,plan.scenario_identity,plan.assignments.trade_ids,plan.dates[date_start:date_stop],
            plan.path_ids[start:stop],raw,numeraires,deflated,nets,
            backend.stack(raw_epe),backend.stack(raw_ene),backend.stack(depe),backend.stack(dene),
            tuple(net_marks),npv,backend.stack(cvas),backend.stack(dvas),n)
