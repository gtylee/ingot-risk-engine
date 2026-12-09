"""Bounded static-credit CCS graph on physical ORE frozen-model shifts."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

from ingot.exposure.kernels import CreditInputs, NettingAssignments
from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from ingot.scenario_pricing.ccs_lgm import _flows
from ingot.scenario_pricing.ccs_lgm_torch import (
    _needed_backfills, evaluate_torch_ccs_lgm_marks,
)
from ingot.scenario_pricing.ccs_lgm_types import LgmCCSPathBindings
from ingot.scenario_pricing.ore_torch_frozen_shift import (
    OreFrozenShiftPlan, OreTorchFrozenShiftMarket,
)


@dataclass(frozen=True, slots=True)
class OreFrozenCcsGraphPlan:
    """Explicit CCS-only static unsecured exposures; no collateral or quote AAD.

    Credit curves are fixed caller-supplied source-bound inputs. Netting comes
    from the exact CCS contract book, never a per-trade positive-part sum.
    Portfolio mixing can consume the same marks and model numeraire through
    the common graph contract; this plan does not silently add other trades.
    """

    bindings: LgmCCSPathBindings
    shifts: OreFrozenShiftPlan
    credits: tuple[tuple[str, CreditInputs], ...]
    assignments: NettingAssignments = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if (not isinstance(self.bindings,LgmCCSPathBindings)
                or not isinstance(self.shifts,OreFrozenShiftPlan)
                or self.shifts.source_market is not self.bindings.market):
            raise ValueError("CCS graph plan requires exact typed source bindings and shifts")
        contracts=self.bindings.book.contracts
        assignments=NettingAssignments(tuple(c.trade_id for c in contracts),
                                       tuple(c.netting_set for c in contracts))
        counterparties={}
        for contract in contracts:
            if counterparties.setdefault(contract.netting_set,contract.counterparty)!=contract.counterparty:
                raise ValueError("CCS netting set cannot combine different source counterparties")
        credits=tuple(self.credits); selected=dict(credits)
        if (len(selected)!=len(credits) or set(selected)!=set(assignments.netting_sets)
                or any(not isinstance(credit,CreditInputs) or credit.dates!=self.dates
                       or credit.clock_id!=self.scenario_identity.day_counter
                       for credit in selected.values())):
            raise ValueError("CCS graph credit inputs differ from exact netting/date/clock axes")
        object.__setattr__(self,"credits",credits)
        object.__setattr__(self,"assignments",assignments)
        payload=(self.shifts.identity,self.bindings.book,self.bindings.source_sha256,
            tuple(self.bindings.index_periods.items()),tuple(self.bindings.index_backfills.items()),
            tuple(self.bindings.observed_fixings.items()),tuple(self.bindings.observed_fx_fixings.items()),
            tuple(self.bindings.fx_reset_periods.items()),tuple(self.bindings.fx_reset_backfills.items()),
            self.bindings.asof_fixing_treatment,assignments,credits)
        object.__setattr__(self,"identity",sha256(repr(payload).encode()).hexdigest())

    @property
    def dates(self):
        return self.bindings.market.paths.grid.calendar_dates

    @property
    def path_ids(self):
        return self.bindings.market.paths.path_ids

    @property
    def scenario_identity(self):
        return self.bindings.market.paths.identity


def _estimate_graph_bytes(plan, dates, path_count):
    """Conservative numeric tensor estimate, excluding allocator/graph metadata."""
    live=sum(payment>day for day in dates for contract in plan.bindings.book.contracts
             for payment,_,_ in _flows(contract))
    rates,fx=_needed_backfills(plan.bindings,dates)
    backfills=(len(rates & set(plan.bindings.index_backfills))
               +len(fx & set(plan.bindings.fx_reset_backfills)))
    grid=plan.bindings.market.conditional_curve_grid
    tenors=len(grid.node_dates(dates[0]))
    roles=len(plan.shifts.model_references)+len(plan.shifts.projection_references)
    # Retained conditional tenor discount/log intermediates, flow products,
    # fixings, ordered additions, net profiles and objective buffers.
    return 8*path_count*(24*live+16*backfills*tenors
                         +12*len(dates)*roles*tenors+16*len(dates)*len(plan.assignments.trade_ids))


def evaluate_frozen_ccs_graph_block(plan: OreFrozenCcsGraphPlan, *, factors,
                                   date_start:int, date_stop:int,
                                   path_start:int, path_stop:int,
                                   graph_workspace_bytes:int=128*1024**2):
    """One explicit contiguous date/path slab, sharing global-N static XVA.

    The caller may differentiate smooth objectives or apply an explicit kink
    policy to exposure objectives; this function returns graph values, not
    a claim that arbitrary CVA/PFE gradients exist. No cube float32 rounding
    is performed inside this smooth graph.
    """
    if not isinstance(plan,OreFrozenCcsGraphPlan):
        raise TypeError("typed frozen CCS graph plan required")
    if (type(date_start) is not int or type(date_stop) is not int
            or not 0<=date_start<date_stop<=len(plan.dates)
            or type(path_start) is not int or type(path_stop) is not int
            or not 0<=path_start<path_stop<=len(plan.path_ids)):
        raise ValueError("nonempty contiguous CCS graph date/path ranges required")
    if (type(graph_workspace_bytes) is not int or graph_workspace_bytes<1024**2
            or _estimate_graph_bytes(plan,plan.dates[date_start:date_stop],
                path_stop-path_start)>graph_workspace_bytes):
        raise ValueError("CCS graph exceeds the configured numeric workspace estimate; reduce date/path slab")
    market=OreTorchFrozenShiftMarket(plan.shifts,factors,path_start=path_start,path_stop=path_stop)
    marks=evaluate_torch_ccs_lgm_marks(plan.bindings,market,date_start=date_start,date_stop=date_stop)
    raw=market.backend.stack(tuple(marks[trade].T for trade in plan.assignments.trade_ids))
    return complete_lgm_graph(plan,market.backend,raw,market.numeraires(date_start,date_stop),
                              path_start,path_stop,date_start=date_start)
