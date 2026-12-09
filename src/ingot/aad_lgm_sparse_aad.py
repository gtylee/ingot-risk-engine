"""Opt-in bounded date/path adjoints of the existing sparse LGM source plan."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ingot.aad_lgm import LgmXvaAadResult
from ingot.aad_lgm_sparse_plan import PreparedSparseLgmForward
from ingot.aad_lgm_cross_currency_plan import PreparedCrossCurrencyLgm
from ingot.domain.risk_objective import RiskObjective
from ingot.errors import UnsupportedAnalyticsError
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.lgm_sparse_forward import SparseLgmForwardCpu
from ingot.numerical.lgm_sparse_graph import (
    evaluate_sparse_lgm_graph_block, sparse_graph_bytes_per_path, sparse_graph_path_cap,
)
from ingot.numerical.tensor_contracts import GradientResult


@dataclass(frozen=True, slots=True)
class GraphDateBlock:
    """Auditable complete date range, contiguous path slabs, estimated bytes."""
    start: int
    stop: int
    path_ranges: tuple[tuple[int,int],...]
    estimated_peak_bytes: int

    def __post_init__(self):
        paths=tuple(tuple(x) for x in self.path_ranges)
        if (type(self.start) is not int or type(self.stop) is not int or not 0<=self.start<self.stop
                or type(self.estimated_peak_bytes) is not int or self.estimated_peak_bytes<0
                or any(len(x)!=2 or any(type(i) is not int for i in x) or not 0<=x[0]<x[1] for x in paths)
                or paths and (paths[0][0]!=0 or any(a[1]!=b[0] for a,b in zip(paths,paths[1:])))):
            raise ValueError("invalid exact graph date/path block receipt")
        if bool(paths)!=bool(self.estimated_peak_bytes):
            raise ValueError("only entirely empty date blocks omit path graphs")
        object.__setattr__(self,"path_ranges",paths)


@dataclass(frozen=True, slots=True)
class SparseLgmXvaAadResult(LgmXvaAadResult):
    """Original economic result, plus exact bounded graph-block evidence.

    The inherited slab_count is the greatest path-slab count within any
    date block; graph_block_count is the actual total graphs evaluated.
    """
    date_blocks: tuple[GraphDateBlock,...]
    graph_workspace_bytes: int

    def __post_init__(self):
        LgmXvaAadResult.__post_init__(self)
        rows=tuple(self.date_blocks)
        if (not rows or any(not isinstance(x,GraphDateBlock) for x in rows)
                or rows[0].start!=0 or rows[-1].stop!=len(self.dates)
                or any(a.stop!=b.start for a,b in zip(rows,rows[1:]))
                or any(r.path_ranges and r.path_ranges[-1][1]!=self.path_count for r in rows)
                or max(len(r.path_ranges) for r in rows)!=self.slab_count
                or type(self.graph_workspace_bytes) is not int or self.graph_workspace_bytes<1024**2
                or any(r.estimated_peak_bytes>self.graph_workspace_bytes for r in rows)):
            raise ValueError("sparse result requires complete date and global path coverage")
        object.__setattr__(self,"date_blocks",rows)

    @property
    def graph_block_count(self):
        return sum(len(r.path_ranges) for r in self.date_blocks)


def _active_credit_rows(source_block,plan,nets):
    """Exactly the old live-payment/sign-kink guard on the local date axis."""
    rows={n:set() for n in nets}
    if source_block is None:
        return rows
    ntrades=len(plan.assignments.trade_ids)
    credits=dict(plan.credits)
    if source_block.ordinals:
        first=source_block.ordinals[0]
        for term in (*first.constants,*first.floating):
            local,trade=divmod(term.target,ntrades)
            net=plan.assignments.netting_sets[trade]
            i=source_block.start+local
            credit=credits[net]
            if i>0 and (credit.counterparty_survival[i-1]>credit.counterparty_survival[i]
                        or credit.own_survival[i-1]>credit.own_survival[i]):
                rows[net].add(local)
    return {n:tuple(sorted(v)) for n,v in rows.items()}


def _reject_live_kinks(values,active):
    for net,marks in zip(values.netting_sets,values.deflated_net_marks,strict=True):
        rows=active[net]
        if rows and bool((marks[:,rows]==0.0).any().item()):
            raise UnsupportedAnalyticsError("live zero-net exposure at a credit-bearing date is a non-smooth sign kink")


def differentiate_sparse_lgm_xva(plan: PreparedSparseLgmForward | PreparedCrossCurrencyLgm, *, path_batch_size: int=512,
                                 workspace_bytes: int=64*1024**2,
                                 graph_workspace_bytes: int=128*1024**2) -> SparseLgmXvaAadResult:
    """NPV/CVA/DVA physical zero-node adjoints, fixed native CRNs.

    Differentiate each complete legal-net date/path block independently.
    All partial exposures and gradients carry the GLOBAL path denominator.
    Retain completed scalar/profile/gradient accumulators, not a full cube
    or graphs across blocks. PFE/discrete collateral/exercise not supported.
    """
    if not isinstance(plan,(PreparedSparseLgmForward,PreparedCrossCurrencyLgm)) or type(path_batch_size) is not int or path_batch_size<=0:
        raise ValueError("prepared sparse LGM plan and positive path slab required")
    if type(graph_workspace_bytes) is not int or graph_workspace_bytes<1024**2:
        raise ValueError("graph workspace estimate must be at least 1 MiB")
    ops=NumericalBackend.torch()
    import torch
    if torch.is_inference_mode_enabled():
        raise ValueError("sparse adjoints do not support torch.inference_mode")
    bound=SparseLgmForwardCpu(plan,backend=ops,workspace_bytes=workspace_bytes,
                              path_batch_size=path_batch_size)
    n=len(plan.path_ids)
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    npv=0.0
    cvas,dvas=np.zeros(len(nets)),np.zeros(len(nets))
    profiles=[np.zeros((len(nets),len(plan.dates))) for _ in range(4)]
    derivatives=[np.zeros(len(plan.factor_values)) for _ in range(3)]
    receipts=[]
    sources={b.start:b for b in plan.blocks}
    blocks={b.start:b for b in bound._blocks}
    with torch.enable_grad():
        for date_start in range(0,len(plan.dates),plan.date_block_size):
            date_stop=min(date_start+plan.date_block_size,len(plan.dates))
            dates=date_stop-date_start
            block=blocks.get(date_start)
            if block is None:
                # No future payments on any trade: all exposures and XVA
                # are structurally zero. No graph/gradient is necessary.
                receipts.append(GraphDateBlock(date_start,date_stop,(),0))
                continue
            cap=sparse_graph_path_cap(bound,block,dates,graph_workspace_bytes)
            ranges=tuple((start,min(start+cap,n)) for start in range(0,n,cap))
            estimate=sparse_graph_bytes_per_path(bound,block,dates)*max(b-a for a,b in ranges)
            receipts.append(GraphDateBlock(date_start,date_stop,ranges,estimate))
            active=_active_credit_rows(sources[date_start],plan,nets)
            for start,stop in ranges:
                z=ops.array(plan.factor_values,requires_grad=True)
                values=evaluate_sparse_lgm_graph_block(bound,factor_values=z,date_start=date_start,
                            path_start=start,path_stop=stop,graph_workspace_bytes=graph_workspace_bytes)
                _reject_live_kinks(values,active)
                outputs=(values.npv,ops.sum(values.cva),ops.sum(values.dva))
                # NPV is counted only once at global t0; date blocks without
                # t0 and length-one as-of CVA/DVA can be constant zeros.
                # Low-level graph evaluation has already asserted each
                # required live endpoint objective remains graph-bearing.
                active_outputs=[i for i,o in enumerate(outputs) if o.requires_grad]
                for k,i in enumerate(active_outputs):
                    gradient,=torch.autograd.grad(outputs[i],z,retain_graph=k<len(active_outputs)-1)
                    derivatives[i]+=np.asarray(ops.materialize(gradient))
                    del gradient
                npv+=ops.materialize(values.npv)[0]
                cvas+=np.asarray(ops.materialize(values.cva))
                dvas+=np.asarray(ops.materialize(values.dva))
                for accumulator,profile in zip(profiles,(values.raw_epe,values.raw_ene,
                            values.deflated_epe,values.deflated_ene),strict=True):
                    accumulator[:,date_start:date_stop]+=np.asarray(ops.materialize(profile)).reshape(len(nets),dates)
                # No graph value retained across independently evaluated blocks.
                del values,outputs,z,profile
    gradients=tuple(GradientResult(RiskObjective(name,"currency_amount","LGM","frozen_market",
                    "pathwise",plan.selection.valuation_currency),plan.risk_axis,ops.identity,
                    tuple(float(x) for x in derivative))
                    for name,derivative in zip(("lgm_initial_npv","lgm_cva","lgm_dva"),derivatives,strict=True))
    immutable_profiles=tuple(tuple(tuple(float(x) for x in row) for row in matrix) for matrix in profiles)
    return SparseLgmXvaAadResult(plan.identity,plan.scenario_identity,plan.dates,n,
        max(len(r.path_ranges) for r in receipts),nets,float(npv),tuple(cvas),tuple(dvas),
        *immutable_profiles,*gradients,tuple(receipts),graph_workspace_bytes)
