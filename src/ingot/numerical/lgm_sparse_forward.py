"""Bounded no-grad float64 CPU execution of immutable sparse coupon blocks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ingot.aad_lgm_sparse_plan import PreparedSparseLgmForward
from ingot.aad_lgm_cross_currency_plan import PreparedCrossCurrencyLgm
from ingot.numerical.lgm_cross_currency_fx import BoundFxCarry
from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from ingot.numerical.log_discount import log_discount_nodes
from ingot.numerical.overnight_compound_graph import compounded_rate_rows, compound_workspace_rows
from ingot.simulation.lgm import lgm_conditional_bond_value, lgm_numeraire_value


class _Points(NamedTuple):
    left: object
    right: object
    weight: object


class _Bonds(NamedTuple):
    rows: object
    starts: _Points
    ends: _Points
    ht: object
    hm: object
    zeta: object
    count: int


class _Forwards(NamedTuple):
    start: object
    end: object
    accrual: object
    count: int


class _Terms(NamedTuple):
    target: object
    payment: object
    scale: object
    forward: object | None
    spread: object | None
    count: int
    target_start: int | None
    conversion_rows: object | None


@dataclass(frozen=True, slots=True)
class _BoundBlock:
    start: int
    stop: int
    bonds: _Bonds
    forwards: _Forwards | None
    ordinals: tuple[tuple[_Terms, ...], ...]
    compound_prefixes: tuple = ()
    compounded_rates: tuple = ()


class _Cpu:
    """Backend maps bound once; no repeated per-term dtype/finite checks."""
    def __init__(self, backend):
        self.ops=backend
        self.torch=backend.identity.name=="torch"
        if backend.identity.device!="cpu":
            raise ValueError("Stage A sparse forward only supports float64 CPU")
        if self.torch:
            import torch
            self.module=torch
        else:
            self.module=np

    def indices(self, values):
        if self.torch:
            return self.module.tensor(values,dtype=self.module.long,device="cpu")
        return np.asarray(values,dtype=np.int64)

    def values(self, values):
        return self.ops.array(tuple(values))

    def zeros(self,shape):
        if self.torch:
            return self.module.zeros(shape,dtype=self.module.float64,device="cpu")
        return self.module.zeros(shape,dtype=self.module.float64)

    def take(self,x,inds):
        return x.index_select(0,inds) if self.torch else x[inds]

    def add_at(self,raw,target,value):
        # Targets are unique within an ordinal. Explicit read, add and
        # write, never atomic scatter-add or reassociated reduction.
        if self.torch:
            raw.index_copy_(0,target,raw.index_select(0,target)+value)
        else:
            raw[target]+=value

    def points(self,points):
        return _Points(self.indices(tuple(p.left for p in points)),
                       self.indices(tuple(p.right for p in points)),
                       self.values(p.weight for p in points))

    def log_discount(self,logs,points):
        left=self.take(logs,points.left)
        right=self.take(logs,points.right)
        return left+points.weight*(right-left)

    def discount(self,logs,points):
        return self.module.exp(self.log_discount(logs,points))

    def bonds(self,bonds,state_rows):
        return _Bonds(self.indices(tuple(state_rows(b) for b in bonds)),
                      self.points(tuple(b.start for b in bonds)),
                      self.points(tuple(b.end for b in bonds)),
                      self.values(b.h_t for b in bonds)[:,None],
                      self.values(b.h_maturity for b in bonds)[:,None],
                      self.values(b.zeta for b in bonds)[:,None],len(bonds))

    def forwards(self,forwards):
        if not forwards:
            return None
        return _Forwards(self.indices(tuple(f.start_bond for f in forwards)),
                         self.indices(tuple(f.end_bond for f in forwards)),
                         self.values(f.accrual for f in forwards)[:,None],len(forwards))

    def terms(self,rows, floating):
        if not rows:
            return None
        targets=tuple(t.target for t in rows)
        contiguous=targets[0] if all(x==targets[0]+i for i,x in enumerate(targets)) else None
        conversion=(self.indices(tuple(t.conversion_row for t in rows))
                    if rows[0].conversion_row is not None else None)
        return _Terms(self.indices(targets),
                      self.indices(tuple(t.payment_bond for t in rows)),
                      self.values(t.signed_nominal_accrual if floating else t.amount for t in rows)[:,None],
                      self.indices(tuple(t.forward for t in rows)) if floating else None,
                      self.values(t.spread for t in rows)[:,None] if floating else None,len(rows),contiguous,conversion)

    def bind(self,block,state_rows):
        ordinals=[]
        for o in block.ordinals:
            terms=[]
            for rows,floating in ((o.constants,False),(o.floating,True)):
                # At this ordinal every target is unique; independent local
                # and foreign subgroups need no dummy FX factors.
                for converted in (False,True):
                    selected=tuple(t for t in rows if (t.conversion_row is not None)==converted)
                    if selected:
                        terms.append(self.terms(selected,floating))
            ordinals.append(tuple(terms))
        return _BoundBlock(block.start,block.stop,self.bonds(block.bonds,state_rows),
                           self.forwards(block.forwards),tuple(ordinals),
                           block.compound_prefixes,block.compounded_rates)


@dataclass(frozen=True, slots=True, eq=False)
class SparseLgmForwardCpu:
    """Opt-in CPU forward evaluator. Static backend arrays remain private.

    Currency/model/physical risk identities are bound by the immutable source
    plan. All path work is limited to contiguous date and path blocks, with
    unique-target coupon-ordinal accumulation directly into one raw cube.
    """
    plan: PreparedSparseLgmForward | PreparedCrossCurrencyLgm
    backend: NumericalBackend = field(kw_only=True)
    workspace_bytes: int = field(default=64*1024**2, kw_only=True)
    path_batch_size: int | None = field(default=None, kw_only=True)
    _cpu: _Cpu = field(init=False, repr=False)
    _blocks: tuple[_BoundBlock,...] = field(init=False, repr=False)
    _state: object = field(init=False, repr=False)
    _rates: object = field(init=False, repr=False)
    _num_points: _Points = field(init=False, repr=False)
    _num_h: object = field(init=False, repr=False)
    _num_z: object = field(init=False, repr=False)
    _workspace: int = field(init=False, repr=False)
    _path_limit: int = field(init=False, repr=False)
    _fx: BoundFxCarry | None = field(init=False, repr=False)

    def __post_init__(self):
        plan,backend=self.plan,self.backend
        workspace_bytes,path_batch_size=self.workspace_bytes,self.path_batch_size
        if not isinstance(plan,(PreparedSparseLgmForward,PreparedCrossCurrencyLgm)):
            raise TypeError("compiler-derived sparse LGM plan required")
        if type(workspace_bytes) is not int or workspace_bytes<1024**2:
            raise ValueError("workspace budget must be at least 1 MiB")
        if path_batch_size is not None and (type(path_batch_size) is not int or path_batch_size<=0):
            raise ValueError("positive path block size required")
        cpu=_Cpu(backend)
        ng=plan.numeraire_geometry
        if isinstance(plan,PreparedCrossCurrencyLgm):
            pos={code:i for i,code in enumerate(plan.currencies)}
            ref_ccy={b.curve_id:b.currency for b in plan.selection.curve_bindings}
            def state_row(b):
                return pos[ref_ccy[b.curve_id]]*len(plan.dates)+b.row
            fx=BoundFxCarry(plan,cpu)
        else:
            def state_row(b):
                return b.row
            fx=None
        for name,value in (
            ("_cpu",cpu),("_blocks",tuple(cpu.bind(b,state_row) for b in plan.blocks)),
            ("_state",backend.array(np.array(plan.state.array,copy=True))),
            ("_rates",backend.array(plan.factor_values)),("_fx",fx),
            ("_num_points",cpu.points(tuple(g.discount for g in ng))),
            ("_num_h",cpu.values(g.h for g in ng)[:,None]),
            ("_num_z",cpu.values(g.zeta for g in ng)[:,None]),
            ("_workspace",workspace_bytes),("_path_limit",path_batch_size or len(plan.path_ids))):
            object.__setattr__(self,name,value)

    def _block_values(self,block,logs,states,paths,fx_spots=None):
        """Shared exact graph-capable conditional vectors and ordered term batches."""
        cpu,ops=self._cpu,self.backend
        b=block.bonds
        ds=cpu.discount(logs,b.starts)[:,None]
        de=cpu.discount(logs,b.ends)[:,None]
        bonds=lgm_conditional_bond_value(ds,de,b.ht,b.hm,b.zeta,
                            cpu.take(states,b.rows),exp_fn=cpu.module.exp)
        ops.validate_positive(bonds)
        f=block.forwards
        forwards=(simple_forward_from_discounts(cpu.take(bonds,f.start),cpu.take(bonds,f.end),f.accrual)
                   if f is not None else None)
        forwards=compounded_rate_rows(cpu,block,bonds,forwards,paths)
        if forwards is not None:
            ops.validate(forwards)
        # Bound the largest per-ordinal temporary matrices separately.
        width=max(1,(self._workspace//2)//(8*(7 if fx_spots is not None else 5)*paths))
        for ordinal in block.ordinals:
            for term in ordinal:
                for lo in range(0,term.count,width):
                    hi=min(lo+width,term.count)
                    payment=cpu.take(bonds,term.payment[lo:hi])
                    scale=term.scale[lo:hi]
                    amount=scale
                    if term.forward is not None:
                        amount=scale*(cpu.take(forwards,term.forward[lo:hi])+term.spread[lo:hi])
                    value=amount*payment
                    if term.conversion_rows is not None:
                        if fx_spots is None:
                            raise ValueError("foreign term requires its actual modeled report conversion")
                        value=value*cpu.take(fx_spots,term.conversion_rows[lo:hi])
                    yield term,lo,hi,value

    def _block_marks(self,block,logs,states,raw,fx_spots=None):
        for term,lo,hi,value in self._block_values(block,logs,states,raw.shape[1],fx_spots):
            if term.target_start is not None:
                raw[term.target_start+lo:term.target_start+hi]+=value
            else:
                self._cpu.add_at(raw,term.target[lo:hi],value)
        self.backend.validate(raw)

    def _numeraires(self,logs,date_start,date_stop,path_start,path_stop):
        cpu,ops=self._cpu,self.backend
        # Slice immutable physical interpolation and model maps along exact dates.
        points=_Points(*(x[date_start:date_stop] for x in self._num_points))
        df=cpu.discount(logs,points)[:,None]
        nums=lgm_numeraire_value(df,self._num_h[date_start:date_stop],self._num_z[date_start:date_stop],
                    self._state[date_start:date_stop,path_start:path_stop],exp_fn=cpu.module.exp).T
        ops.validate_positive(nums)
        return nums

    def _factor_input(self,zero_rates,factor_values):
        if zero_rates is not None and factor_values is not None:
            raise ValueError("choose one explicit factor vector")
        if self._fx is not None and zero_rates is not None:
            raise ValueError("cross-currency risk uses factor_values including oriented spots")
        values=factor_values if factor_values is not None else zero_rates
        return self._rates if values is None else values

    def _curve_logs(self,factors):
        if self._fx is not None:
            return self._fx.logs(factors)
        return log_discount_nodes(factors,self.plan.node_times,self.backend),None

    def _evaluate(self,rates,start,stop):
        p,ops,cpu=self.plan,self.backend,self._cpu
        logs,carry=self._curve_logs(rates)
        n_trades=len(p.assignments.trade_ids)
        d=len(p.dates); n=stop-start
        raw=cpu.zeros((d*n_trades,n))
        for block in self._blocks:
            # Conservative cap for multiple live bond/forward temporary
            # arrays; reserve half for per-ordinal gathers. Full output
            # worth of raw+deflated is returned separately, not workspace.
            forward_count=block.forwards.count if block.forwards is not None else 0
            bytes_per_path=8*(5*block.bonds.count+4*forward_count+compound_workspace_rows(block)+
                              (3*self._fx.count*(block.stop-block.start) if self._fx is not None else 0))
            cap=(self._workspace//2)//max(1,bytes_per_path)
            if cap<1:
                raise ValueError("one date block exceeds the sparse workspace budget")
            slab=min(self._path_limit,cap,n)
            for lo in range(0,n,slab):
                hi=min(lo+slab,n)
                spots=(self._fx.spots(carry,block.start,block.stop,start+lo,start+hi)
                       if self._fx is not None else None)
                self._block_marks(block,logs,self._state[:,start+lo:start+hi],
                                  raw[block.start*n_trades:block.stop*n_trades,lo:hi],spots)
        raw=raw.reshape((d,n_trades,n))
        raw=raw.transpose(1,2,0) if not cpu.torch else raw.permute(1,2,0)
        # State numeraires need all dates but are much smaller than trade cubes.
        nums=self._numeraires(logs,0,d,start,stop)
        return complete_lgm_graph(p,ops,raw,nums,start,stop)

    def evaluate(self, *, zero_rates=None, factor_values=None, start=0, stop=None):
        """Return exact raw/deflated/path/profile output; refuses gradient leaves."""
        n=len(self.plan.path_ids)
        stop=n if stop is None else stop
        if type(start) is not int or type(stop) is not int or not 0<=start<stop<=n:
            raise ValueError("nonempty contiguous path range required")
        rates=self._factor_input(zero_rates,factor_values)
        self.backend.validate(rates)
        if self._cpu.torch:
            if rates.requires_grad:
                raise ValueError("Stage A is forward-only; use reviewed original graph for AAD")
            import torch
            with torch.no_grad():
                return self._evaluate(rates,start,stop)
        return self._evaluate(rates,start,stop)
