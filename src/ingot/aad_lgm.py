"""Opt-in fixed-CRN LGM initial-curve NPV, exposure and static CVA/DVA AAD."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import numpy as np

from ingot.aad_lgm_plan import PreparedLgmXva, prepare_lgm_xva
from ingot.domain.risk_objective import RiskObjective
from ingot.errors import UnsupportedAnalyticsError
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.lgm_aad_graph import LgmGraphValues, evaluate_lgm_graph
from ingot.numerical.tensor_contracts import GradientResult
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class LgmXvaAadResult:
    """Global path-weighted objectives and their physical zero-node derivatives."""
    plan_identity: str
    scenario_identity: ScenarioIdentity
    dates: tuple[date, ...]
    path_count: int
    slab_count: int
    netting_sets: tuple[str, ...]
    npv: float
    cva_by_netting: tuple[float, ...]
    dva_by_netting: tuple[float, ...]
    raw_epe: tuple[tuple[float, ...], ...]
    raw_ene: tuple[tuple[float, ...], ...]
    deflated_epe: tuple[tuple[float, ...], ...]
    deflated_ene: tuple[tuple[float, ...], ...]
    npv_gradient: GradientResult
    cva_gradient: GradientResult
    dva_gradient: GradientResult

    def __post_init__(self):
        nets=tuple(self.netting_sets)
        gradients=(self.npv_gradient,self.cva_gradient,self.dva_gradient)
        if (not isinstance(self.plan_identity,str) or len(self.plan_identity)!=64
                or any(c not in "0123456789abcdef" for c in self.plan_identity)
                or not isinstance(self.scenario_identity,ScenarioIdentity)
                or self.scenario_identity.measure!="LGM"
                or len(self.scenario_identity.path_ids)!=self.path_count
                or not self.dates or self.dates[0]!=self.scenario_identity.clock_reference_date
                or any(type(day) is not date for day in self.dates)
                or any(b<=a for a,b in zip(self.dates,self.dates[1:]))
                or type(self.path_count) is not int or type(self.slab_count) is not int
                or not 0<self.slab_count<=self.path_count or not nets or len(set(nets))!=len(nets)
                or not isfinite(self.npv) or any(not isinstance(g,GradientResult) for g in gradients)
                or any(g.axis!=gradients[0].axis or g.backend!=gradients[0].backend for g in gradients)
                or tuple(g.objective.name for g in gradients)!=("lgm_initial_npv","lgm_cva","lgm_dva")
                or any(g.objective.measure!="LGM" or g.objective.market_treatment!="frozen_market" for g in gradients)):
            raise ValueError("LGM result requires exact plan, objectives and global path/slab identities")
        object.__setattr__(self,"netting_sets",nets)
        for name in ("cva_by_netting","dva_by_netting"):
            vals=tuple(float(x) for x in getattr(self,name))
            if len(vals)!=len(nets) or any(not isfinite(x) or x<0 for x in vals):
                raise ValueError("XVA results must be finite nonnegative netting-set values")
            object.__setattr__(self,name,vals)
        lengths=set()
        for name in ("raw_epe","raw_ene","deflated_epe","deflated_ene"):
            rows=tuple(tuple(float(x) for x in row) for row in getattr(self,name))
            if len(rows)!=len(nets) or any(not row or any(not isfinite(x) or x<0 for x in row) for row in rows):
                raise ValueError("exposure profiles must be finite nonnegative net/date arrays")
            lengths.update(len(row) for row in rows)
            object.__setattr__(self,name,rows)
        if lengths!={len(self.dates)}:
            raise ValueError("all exposure profiles must share an exact date axis")
        object.__setattr__(self,"dates",tuple(self.dates))

    @property
    def cva(self):
        return sum(self.cva_by_netting)

    @property
    def dva(self):
        return sum(self.dva_by_netting)

    @staticmethod
    def _rate_bp(gradient):
        return tuple(x*1e-4 for key,x in zip(gradient.axis.keys,gradient.values,strict=True)
                     if key.kind=="ZERO_RATE")

    @staticmethod
    def _spot_unit(gradient):
        return tuple((key,x) for key,x in zip(gradient.axis.keys,gradient.values,strict=True)
                     if key.kind=="FX_SPOT")

    @property
    def npv_delta_per_bp(self):
        return self._rate_bp(self.npv_gradient)

    @property
    def cva_delta_per_bp(self):
        return self._rate_bp(self.cva_gradient)

    @property
    def dva_delta_per_bp(self):
        return self._rate_bp(self.dva_gradient)

    @property
    def npv_spot_delta_per_unit(self):
        return self._spot_unit(self.npv_gradient)

    @property
    def cva_spot_delta_per_unit(self):
        return self._spot_unit(self.cva_gradient)

    @property
    def dva_spot_delta_per_unit(self):
        return self._spot_unit(self.dva_gradient)


def evaluate_lgm_xva(plan: PreparedLgmXva, *, backend: NumericalBackend, zero_rates=None,
                     start: int = 0, stop: int | None = None) -> LgmGraphValues:
    """Expose graph-bearing raw/deflated marks and exposure/XVA values.

    A slab contributes to the global path average, not a separate local mean.
    Do not average slab means or compute PFE from this result.
    """
    if not isinstance(plan,PreparedLgmXva):
        raise TypeError("typed prepared LGM risk plan required")
    return evaluate_lgm_graph(plan,backend=backend,zero_rates=zero_rates,start=start,stop=stop)


def _reject_live_sign_kinks(plan, values):
    """Exact zero with live credit-bearing cashflows is not a smooth derivative."""
    credit=dict(plan.credits)
    for net,marks in zip(values.netting_sets,values.deflated_net_marks,strict=True):
        trades={t for t,n in zip(plan.assignments.trade_ids,plan.assignments.netting_sets,strict=True) if n==net}
        payments=[f.pay_date for f in plan.cashflows if f.trade_id in trades]
        config=credit[net]
        active=[i for i,day in enumerate(plan.dates) if i>0 and any(p>day for p in payments)
                and (config.counterparty_survival[i-1]>config.counterparty_survival[i]
                     or config.own_survival[i-1]>config.own_survival[i])]
        if active and bool((marks[:,active]==0.0).any().item()):
            raise UnsupportedAnalyticsError("live zero-net exposure at a credit-bearing date is a non-smooth sign kink")


def differentiate_lgm_xva(plan: PreparedLgmXva, *, path_batch_size: int = 128,
                          device: str = "cpu") -> LgmXvaAadResult:
    """Differentiate globally weighted NPV/CVA/DVA on contiguous fixed CRNs.

    All slab contributions use the full path count as denominator. Only
    completed first derivatives and scalar/profile results are materialized.
    The graph is released after each slab; no cross-slab graph is retained.
    """
    if not isinstance(plan,PreparedLgmXva) or type(path_batch_size) is not int or path_batch_size<=0:
        raise ValueError("typed prepared LGM plan and positive path slab size required")
    ops=NumericalBackend.torch(device)
    import torch

    n=len(plan.path_ids)
    nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
    values=np.zeros(1,dtype=np.float64)
    cvas,dvas=np.zeros(len(nets)),np.zeros(len(nets))
    profiles=[np.zeros((len(nets),len(plan.dates))) for _ in range(4)]
    derivatives=[np.zeros(len(plan.zero_rates)) for _ in range(3)]
    count=0
    for start in range(0,n,path_batch_size):
        count+=1
        z=ops.array(plan.zero_rates,requires_grad=True)
        result=evaluate_lgm_xva(plan,backend=ops,zero_rates=z,start=start,stop=min(n,start+path_batch_size))
        _reject_live_sign_kinks(plan,result)
        outputs=(result.npv,ops.sum(result.cva),ops.sum(result.dva))
        for i,output in enumerate(outputs):
            gradient,=torch.autograd.grad(output,z,retain_graph=i<2)
            derivatives[i]+=np.asarray(ops.materialize(gradient))
        values[0]+=ops.materialize(result.npv)[0]
        cvas+=np.asarray(ops.materialize(result.cva))
        dvas+=np.asarray(ops.materialize(result.dva))
        for accumulator,profile in zip(profiles,(result.raw_epe,result.raw_ene,result.deflated_epe,result.deflated_ene),strict=True):
            accumulator+=np.asarray(ops.materialize(profile)).reshape(accumulator.shape)
        # Release the last slab graph before constructing the next one.
        del result,outputs,z,gradient,output,profile
    gradients=tuple(GradientResult(RiskObjective(name,"currency_amount","LGM","frozen_market",
                        "pathwise",plan.selection.valuation_currency),plan.risk_axis,ops.identity,
                        tuple(float(x) for x in derivative))
                    for name,derivative in zip(("lgm_initial_npv","lgm_cva","lgm_dva"),derivatives,strict=True))
    immutable_profiles=tuple(tuple(tuple(float(x) for x in row) for row in matrix) for matrix in profiles)
    return LgmXvaAadResult(plan.identity,plan.scenario_identity,plan.dates,n,count,nets,float(values[0]),tuple(cvas),tuple(dvas),
                           *immutable_profiles,*gradients)


__all__=["PreparedLgmXva","LgmXvaAadResult","prepare_lgm_xva","evaluate_lgm_xva","differentiate_lgm_xva"]
