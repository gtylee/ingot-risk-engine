"""Exact frozen-model FX carry shifts and graph numeraire diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ingot.numerical.log_discount import log_discount_nodes
from ingot.simulation.lgm import lgm_numeraire_value


@dataclass(frozen=True, slots=True)
class FxCarryInputs:
    delta_logs: object
    spot_log_shift: object


@dataclass(frozen=True, slots=True, eq=False)
class BoundFxCarry:
    """Exact native base states and each explicitly oriented FX carry.

    For each FX factor, cross_asset_transition's only initial-market
    dependence of the mean is log(P_f(b)/P_f(a)*P_d(a)/P_d(b)).
    Under fixed model/vol/correlation, ordered innovations and all rate
    states and other means are unchanged. The carry shifts telescope.
    Native base log state rows and graph carries retain native FX order.
    """
    plan: object
    cpu: object
    ops: object = field(init=False,repr=False)
    base_rates: object = field(init=False,repr=False)
    base_spots: object = field(init=False,repr=False)
    base_log: object = field(init=False,repr=False)
    domestic: object = field(init=False,repr=False)
    foreign: tuple = field(init=False,repr=False)
    foreign_num_points: tuple = field(init=False,repr=False)
    foreign_h: tuple = field(init=False,repr=False)
    foreign_zeta: tuple = field(init=False,repr=False)

    def __post_init__(self):
        plan,cpu=self.plan,self.cpu
        ops=cpu.ops
        ng=plan.foreign_numeraire_geometry
        for name,value in (
            ("ops",ops),("base_rates",ops.array(plan.zero_rates)),
            ("base_spots",ops.array(tuple(spot.rate for spot in plan.request.spots))),
            ("base_log",ops.array(np.array(plan.base_fx_log.array,copy=True))),
            ("domestic",cpu.points(tuple(g.domestic for g in plan.carry_geometry[0]))),
            ("foreign",tuple(cpu.points(tuple(g.foreign for g in rows))
                             for rows in plan.carry_geometry)),
            ("foreign_num_points",tuple(cpu.points(tuple(g.discount for g in rows)) for rows in ng)),
            ("foreign_h",tuple(cpu.values(g.h for g in rows)[:,None] for rows in ng)),
            ("foreign_zeta",tuple(cpu.values(g.zeta for g in rows)[:,None] for rows in ng))):
            object.__setattr__(self,name,value)

    @property
    def count(self):
        return len(self.foreign)

    def logs(self,factors):
        n=len(self.plan.zero_rates)
        if factors.shape!=(n+self.count,):
            raise ValueError("cross-currency factors require physical zero nodes and every oriented spot")
        rates,spots=factors[:n],factors[n:]
        # At exact base, shifts are exactly zero and spot ratios one.
        self.ops.validate_positive(spots)
        logs=log_discount_nodes(rates,self.plan.node_times,self.ops)
        delta=log_discount_nodes(rates-self.base_rates,self.plan.node_times,self.ops)
        shift=self.cpu.module.log(spots/self.base_spots)
        return logs,FxCarryInputs(delta,shift)

    @staticmethod
    def _slice(points,start,stop):
        return type(points)(*(x[start:stop] for x in points))

    def log_spots(self,carry,date_start,date_stop,path_start,path_stop):
        """Block-local FX-factor × date rows, then contiguous paths."""
        cpu=self.cpu
        n=len(self.plan.dates)
        domestic=cpu.log_discount(carry.delta_logs,self._slice(self.domestic,date_start,date_stop))
        rows=[]
        for j,points in enumerate(self.foreign):
            foreign=cpu.log_discount(carry.delta_logs,self._slice(points,date_start,date_stop))
            shift=(foreign-domestic)[:,None]+carry.spot_log_shift[j]
            rows.append(self.base_log[j*n+date_start:j*n+date_stop,path_start:path_stop]+shift)
        values=(cpu.module.cat(rows,dim=0) if cpu.torch else np.concatenate(rows,axis=0))
        self.ops.validate(values)
        return values

    def spots(self,carry,date_start,date_stop,path_start,path_stop):
        values=self.cpu.module.exp(self.log_spots(carry,date_start,date_stop,path_start,path_stop))
        self.ops.validate_positive(values)
        return values

    def foreign_numeraires(self,logs,states,pair_index,date_start,date_stop,path_start,path_stop):
        n=len(self.plan.dates)
        points=self._slice(self.foreign_num_points[pair_index],date_start,date_stop)
        discount=self.cpu.discount(logs,points)[:,None]
        offset=(pair_index+1)*n
        nums=lgm_numeraire_value(discount,self.foreign_h[pair_index][date_start:date_stop],
                   self.foreign_zeta[pair_index][date_start:date_stop],
                   states[offset+date_start:offset+date_stop,path_start:path_stop],exp_fn=self.cpu.module.exp)
        self.ops.validate_positive(nums)
        return nums.T
