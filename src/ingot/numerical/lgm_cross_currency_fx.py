"""Exact frozen-model FX carry shift and graph numeraire diagnostics."""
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
    """Prebound exact native base state, physical carry and foreign numeraire.

    In cross_asset_transition the ONLY initial-market dependence of the FX
    transition mean is log(P_f(end)/P_f(start)*P_d(start)/P_d(end)).
    Under fixed model/vol/correlation, the ordered innovations and all rate
    states and other means are unchanged. The carry shifts telescope;
    retain the exact native base log path and add the graph change of the
    two model-bound log discounts and the oriented initial log spot.
    """
    plan: object
    cpu: object
    ops: object = field(init=False,repr=False)
    base_rates: object = field(init=False,repr=False)
    base_spot: float = field(init=False)
    base_log: object = field(init=False,repr=False)
    domestic: object = field(init=False,repr=False)
    foreign: object = field(init=False,repr=False)
    foreign_num_points: object = field(init=False,repr=False)
    foreign_h: object = field(init=False,repr=False)
    foreign_zeta: object = field(init=False,repr=False)

    def __post_init__(self):
        plan,cpu=self.plan,self.cpu
        ops=cpu.ops
        ng=plan.foreign_numeraire_geometry
        for name,value in (
            ("ops",ops),("base_rates",ops.array(plan.zero_rates)),
            ("base_spot",plan.request.spot.rate),
            ("base_log",ops.array(np.array(plan.base_fx_log.array,copy=True))),
            ("domestic",cpu.points(tuple(g.domestic for g in plan.carry_geometry))),
            ("foreign",cpu.points(tuple(g.foreign for g in plan.carry_geometry))),
            ("foreign_num_points",cpu.points(tuple(g.discount for g in ng))),
            ("foreign_h",cpu.values(g.h for g in ng)[:,None]),
            ("foreign_zeta",cpu.values(g.zeta for g in ng)[:,None])):
            object.__setattr__(self,name,value)

    def logs(self,factors):
        if factors.shape!=(len(self.plan.zero_rates)+1,):
            raise ValueError("cross-currency factors require physical zero nodes and one oriented spot")
        rates,spot=factors[:-1],factors[-1:]
        # Keep positive oriented spot a physical leaf. At the exact base
        # the delta nodes and spot ratio are exactly zero/one, respectively.
        self.ops.validate_positive(spot)
        logs=log_discount_nodes(rates,self.plan.node_times,self.ops)
        delta=log_discount_nodes(rates-self.base_rates,self.plan.node_times,self.ops)
        shift=self.cpu.module.log(spot/self.base_spot)
        return logs,FxCarryInputs(delta,shift)

    @staticmethod
    def _slice(points,start,stop):
        return type(points)(*(x[start:stop] for x in points))

    def log_spots(self,carry,date_start,date_stop,path_start,path_stop):
        cpu=self.cpu
        domestic=cpu.log_discount(carry.delta_logs,self._slice(self.domestic,date_start,date_stop))
        foreign=cpu.log_discount(carry.delta_logs,self._slice(self.foreign,date_start,date_stop))
        shift=(foreign-domestic)[:,None]+carry.spot_log_shift
        values=self.base_log[date_start:date_stop,path_start:path_stop]+shift
        self.ops.validate(values)
        return values

    def spots(self,carry,date_start,date_stop,path_start,path_stop):
        values=self.cpu.module.exp(self.log_spots(carry,date_start,date_stop,path_start,path_stop))
        self.ops.validate_positive(values)
        return values

    def foreign_numeraires(self,logs,states,date_start,date_stop,path_start,path_stop):
        n=len(self.plan.dates)
        points=self._slice(self.foreign_num_points,date_start,date_stop)
        discount=self.cpu.discount(logs,points)[:,None]
        nums=lgm_numeraire_value(discount,self.foreign_h[date_start:date_stop],
                   self.foreign_zeta[date_start:date_stop],
                   states[n+date_start:n+date_stop,path_start:path_stop],exp_fn=self.cpu.module.exp)
        self.ops.validate_positive(nums)
        return nums.T
