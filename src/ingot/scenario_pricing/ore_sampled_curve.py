"""Pinned ORE ScenarioSimMarket log-linear sampled-tenor EUR curve view."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.simulation.lgm import LGM1F


_TENORS=("3M","6M","1Y","2Y","3Y","4Y","5Y","7Y","10Y","12Y","15Y","20Y")


def pinned_sampled_tenors(simulation_xml: bytes) -> tuple[str,...]:
    root=ET.fromstring(simulation_xml)
    node=root.find("./Market/YieldCurves/Configuration")
    if node is None or (node.findtext("Tenors") or "").replace(" ","").split(",")!=list(_TENORS):
        raise ValueError("source sampled EUR yield tenor set differs")
    if (node.findtext("Interpolation") or "").strip()!="LogLinear" or (
            node.findtext("Extrapolation") or "").strip()!="Y":
        raise ValueError("source sampled yield interpolation or extrapolation differs")
    return _TENORS


@dataclass(frozen=True, slots=True)
class OreSampledCurve:
    """Path-vector ORE curve at one scenario observation date.

    Nodes are quoted at ``observation + tenor`` but interpolated at the fixed
    ``asof + tenor`` ACT/360 times, as in ScenarioSimMarket::addYieldCurve.
    Extrapolation is the last log-discount slope (flat forward).
    """
    observation_date: date
    source: object
    model: LGM1F
    state: np.ndarray
    tenors: tuple[str,...] = _TENORS
    model_time: float | None = None
    _times: tuple[float,...] = field(init=False,repr=False)
    _logs: np.ndarray = field(init=False,repr=False)

    def __post_init__(self):
        if self.tenors!=_TENORS or self.source.day_counter!="ACT/360":
            raise ValueError("pinned ACT/360 sampled tenor curve required")
        if self.observation_date<self.source.reference_date:
            raise ValueError("observation predates source reference")
        x=np.array(self.state,dtype=float,copy=True)
        if x.ndim!=1 or not np.isfinite(x).all():
            raise ValueError("finite one-dimensional scenario states required")
        asof=self.source.reference_date
        qobs=ql.Date(self.observation_date.day,self.observation_date.month,self.observation_date.year)
        qasof=ql.Date(asof.day,asof.month,asof.year)
        times=[0.]
        values=[np.ones(len(x))]
        date_time=(self.observation_date-asof).days/360.
        t=date_time if self.model_time is None else float(self.model_time)
        if not isfinite(t) or t<0:
            raise ValueError("finite non-negative process time required")
        for tenor in self.tenors:
            period=ql.Period(tenor)
            base=(qasof+period).to_date()
            end=(qobs+period).to_date()
            node_time=(base-asof).days/360.
            maturity=t+(end-self.observation_date).days/360.
            quote=np.maximum(self.model.conditional_bond(t,maturity,x,self.source),1e-5)
            if node_time<=times[-1]: raise ValueError("sampled tenor times must increase")
            times.append(node_time)
            values.append(quote)
        matrix=np.vstack(values)
        if np.any(matrix<=0) or not np.isfinite(matrix).all():
            raise ValueError("invalid sampled discount nodes")
        x.setflags(write=False)
        matrix.setflags(write=False)
        object.__setattr__(self,"state",x)
        object.__setattr__(self,"_times",tuple(times))
        logs=np.log(matrix)
        logs.setflags(write=False)
        object.__setattr__(self,"_logs",logs)

    def discount_date(self, target: date) -> np.ndarray:
        if target<self.observation_date:
            raise ValueError("sampled curve cannot discount to a past date")
        u=(target-self.observation_date).days/360.
        times=self._times
        if u==0: return np.ones(len(self.state))
        right=int(np.searchsorted(times,u,side="right"))
        if right>=len(times): right=len(times)-1
        left=right-1
        weight=(u-times[left])/(times[right]-times[left])
        return np.exp(self._logs[left]+weight*(self._logs[right]-self._logs[left]))
