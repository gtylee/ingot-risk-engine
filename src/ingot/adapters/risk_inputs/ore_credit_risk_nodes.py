"""Configured average-hazard and discount grids for CDS sensitivity."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, log
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    CreditRiskSource, _bool, _required, credit_curve_from_averages,
)
from ingot.adapters.report_inputs.curvebuilding_credit import _cds_calendar
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey, OREFactorLabel
from ingot.sensitivity.types import ResolvedShift


def tenors(value: str):
    result=tuple(t.strip() for t in value.split(",") if t.strip())
    if not result or len(set(result))!=len(result) or any(ql.Period(t).length()<=0 for t in result):
        raise UnsupportedInputError("positive unique source risk tenors required")
    return result


def _setting(node, field, template, default=None):
    keyed=[x for x in node.findall(field) if x.get("key")==template]
    unkeyed=[x for x in node.findall(field) if not x.get("key")]
    found=keyed or unkeyed
    if len(found)>1:
        raise UnsupportedInputError("conflicting selected risk shift fields")
    return (found[0].text or "").strip() if found else default


def shifts_for(node, *, family, name, currency, template):
    labels=tenors(_required(node,"ShiftTenors"))
    kind=_setting(node,"ShiftType",template)
    size=float(_setting(node,"ShiftSize",template))
    scheme=_setting(node,"ShiftScheme",template,"Forward")
    if kind not in ("Absolute","Relative") or scheme not in ("Forward","Backward","Central") or not isfinite(size) or size<=0:
        raise UnsupportedInputError("unsupported source CDS sensitivity shift")
    credit=family=="SURVIVAL_PROBABILITY"
    if credit and kind!="Absolute":
        raise UnsupportedInputError("credit relative averaged hazard shift is not yet supported")
    ore="SurvivalProbability" if credit else "DiscountCurve"
    role="DefaultCurves" if credit else "DiscountingCurves"
    return tuple(ResolvedShift(RiskFactorKey(family,name,{"pillar":t}),OREFactorLabel(ore,name,i),
         BuiltNodeKey(f"{role}/{name}/{t}"),role,"average_hazard" if credit else "zero_rate","decimal",
         currency,"credit" if credit else "interest_rate",size,kind.lower(),scheme.lower())
         for i,t in enumerate(labels))


@dataclass(frozen=True, slots=True)
class CreditNodeGrid:
    name: str
    asof: date
    tenors: tuple[str,...]
    dates: tuple[ql.Date,...]
    times: tuple[float,...]
    averages: tuple[float,...]
    counter: ql.DayCounter
    recovery: float

    def curve(self, values=None):
        return credit_curve_from_averages(self.asof,self.dates,self.counter,
                                         self.averages if values is None else values)


def credit_grid(source: CreditRiskSource, name: str, raw_curve, recovery, *,
                simulation, config, align):
    defaults=simulation.find("./Market/DefaultCurves")
    if defaults is None or name not in [x.text for x in defaults.findall("Names/Name")]:
        raise UnsupportedInputError("credit curve is not present in configured simulation market")
    if (not _bool(defaults.findtext("SimulateSurvivalProbabilities") or "false")
            or (defaults.findtext("Extrapolation") or "FlatFwd")!="FlatFwd"):
        raise UnsupportedInputError("unsupported source simulation credit settings")
    source_tenors=tenors(_required(defaults,"Tenors"))
    anchor=ql.Date.from_date(source.asof)
    if align and config is not None:
        labels=tenors(_required(config,"ShiftTenors"))
        par=config.find("ParConversion")
        if par is None or len(par.findall("Conventions/Convention[@id='CDS']"))!=1:
            raise UnsupportedInputError("source credit par-pillar alignment requires CDS conventions")
        kinds=tuple(x.strip() for x in _required(par,"Instruments").split(","))
        if kinds!=("CDS",)*len(labels):
            raise UnsupportedInputError("credit par-pillar alignment requires CDS helpers")
        conv_id=_required(par,"Conventions/Convention[@id='CDS']")
        raw_conventions=source.paths["conventionsFile"].read_bytes()
        root=ET.fromstring(raw_conventions)
        nodes=[n for n in root.findall("CDS") if n.findtext("Id")==conv_id]
        if len(nodes)!=1 or nodes[0].findtext("Rule")!="CDS2015":
            raise UnsupportedInputError("unsupported credit par-pillar CDS rules")
        conv=nodes[0]
        from ingot.cashflows.schedules import _convention
        cal=_cds_calendar(raw_conventions,conv_id)
        dates=tuple(cal.adjust(ql.cdsMaturity(anchor,ql.Period(t),ql.DateGeneration.CDS2015),
                               _convention(_required(conv,"PaymentConvention"))) for t in labels)
    else:
        labels=source_tenors
        dates=tuple(anchor+ql.Period(t) for t in labels)
    dc=raw_curve.dayCounter()
    times=tuple(dc.yearFraction(anchor,d) for d in dates)
    if not all(a<b for a,b in zip((0.,*times),times)):
        raise UnsupportedInputError("credit node grid must increase")
    averages=tuple(-log(max(float(raw_curve.survivalProbability(d,True)),1e-8))/t
                   for d,t in zip(dates,times,strict=True))
    return CreditNodeGrid(name,source.asof,labels,(anchor,*dates),times,averages,dc,recovery)


def shifted_credit_curve(grid, shifts, changes):
    """Apply native triangular bumps to average hazards, not probabilities."""
    vals=list(grid.averages)
    for key,change in changes.items():
        if not change:continue
        tenor=key.coordinate_value("pillar")
        labels=tuple(s.key.coordinate_value("pillar") for s in shifts)
        if tenor not in labels or any(t not in grid.tenors for t in labels):
            raise UnsupportedInputError("credit shift is absent from configured simulation grid")
        times=tuple(grid.times[grid.tenors.index(t)] for t in labels)
        j=labels.index(tenor);center=times[j]
        for i,x in enumerate(grid.times):
            if len(times)==1:weight=1.
            elif x<=center:
                weight=1. if j==0 else (max(0.,(x-times[j-1])/(center-times[j-1])))
            else:
                weight=1. if j==len(times)-1 else max(0.,(times[j+1]-x)/(times[j+1]-center))
            vals[i]+=change*weight
    return grid.curve(vals)
