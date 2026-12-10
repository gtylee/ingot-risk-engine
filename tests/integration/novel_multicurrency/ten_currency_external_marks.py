"""Independent revaluation on ORE's exported conditional *market* state.

No valuation/exposure/NPV report is read by this module. This is a fixture
receipt, not the native stochastic generation route. The 8dp scenario export
sets a finite revaluation tolerance; full precision fixing/FX/numeraire
observations are separately carried by the native aggregation-state file.
"""
from __future__ import annotations

from bisect import bisect_right
import csv
from dataclasses import dataclass
from datetime import date
import gzip
from hashlib import sha256
from math import exp
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_fx_conventions import resolve_fx_value_date
from ingot.domain import FXForward
from ingot.market.contracts import compile_cashflow_specs
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.registry import IndexConventionRegistry


@dataclass(frozen=True)
class ExternalMarketReplay:
    dates: tuple[date, ...]
    path_ids: tuple[int, ...]
    trade_ids: tuple[str, ...]
    marks: np.ndarray
    source_digest: str
    market_dump_digest: str
    fixing_dump_digest: str


def reprice_external_market(case: Path, market_dump: Path, fixing_dump: Path) -> ExternalMarketReplay:
    source = read_request(case/"Input/ore.xml", analytic_scope=frozenset({"npv"}))
    snapshot = load_market_snapshot(source)
    built = build_source_bound_market(source,snapshot)
    asof = snapshot.asof
    q_asof = ql.Date.from_date(asof)
    model_source=ET.parse(case/"Input/simulation.xml").getroot()
    tenors = tuple(ql.Period(t) for t in model_source.findtext("Market/YieldCurves/Configuration/Tenors").split(","))
    records = tuple(csv.DictReader(market_dump.open()))
    dates = tuple(sorted({date.fromisoformat(row["#Date"]) for row in records}))
    paths = tuple(sorted({int(row["Scenario"]) for row in records}))
    path_grid={(date.fromisoformat(row["#Date"]),int(row["Scenario"])):row for row in records}
    if len(path_grid)!=len(records) or set(path_grid)!={(d,p) for d in dates for p in paths}:
        raise ValueError("external market scenario receipt has incomplete or duplicated path/date axes")
    raw=fixing_dump.read_bytes()
    raw=gzip.decompress(raw) if raw[:2]==b"\x1f\x8b" else raw
    lines=raw.decode().splitlines()
    key_rows=[x[2:].split(",",1) for x in lines if x.startswith("# ") and x[2:3].isdigit()]
    keys=tuple((int(kind),name) for kind,name in key_rows)
    observations={}
    for row in csv.DictReader(x.removeprefix("#") for x in lines if not x.startswith("# ")):
        key=(int(row["date"]),int(row["sample"])+1,keys[int(row["key"])])
        if key in observations:raise ValueError("duplicate external fixing receipt observation")
        observations[key]=float(row["value"])
    currencies=tuple(built.discount_curves)
    curves={**{("DiscountCurve",ccy):curve.dayCounter() for ccy,curve in built.discount_curves.items()},
            **{("IndexCurve",idx):curve.dayCounter() for idx,curve in built.forwarding_curves.items()}}
    # Native ScenarioSimMarket fixes the relative time knots using the
    # original date and *curve* clock; the coupon's index accrual is separate.
    times={key:np.array([0.]+[dc.yearFraction(q_asof,q_asof+t) for t in tenors])
           for key,dc in curves.items()}
    flows=compile_cashflow_specs(source,index_overrides=snapshot.index_overrides)
    registry=IndexConventionRegistry(snapshot.index_overrides)
    coupon_periods={}
    trade_map={trade.trade_id:trade for trade in source.portfolio}
    for flow in flows:
        if flow.index is None:continue
        index=registry.make(flow.index)
        leg=trade_map[flow.trade_id].legs[flow.leg_no]
        days=leg.fixing_days if leg.fixing_days_explicit else index.fixingDays()
        value,end,accrual=ql_ibor_coupon_projection_period(index,
            ql.Date.from_date(flow.fixing_date),ql.Date.from_date(flow.accrual_end),
            fixing_days=days,at_par=source.use_at_par_coupons_trades)
        coupon_periods[flow.trade_id,flow.leg_no,flow.cashflow_no]=(value.to_date(),end.to_date(),accrual)
    trade_ids=tuple(t.trade_id for t in source.portfolio)
    trade_axis={tid:i for i,tid in enumerate(trade_ids)}
    marks=np.zeros((len(trade_ids),len(paths),len(dates)))
    settlements={(ccy,d):resolve_fx_value_date(d,snapshot.fx_spot_conventions[(ccy,"CAD")])
                 for ccy in currencies if ccy!="CAD" for d in dates}
    for date_i,d in enumerate(dates):
        qday=ql.Date.from_date(d)
        for path_i,path in enumerate(paths):
            row=path_grid[d,path]; i=date_i+1
            node_logs={key:np.log([1.]+[float(row[f"{key[0]}/{key[1]}/{j}"])
                        for j in range(len(tenors))]) for key in curves}
            def discount(kind,name,payment):
                key=(kind,name)
                horizon=curves[key].yearFraction(qday,ql.Date.from_date(payment))
                if not 0 <= horizon <= times[key][-1]:
                    raise ValueError("external replay query outside exported curve axis")
                return exp(float(np.interp(horizon,times[key],node_logs[key])))
            # ORE's market quotes are spot-settlement dated, not same-day.
            spots={"CAD":1.}
            for ccy in currencies:
                if ccy=="CAD":continue
                s=settlements[ccy,d]
                spots[ccy]=(observations[i,path,(1,ccy)]*
                            discount("DiscountCurve","CAD",s)/discount("DiscountCurve",ccy,s))
            numeraire=observations[i,path,(2,"")]
            for flow in flows:
                if flow.pay_date<=d:continue
                rate=flow.fixed_rate
                if rate is None:
                    if flow.fixing_date<d:
                        # ORE FixingManager assigns observations in the
                        # interval [prior grid,current grid) to the forecast
                        # at the next grid point. Not a native exact-event policy.
                        fixing_row=bisect_right(dates,flow.fixing_date)+1
                        rate=observations[fixing_row,path,(0,flow.index)]
                    else:
                        value,end,accrual=coupon_periods[flow.trade_id,flow.leg_no,flow.cashflow_no]
                        rate=(discount("IndexCurve",flow.index,value)/
                              discount("IndexCurve",flow.index,end)-1)/accrual
                    rate+=flow.spread
                amount=(-1 if flow.payer else 1)*flow.notional*flow.accrual*rate
                marks[trade_axis[flow.trade_id],path_i,date_i]+=(
                    amount*discount("DiscountCurve",flow.currency,flow.pay_date)*spots[flow.currency]/numeraire)
            for trade in source.portfolio:
                if not isinstance(trade,FXForward):continue
                end=source.fx_settlement_dates[trade.trade_id]
                if end>d:
                    marks[trade_axis[trade.trade_id],path_i,date_i]=(
                       trade.bought_amount*discount("DiscountCurve",trade.bought_currency,end)*spots[trade.bought_currency]
                       -trade.sold_amount*discount("DiscountCurve",trade.sold_currency,end)*spots[trade.sold_currency])/numeraire
    marks.setflags(write=False)
    hashes=tuple((str(p.relative_to(case/"Input")),sha256(p.read_bytes()).hexdigest())
                 for p in sorted((case/"Input").rglob("*")) if p.is_file())
    source_digest=sha256(repr(hashes).encode()).hexdigest()
    return ExternalMarketReplay(dates,paths,trade_ids,marks,source_digest,
        sha256(market_dump.read_bytes()).hexdigest(),sha256(fixing_dump.read_bytes()).hexdigest())
