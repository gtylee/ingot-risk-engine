"""Resolve selected raw simple CDS contracts and HazardRate credit curves."""
from __future__ import annotations

from datetime import date
from dataclasses import dataclass
from hashlib import sha256
from math import log
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_xml import bind_sensitivity_switches
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.curvebuilding_credit import _default_nodes, _cds_calendar, _hazard_series
from ingot.adapters.market_inputs.credit_quote_index import CreditQuoteIndex
from ingot.credit.term_structures import build_hazard_rate_curve
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.products.cds import CdsTerms
from ingot.market_types import ResolvedMarketRole


def _required(node, path):
    v=(node.findtext(path) or "").strip()
    if not v:raise UnsupportedInputError(f"missing source CDS field {path}")
    return v


def _bool(text):
    raw=text.strip().casefold()
    if raw not in {"true","false","y","n","1","0"}:
        raise UnsupportedInputError("invalid source boolean")
    return raw in {"true","y","1"}


def _date(text):
    if not text:return None
    value=text.strip()
    return date.fromisoformat(value if "-" in value else f"{value[:4]}-{value[4:6]}-{value[6:]}")


def _fields(node, allowed):
    if node is None:
        raise UnsupportedInputError("source CDS contract is missing a required section")
    fields=[child.tag for child in node]
    if len(fields)!=len(set(fields)) or set(fields)-set(allowed):
        raise UnsupportedInputError(f"unsupported or duplicate source {node.tag} fields")


def _params(node):
    if node is None:
        raise UnsupportedInputError("source CDS contract is missing a parameter section")
    nodes=node.findall("./Parameter")
    result={item.get("name"):(item.text or "").strip() for item in nodes}
    if len(result)!=len(nodes):raise UnsupportedInputError("duplicate source parameters")
    return bind_sensitivity_switches(node, result)


def _source_contract(trade, engine):
    kind=_required(trade,"TradeType")
    index=kind=="IndexCreditDefaultSwap"
    data=trade.find(f"./{kind}Data")
    if data is None:raise UnsupportedInputError("missing credit swap contract")
    _fields(data,{"IssuerId","CreditCurveId","SettlesAccrual","PaysAtDefaultTime","ProtectionStart",
                  "UpfrontDate","UpfrontFee","TradeDate","CashSettlementDays","RebatesAccrual","LegData","BasketData"})
    if engine.findtext("Model")!="DiscountedCashflows" or engine.findtext("Engine")!=(
            "MidPointIndexCdsEngine" if index else "MidPointCdsEngine"):
        raise UnsupportedInputError("source credit swap requires midpoint discounted cashflow engine")
    params=_params(engine.find("EngineParameters"))
    if index and params.get("Curve")!="Underlying":
        raise UnsupportedInputError("index CDS requires source Underlying curve decomposition")
    if set(params)-{"Curve","SensitivityTemplate"}:
        raise UnsupportedInputError("unsupported CDS engine parameters")
    leg=data.find("LegData")
    _fields(leg,{"LegType","Payer","Currency","Notionals","DayCounter","PaymentConvention",
                 "FixedLegData","ScheduleData"})
    if _required(leg,"LegType")!="Fixed":
        raise UnsupportedInputError("source CDS requires a fixed coupon leg")
    currency=_required(leg,"Currency")
    _fields(leg.find("Notionals"),{"Notional"})
    _fields(leg.find("FixedLegData"),{"Rates"})
    _fields(leg.find("FixedLegData/Rates"),{"Rate"})
    if (len(leg.findall("Notionals/Notional"))!=1 or len(leg.findall("FixedLegData/Rates/Rate"))!=1
            or leg.find("Notionals/Notional").attrib or leg.find("FixedLegData/Rates/Rate").attrib):
        raise UnsupportedInputError("source CDS requires constant notional and premium")
    notional=float(_required(leg,"Notionals/Notional"))
    if index:
        components=[]
        basket=data.find("BasketData")
        if basket is None or any(item.tag!="Name" for item in basket):
            raise UnsupportedInputError("source index CDS requires explicit constituent basket")
        for item in basket:
            _fields(item,{"IssuerId","Qualifier","CreditCurveId","Notional","Currency"})
            if _required(item,"Currency")!=currency:
                raise UnsupportedInputError("cross-currency CDS basket constituents are unsupported")
            components.append((_required(item,"CreditCurveId"),float(_required(item,"Notional"))))
    else:
        if data.find("BasketData") is not None:raise UnsupportedInputError("single-name CDS has unexpected basket")
        components=[(_required(data,"CreditCurveId"),notional)]
    schedule=leg.find("ScheduleData")
    if schedule is None or len(schedule)!=1 or schedule[0].tag!="Rules":
        raise UnsupportedInputError("source CDS requires single schedule rules")
    rule=schedule[0]
    _fields(rule,{"StartDate","EndDate","Tenor","Calendar","Convention","TermConvention","Rule","EndOfMonth","FirstDate","LastDate"})
    if (_required(rule,"Rule")!="CDS2015" or any((rule.findtext(i) or "").strip() for i in ("FirstDate","LastDate"))
            or _bool(rule.findtext("EndOfMonth") or "false")):
        raise UnsupportedInputError("source CDS supports regular CDS2015 schedule only")
    return CdsTerms(trade.get("id", ""),currency,_date(_required(rule,"StartDate")),
        _date(_required(rule,"EndDate")),_required(rule,"Tenor"),_required(rule,"Calendar"),
        _required(rule,"Convention"),_required(rule,"TermConvention"),_required(leg,"PaymentConvention"),
        _required(leg,"DayCounter"),_bool(_required(leg,"Payer")),float(_required(leg,"FixedLegData/Rates/Rate")),
        float(data.findtext("UpfrontFee")) if data.findtext("UpfrontFee") else None,
        _date(_required(data,"ProtectionStart")),_date(data.findtext("UpfrontDate")),
        _date(data.findtext("TradeDate")),_bool(data.findtext("RebatesAccrual") or "true"),
        _bool(_required(data,"SettlesAccrual")),_bool(_required(data,"PaysAtDefaultTime")),
        int(data.findtext("CashSettlementDays") or "3"),tuple(components)),params.get("SensitivityTemplate","")


@dataclass(frozen=True, slots=True)
class CreditRiskSource:
    asof: date
    base_currency: str
    paths: Mapping[str,Path]
    role: ResolvedMarketRole
    contracts: tuple[tuple[CdsTerms,str], ...]
    sensitivity_parameters: Mapping[str,str]
    source_sha256: tuple[tuple[str,str],...]

    def assert_unchanged(self):
        if self.source_sha256!=tuple(sorted((key,sha256(path.read_bytes()).hexdigest()) for key,path in self.paths.items())):
            raise UnsupportedInputError("credit risk source changed during calculation")


def read_credit_risk_source(entrypoint: Path, *, require_contracts: bool = True,
                            allow_separate_sensitivity_engine: bool = False):
    source=Path(entrypoint).resolve();root=ET.parse(source).getroot()
    if root.tag!="ORE":raise UnsupportedInputError("ORE entrypoint required")
    setup=_params(root.find("Setup"));asof=_date(setup["asofDate"])
    base=_params(root.find("Analytics/Analytic[@type='npv']"))["baseCurrency"]
    sensi=_params(root.find("Analytics/Analytic[@type='sensitivity']"))
    if sensi.get("active")!="Y":raise UnsupportedInputError("source credit risk requires active sensitivity")
    case=source.parent.parent;folder=(case/setup["inputPath"]).resolve()
    paths={key:(folder/setup[key]).resolve() for key in ("marketDataFile","curveConfigFile","conventionsFile",
                        "fixingDataFile","portfolioFile","marketConfigFile","pricingEnginesFile")}
    paths.update(entrypoint=source,sensitivityFile=(folder/sensi["sensitivityConfigFile"]).resolve(),
                 simulationFile=(folder/sensi["marketConfigFile"]).resolve())
    sensitivity_engine_name = sensi.get("pricingEnginesFile", setup["pricingEnginesFile"])
    if sensitivity_engine_name != setup["pricingEnginesFile"]:
        if require_contracts or not allow_separate_sensitivity_engine:
            raise UnsupportedInputError("credit risk sensitivity engine differs from ordinary pricing")
        sensitivity_engine_path = (folder / sensitivity_engine_name).resolve()
        if not sensitivity_engine_path.is_file():
            raise UnsupportedInputError("selected sensitivity pricing-engine source is unavailable")
        # Configured inventory records selected source provenance only; the
        # ordinary pricing engine remains the sole contract-pricing source.
        paths["sensitivityPricingEnginesFile"] = sensitivity_engine_path
    role=resolve_market_roles(root,paths["marketConfigFile"])["pricing"]
    roles=resolve_market_roles(root,paths["marketConfigFile"])
    if roles["sensitivity"].objects!=role.objects:
        raise UnsupportedInputError("sensitivity credit market role differs from ordinary pricing")
    engines=ET.parse(paths["pricingEnginesFile"]).getroot()
    portfolio=ET.parse(paths["portfolioFile"]).getroot()
    selected=[]
    if require_contracts:
        for trade in portfolio.findall("Trade"):
            kind=trade.findtext("TradeType")
            if kind not in ("CreditDefaultSwap","IndexCreditDefaultSwap"):continue
            matches=engines.findall(f"./Product[@type='{kind}']")
            if len(matches)!=1:raise UnsupportedInputError("source CDS pricing engine not unique")
            terms,template=_source_contract(trade,matches[0])
            if terms.currency!=base:
                raise UnsupportedInputError("credit risk currently requires reporting-currency CDS")
            selected.append((terms,template))
    if ((require_contracts and not selected)
            or len({t.trade_id for t,_ in selected})!=len(selected)):
        raise UnsupportedInputError("source CDS contracts missing or duplicated")
    hashes=tuple(sorted((key,sha256(path.read_bytes()).hexdigest()) for key,path in paths.items()))
    return CreditRiskSource(asof,base,paths,role,tuple(selected),sensi,hashes)


def credit_curve_from_averages(asof, dates, counter, averages):
    """Log-linear survival via interval backward-flat hazards, exact at nodes."""
    times=[counter.yearFraction(ql.Date.from_date(asof),d) for d in dates]
    cumulative=[0.,*(t*h for t,h in zip(times[1:],averages,strict=True))]
    rates=[(r-l)/(t-s) for l,r,s,t in zip(cumulative,cumulative[1:],times,times[1:])]
    # Hazard risk shifts may create a negative local interval, which ORE's
    # ordinary log-linear survival interpolation permits. Node survival still
    # remains positive, and pricing rejects nonfinite numerics.
    return build_hazard_rate_curve(asof,tuple(d.to_date() for d in dates),(rates[0],*rates),
                                   counter,extrapolate=True)


def build_source_hazard(source: CreditRiskSource,name):
    mapping=source.role.objects["DefaultCurves"].values
    reference=mapping.get(name,"");parts=reference.split("/")
    if len(parts)!=3 or parts[0]!="Default":
        raise UnsupportedInputError("credit curve must have selected source Default reference")
    raw=source.paths["curveConfigFile"].read_bytes()
    config=_default_nodes(raw).get(parts[-1])
    if config is None or config.findtext("Type")!="HazardRate":
        raise UnsupportedInputError("credit risk currently requires configured HazardRate curve")
    convention=source.paths["conventionsFile"].read_bytes()
    market=source.paths["marketDataFile"].read_bytes()
    dc=day_counter(_required(config,"DayCounter"));anchor=ql.Date.from_date(source.asof)
    calendar=_cds_calendar(convention,_required(config,"Conventions"))
    quote_keys=[(q.text or "").strip() for q in config.findall("Quotes/Quote")]
    if not quote_keys or any(not q for q in quote_keys):
        raise UnsupportedInputError("source HazardRate quotes must be explicit")
    dates=tuple(sorted({anchor,*[calendar.advance(anchor,ql.Period(q.rsplit("/",1)[-1]),ql.Following)
                                for q in quote_keys]}))
    grid=tuple((d.ISO(),d.to_date()) for d in dates)
    recovery_key=_required(config,"RecoveryRate")
    quotes=CreditQuoteIndex(market,set(quote_keys)|{recovery_key},source.asof)
    survival,_=_hazard_series(config,currency=parts[1],curve_id=parts[-1],conventions=convention,
                               market_quotes=quotes,asof=source.asof,grid=grid)
    if len(dates)<2 or any(s<=0. for s in survival):
        raise UnsupportedInputError("source HazardRate needs positive survival beyond asof")
    avg=[-log(s)/dc.yearFraction(anchor,d) for s,d in zip(survival[1:],dates[1:],strict=True)]
    recovery=quotes.read({recovery_key})[recovery_key]
    curve=credit_curve_from_averages(source.asof,dates,dc,avg)
    if (config.findtext("Extrapolation") or "true").casefold()=="false":
        curve.disableExtrapolation()
    return curve,recovery
