"""Computed ordinary reports for the pinned original MinimalSetup input.

This is a diagnostic report bundle. The ordinary ore.xml CLI remains closed
because its simulation and XVA analytics are not native-equivalent.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.minimal_setup_diagnostic import (
    MinimalSetupMarketModelDiagnostic, run_minimal_setup_market_model_diagnostic)
from ingot.reports.ore_csv import _maturity_time
from ingot.reports.ore_curves_request import CurvesRequest, _grid, _selected_columns
from ingot.reports.schema import NA, csv_report, format_number


_ORE_SHA="5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a"
_CURVE_ROLES=(
    ("discount","EUR","Yield/EUR/EUR1D"),
    ("discount","GBP","Yield/GBP/GBP1D"),
    ("yield","BANK_EUR_BORROW","Yield/EUR/EUR1D"),
    ("yield","BANK_EUR_LEND","Yield/EUR/EUR1D"),
    ("index","EUR-EONIA","Yield/EUR/EUR1D"),
    ("index","EUR-EURIBOR-6M","Yield/EUR/EUR6M"),
    ("index","GBP-LIBOR-3M","Yield/GBP/GBP6M"),
    ("index","GBP-LIBOR-6M","Yield/GBP/GBP6M"),
    ("index","GBP-SONIA","Yield/GBP/GBP1D"),
    ("credit","BANK","Default/EUR/BANK_SR_EUR"),
    ("credit","CPTY_A","Default/EUR/CPTY_A_SR_EUR"),
    ("credit","CPTY_B","Default/EUR/CPTY_A_SR_EUR"),
)
_NPV_COLUMNS=("TradeId","TradeType","Maturity","MaturityTime","NPV",
              "NpvCurrency","NPV(Base)","BaseCurrency","Notional",
              "NotionalCurrency","Notional(Base)","NettingSet","CounterParty")
_FLOW_COLUMNS=("TradeId","Type","CashflowNo","LegNo","PayDate","FlowType",
    "Amount","Currency","Coupon","Accrual","AccrualStartDate","AccrualEndDate",
    "AccruedAmount","fixingDate","fixingValue","Notional","DiscountFactor",
    "PresentValue","FXRate(Local-Base)","PresentValue(Base)","BaseCurrency",
    "FloorStrike","CapStrike","FloorVolatility","CapVolatility",
    "EffectiveFloorVolatility","EffectiveCapVolatility")


@dataclass(frozen=True,slots=True)
class MinimalSetupReportBundle:
    reports: Mapping[str,str]
    source_digest: str
    requested_analytics: tuple[str,...]
    report_analytics: tuple[str,...]
    diagnostic_analytics: tuple[str,...]
    blocked_analytics: tuple[tuple[str,str],...]
    unavailable_report_details: tuple[tuple[str,str],...]
    scope: str = "original MinimalSetup deterministic reports only; simulation/XVA diagnostic, no native parity"

    def __post_init__(self):
        if (set(self.reports)!={"npv.csv","flows.csv","curves.csv"}
                or self.report_analytics!=("npv","cashflow","curves")
                or set(self.report_analytics+self.diagnostic_analytics+tuple(
                    key for key,_ in self.blocked_analytics))!=set(self.requested_analytics)
                or len(self.source_digest)!=64):
            raise ValueError("MinimalSetup report bundle has incomplete analytic manifest")
        object.__setattr__(self,"reports",MappingProxyType(dict(self.reports)))


def _analytic_contract(ore_xml: bytes) -> tuple[tuple[str,...],dict[str,dict[str,str]]]:
    if sha256(ore_xml).hexdigest()!=_ORE_SHA:
        raise UnsupportedInputError("unchanged original MinimalSetup ore.xml required")
    root=ET.fromstring(ore_xml)
    expected=("npv","cashflow","curves","simulation","xva")
    selected=[]
    params={}
    for item in root.findall("./Analytics/Analytic"):
        kind=item.get("type","")
        values={}
        for child in item.findall("Parameter"):
            key=child.get("name","")
            if not key or key in values:
                raise UnsupportedInputError("duplicate or empty MinimalSetup analytic parameter")
            values[key]=(child.text or "").strip()
        if values.get("active","N")=="Y":
            if kind in params:
                raise UnsupportedInputError("duplicate active MinimalSetup analytic")
            selected.append(kind)
            params[kind]=values
    if tuple(selected)!=expected:
        raise UnsupportedInputError("MinimalSetup requested analytic set differs")
    for kind,filename in (("npv","npv.csv"),("cashflow","flows.csv"),
                          ("curves","curves.csv")):
        if params[kind].get("outputFileName")!=filename:
            raise UnsupportedInputError("MinimalSetup report destination differs")
    if params["npv"].get("baseCurrency")!="EUR":
        raise UnsupportedInputError("MinimalSetup NPV base currency differs")
    return expected,params


def _render_npv(market: MinimalSetupMarketModelDiagnostic) -> str:
    contract=market.portfolio_t0
    if contract.trade_id!="Swap_20y" or contract.currency!="EUR":
        raise UnsupportedInputError("source MinimalSetup swap identity differs")
    maturity=max(row.payment_date for row in contract.rows)
    row=(contract.trade_id,"Swap",maturity.isoformat(),
         f"{_maturity_time(contract.asof,maturity):.6f}",f"{contract.npv:.6f}",
         "EUR",f"{contract.npv:.6f}","EUR","10000000.00","EUR",
         "10000000.00","CPTY_A","CPTY_A")
    return csv_report(_NPV_COLUMNS,[row])


def _render_flows(market: MinimalSetupMarketModelDiagnostic) -> str:
    result=[]
    contract=market.portfolio_t0
    if len(contract.rows)!=60 or any(row.accrual_start<=contract.asof for row in contract.rows):
        raise UnsupportedInputError("MinimalSetup source flows differ or need accrued-amount handling")
    for row in contract.rows:
        result.append((row.trade_id,"Swap",str(row.cashflow_no),str(row.leg_no),
            row.payment_date.isoformat(),"InterestProjected" if row.fixing_date else "Interest",
            f"{row.signed_amount:.4f}","EUR",f"{row.rate:.10f}",f"{row.accrual:.10f}",
            row.accrual_start.isoformat(),row.accrual_end.isoformat(),"0.0000",
            row.fixing_date.isoformat() if row.fixing_date else NA,
            f"{row.index_fixing:.10f}" if row.index_fixing is not None else NA,
            "10000000.0000",f"{row.discount_factor:.10f}",
            f"{row.present_value:.10f}","1.0000000000",
            f"{row.present_value:.10f}","EUR",NA,NA,NA,NA,NA,NA))
    return csv_report(_FLOW_COLUMNS,result)


def _render_curves(market: MinimalSetupMarketModelDiagnostic,
                   market_config_xml: bytes, request: CurvesRequest) -> str:
    selected=_selected_columns(market_config_xml,request.configuration)
    if selected!=_CURVE_ROLES or request.grid!="240,1M" or request.calendar!="TARGET":
        raise UnsupportedInputError("MinimalSetup curve report selection differs")
    eur=market.eur.closure.market
    curves={
        "EUR":eur.discount_curves["EUR"],
        "GBP":market.gbp.gbp1d,
        "BANK_EUR_BORROW":market.credit.funding_borrow,
        "BANK_EUR_LEND":market.credit.funding_lend,
        "EUR-EONIA":eur.forwarding_curves["EUR-EONIA"],
        "EUR-EURIBOR-6M":eur.forwarding_curves["EUR-EURIBOR-6M"],
        "GBP-LIBOR-3M":market.gbp.gbp6m,
        "GBP-LIBOR-6M":market.gbp.gbp6m,
        "GBP-SONIA":market.gbp.gbp1d,
        "BANK":market.credit.bank,
        "CPTY_A":market.credit.cpty_a,
        "CPTY_B":market.credit.cpty_b,
    }
    rows=[]
    for position,(_,day) in enumerate(_grid(market.asof,request),start=1):
        years,months=divmod(position,12)
        tenor=(f"{years}Y" if years else "")+(f"{months}M" if months else "")
        qday=ql.Date(day.day,day.month,day.year)
        values=[]
        for role,name,_ in selected:
            curve=curves[name]
            value=(float(curve.survivalProbability(qday,True)) if role=="credit"
                   else float(curve.discount(qday,True)))
            if not 0<value<=1.00000001:
                raise UnsupportedInputError(f"MinimalSetup curve {name} invalid on {day}")
            values.append(format_number(value,15))
        rows.append((tenor,day.isoformat(),*values))
    return csv_report(("Tenor","Date",*(name for _,name,_ in selected)),rows)


def render_original_minimal_setup_reports(native_input: Path,
                                          pinned_input: Path) -> MinimalSetupReportBundle:
    """Render three computed reports and record the active analytic boundary."""
    native,pinned=Path(native_input),Path(pinned_input)
    source=(native/"ore.xml").read_bytes()
    requested,params=_analytic_contract(source)
    market=run_minimal_setup_market_model_diagnostic(native,pinned)
    market_config=(native/"todaysmarket.xml").read_bytes()
    if sha256(market_config).hexdigest()!=dict(market.eur.closure.source_hashes)["todaysmarket.xml"]:
        raise UnsupportedInputError("curve report market selection differs from source closure")
    request=CurvesRequest.from_parameters(params["curves"])
    if request.configuration!="default":
        raise UnsupportedInputError("MinimalSetup curve report configuration differs")
    reports={"npv.csv":_render_npv(market),
             "flows.csv":_render_flows(market),
             "curves.csv":_render_curves(market,market_config,request)}
    return MinimalSetupReportBundle(reports,market.source_market_sha256,
        requested,("npv","cashflow","curves"),(),
        (("simulation","original joint EUR/GBP/FX model and cube are not native-equivalent"),
         ("xva","source pathwise marks, closeout and native CVA gate remain open")),
        (("curves:today_market_calibration",
          "ORE defaults this auxiliary calibration report on; it is not rendered by this bundle"),))
