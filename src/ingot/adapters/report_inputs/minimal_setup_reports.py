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

from ingot.errors import UnsupportedInputError
from ingot.adapters.scenario_inputs.minimal_setup_diagnostic import (
    MinimalSetupMarketModelDiagnostic, run_minimal_setup_market_model_diagnostic)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.minimal_setup_market import (
    MinimalSetupEurClosure, MinimalSetupGbpFxClosure, MinimalSetupRunMarketContext,
    build_minimal_setup_eur_closure, build_minimal_setup_gbp_fx_closure)
from ingot.adapters.market_inputs.minimal_setup_credit import (
    MinimalSetupCreditFundingClosure, build_minimal_setup_credit_funding_closure)
from ingot.adapters.product_inputs.minimal_setup_portfolio import (
    MinimalSetupPortfolioDiagnostic, value_original_minimal_setup_portfolio)
from ingot.reports.ore_csv_schema import NA, _maturity_time
from ingot.ore_definitions.curves import CurvesRequest, _grid, _selected_columns
from ingot.reports.curves import CurveReportColumn, CurveReportValues
from ingot.reports.minimal_setup import (
    render_minimal_setup_curves, render_minimal_setup_flows, render_minimal_setup_npv,
)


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


@dataclass(frozen=True, slots=True)
class _DeterministicMarketView:
    asof: date
    eur: MinimalSetupEurClosure
    gbp: MinimalSetupGbpFxClosure
    credit: MinimalSetupCreditFundingClosure
    portfolio_t0: MinimalSetupPortfolioDiagnostic
    source_market_sha256: str


def _deterministic_market_view(
    native: Path | MinimalSetupRequest,
    pinned: Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> _DeterministicMarketView:
    """Build only the source curves and trade marks used by active reports."""
    if isinstance(native, MinimalSetupRequest):
        if pinned is not None:
            raise ValueError("a resolved MinimalSetup request is a complete source contract")
        if market_context is not None:
            market_context.validate(native)
            pricing = market_context.role("pricing")
            eur, gbp = pricing.eur, pricing.gbp_fx
        else:
            eur = build_minimal_setup_eur_closure(native)
            gbp = build_minimal_setup_gbp_fx_closure(native)
        credit = build_minimal_setup_credit_funding_closure(
            native, market_context=market_context)
        portfolio = value_original_minimal_setup_portfolio(
            native, eur_closure=eur, gbp_fx_closure=gbp)
    else:
        if pinned is None:
            raise ValueError("deterministic report path inputs require both source roots")
        native, pinned = Path(native), Path(pinned)
        eur=build_minimal_setup_eur_closure(native)
        gbp=build_minimal_setup_gbp_fx_closure(pinned)
        credit=build_minimal_setup_credit_funding_closure(pinned)
        portfolio=value_original_minimal_setup_portfolio(
            native, pinned, eur_closure=eur, gbp_fx_closure=gbp)
    shared=("curveconfig.xml","conventions.xml","todaysmarket.xml",
            "market_20160205_flat.txt")
    sources=(dict(eur.source_hashes),dict(gbp.source_hashes),
             dict(credit.source_hashes),dict(portfolio.eur_source_hashes),
             dict(portfolio.gbp_fx_source_hashes))
    if (any(len({source[name] for source in sources}) != 1 for name in shared)
            or eur.snapshot.asof != gbp.asof
            or gbp.asof != credit.asof or credit.asof != portfolio.asof):
        raise UnsupportedInputError("MinimalSetup deterministic market source roles differ")
    digest=sha256(repr(tuple((name,sources[0][name]) for name in shared)).encode()).hexdigest()
    return _DeterministicMarketView(eur.snapshot.asof,eur,gbp,credit,portfolio,digest)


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
    root=ET.fromstring(ore_xml)
    selected=[]
    params={}
    for item in root.findall("./Analytics/Analytic"):
        kind=item.get("type","")
        values={}
        for child in item.findall("Parameter"):
            key=child.get("name","")
            if not key or key in values or list(child):
                raise UnsupportedInputError("duplicate, empty, or nested MinimalSetup analytic parameter")
            values[key]=(child.text or "").strip()
        if values.get("active","N")=="Y":
            if kind in params:
                raise UnsupportedInputError("duplicate active MinimalSetup analytic")
            selected.append(kind)
            params[kind]=values
    deterministic=("npv","cashflow","curves")
    if (not set(deterministic).issubset(params)
            or tuple(kind for kind in selected if kind in deterministic)!=deterministic
            or set(selected) not in (set(deterministic), {*deterministic,"simulation","xva"})
            or (("simulation" in params) != ("xva" in params))):
        raise UnsupportedInputError("MinimalSetup active analytics are outside the supported profile")
    for kind in deterministic:
        filename=params[kind].get("outputFileName","")
        if not filename or Path(filename).name!=filename:
            raise UnsupportedInputError(f"{kind} outputFileName must be a plain filename")
    if params["npv"].get("baseCurrency")!="EUR":
        raise UnsupportedInputError("MinimalSetup NPV base currency differs")
    return tuple(selected),params


def _npv_row(market: MinimalSetupMarketModelDiagnostic) -> tuple[str, ...]:
    contract=market.portfolio_t0
    if contract.trade_id!="Swap_20y" or contract.currency!="EUR":
        raise UnsupportedInputError("source MinimalSetup swap identity differs")
    maturity=max(row.payment_date for row in contract.rows)
    row=(contract.trade_id,"Swap",maturity.isoformat(),
         f"{_maturity_time(contract.asof,maturity):.6f}",f"{contract.npv:.6f}",
         "EUR",f"{contract.npv:.6f}","EUR","10000000.00","EUR",
         "10000000.00","CPTY_A","CPTY_A")
    return row


def _flow_rows(market: MinimalSetupMarketModelDiagnostic) -> tuple[tuple[str, ...], ...]:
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
    return tuple(result)


def _curve_report_values(market: MinimalSetupMarketModelDiagnostic,
                         market_config_xml: bytes, request: CurvesRequest) -> CurveReportValues:
    selected=_selected_columns(market_config_xml,request.configuration)
    if selected!=_CURVE_ROLES or request.grid!="240,1M" or request.calendar!="TARGET":
        raise UnsupportedInputError("MinimalSetup curve report selection differs")
    eur_closure=(market.eur.closure if hasattr(market.eur,"closure") else market.eur)
    eur=eur_closure.market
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
    sampled_values={name: [] for _,name,_ in selected}
    grid=[]
    for position,(_,day) in enumerate(_grid(market.asof,request),start=1):
        years,months=divmod(position,12)
        tenor=(f"{years}Y" if years else "")+(f"{months}M" if months else "")
        qday=ql.Date(day.day,day.month,day.year)
        grid.append((tenor,day))
        for role,name,_ in selected:
            curve=curves[name]
            value=(float(curve.survivalProbability(qday,True)) if role=="credit"
                   else float(curve.discount(qday,True)))
            if not 0<value<=1.00000001:
                raise UnsupportedInputError(f"MinimalSetup curve {name} invalid on {day}")
            sampled_values[name].append(value)
    columns=tuple(CurveReportColumn(name,tuple(sampled_values[name]))
                  for _,name,_ in selected)
    return CurveReportValues(tuple(grid),columns)


def render_original_minimal_setup_reports(
    native_input: Path | MinimalSetupRequest,
    pinned_input: Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> MinimalSetupReportBundle:
    """Render three computed reports and record the active analytic boundary."""
    resolved_request = (native_input if isinstance(native_input, MinimalSetupRequest)
                        else None)
    if resolved_request is not None:
        if pinned_input is not None:
            raise ValueError("a resolved MinimalSetup request is a complete source contract")
        native = pinned = None
        source = resolved_request.ore_file.read_bytes()
    else:
        if pinned_input is None:
            raise ValueError("deterministic report path inputs require both source roots")
        native, pinned = Path(native_input), Path(pinned_input)
        source = (native/"ore.xml").read_bytes()
    requested,params=_analytic_contract(source)
    if resolved_request is not None:
        market = _deterministic_market_view(resolved_request, market_context=market_context)
        blocked = (("simulation","original joint EUR/GBP/FX model and cube are not native-equivalent"),
                   ("xva","source pathwise marks, closeout and native CVA gate remain open")) \
            if "simulation" in requested else ()
    elif "simulation" in requested:
        market=run_minimal_setup_market_model_diagnostic(native,pinned)
        blocked=(("simulation","original joint EUR/GBP/FX model and cube are not native-equivalent"),
                 ("xva","source pathwise marks, closeout and native CVA gate remain open"))
    else:
        market=_deterministic_market_view(native,pinned)
        blocked=()
    market_config=(resolved_request.files["todaysmarket.xml"].read_bytes()
                   if resolved_request is not None
                   else (native/"todaysmarket.xml").read_bytes())
    request=CurvesRequest.from_parameters(params["curves"])
    if request.configuration!="default":
        raise UnsupportedInputError("MinimalSetup curve report configuration differs")
    reports={
        "npv.csv":render_minimal_setup_npv(_npv_row(market)),
        "flows.csv":render_minimal_setup_flows(_flow_rows(market)),
        "curves.csv":render_minimal_setup_curves(
            _curve_report_values(market,market_config,request)),
    }
    return MinimalSetupReportBundle(reports,market.source_market_sha256,
        requested,("npv","cashflow","curves"),(),
        blocked,
        (("curves:today_market_calibration",
          "ORE defaults this auxiliary calibration report on; it is not rendered by this bundle"),))
