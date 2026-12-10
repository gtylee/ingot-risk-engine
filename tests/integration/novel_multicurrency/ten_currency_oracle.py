"""Typed exact-event counterpart to the ten-currency raw ORE source fixture."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from examples.ten_currency_fixed_linear_source import CCP, CREDIT

def typed_source_request(case: Path):
    """Read exact pricing scope from the raw source; independent exact event grid."""
    from dataclasses import replace
    from datetime import date
    import numpy as np
    import QuantLib as ql
    from ingot import (
        DatedCurve, FXForward, MarketConfiguration, MarketInputs, ModelConfiguration,
        NativeScenarioConfiguration, NativeCreditConfiguration, Portfolio, ValuationSettings,
    )
    from ingot.adapters.ore_input import read_request
    from ingot.adapters.ore_market_snapshot import load_market_snapshot
    from ingot.adapters.ore_market_build import build_source_bound_market
    from ingot.conventions.registry import IndexConventionRegistry
    from ingot.credit.curves import HazardRateNodes
    from ingot.domain.native_analytics import NativeNettingCredit
    from ingot.market.fx_spot import FxSpotQuote
    from ingot.native_cross_currency import CrossCurrencyLgmRequest
    from ingot.simulation.cross_asset_lgm import FxLgmFactor
    from ingot.simulation.lgm import LGMParams
    source=read_request(case/"Input/ore.xml",analytic_scope=frozenset({"npv"}))
    snapshot=load_market_snapshot(source)
    market=build_source_bound_market(source,snapshot)
    asof=source.context.asof
    curves={}
    for ccy,curve in market.discount_curves.items():
        cid=snapshot.currency_discount_curves[ccy]
        curves[cid]=DatedCurve(cid,ccy,tuple((d.to_date(),df) for d,df in curve.nodes()),
            day_count=curve.dayCounter().name(),extrapolate=curve.allowsExtrapolation(),provenance="independently bootstrapped source nodes")
    for idx,curve in market.forwarding_curves.items():
        cid=snapshot.index_forward_curves[idx]
        curves[cid]=DatedCurve(cid,idx[:3],tuple((d.to_date(),df) for d,df in curve.nodes()),
            day_count=curve.dayCounter().name(),extrapolate=curve.allowsExtrapolation(),provenance="independently bootstrapped source nodes")
    registry=IndexConventionRegistry(snapshot.index_overrides)
    inputs=MarketInputs(asof,tuple(curves.values()),snapshot.fixings,"ten-currency raw ORE selected source",
                        index_conventions=registry,index_convention_identity=registry.binding_identity)
    config=MarketConfiguration("default",snapshot.currency_discount_curves,snapshot.index_forward_curves)
    sim=ET.parse(case/"Input/simulation.xml").getroot()
    params=sim.find("Parameters")
    cam=sim.find("CrossAssetModel")
    currencies=tuple(node.text for node in cam.findall("Currencies/Currency"))
    lgms={node.get("ccy"):node for node in cam.findall("InterestRateModels/LGM")}
    rates={ccy:LGMParams.constant(alpha=float(lgms[ccy].findtext("Volatility/InitialValue")),
               kappa=float(lgms[ccy].findtext("Reversion/InitialValue")),
               model_reference_date=asof,model_day_counter=curves[config.discount_curves[ccy]].day_count,
               provenance="manual-frozen-ORE-alpha-kappa-source") for ccy in currencies}
    fx_models={node.get("foreignCcy"):node for node in cam.findall("ForeignExchangeModels/CrossCcyLGM")}
    fx=tuple(FxLgmFactor(ccy,"CAD",(),(float(fx_models[ccy].findtext("Sigma/InitialValue")),))
        for ccy in currencies[1:])
    names=[f"IR:{ccy}" for ccy in currencies]+[f"FX:{ccy}CAD" for ccy in currencies[1:]]
    corr=np.eye(len(names))
    for node in cam.findall("InstantaneousCorrelations/Correlation"):
        i,j=names.index(node.get("factor1")),names.index(node.get("factor2"))
        corr[i,j]=corr[j,i]=float(node.text)
    model=ModelConfiguration(rates,config.discount_curves,currencies,fx,tuple(map(tuple,corr)),"CAD","ACT/ACT")
    spots=tuple(FxSpotQuote(ccy,"CAD",market.fx_spots_asof[(ccy,"CAD")],
        "same raw FX spot, source settlement-normalised",asof) for ccy in currencies[1:])
    trades=tuple(replace(t,maturity=source.fx_settlement_dates[t.trade_id]) if isinstance(t,FXForward) else t
                 for t in source.portfolio)
    def hazard(name):
        return HazardRateNodes(name,asof,"A365",(asof,), (CREDIT[name],),"flat_hazard","source constant hazard")
    credit=NativeCreditConfiguration(tuple(NativeNettingCredit(
        netting_set=cp,counterparty=cp,counterparty_curve=hazard(cp),own_curve=hazard("BANK"),
        counterparty_recovery=.4,own_recovery=.4) for cp in CCP))
    calendar=ql.WeekendsOnly()
    dates=(asof,)+tuple(calendar.advance(ql.Date.from_date(asof),3*i,ql.Months,ql.Following).to_date()
                         for i in range(1,11))
    return CrossCurrencyLgmRequest(source.context,Portfolio(trades),inputs,config,model,
        NativeScenarioConfiguration(dates,int(params.findtext("Samples")),int(params.findtext("Seed"))),
        credit,spots,ValuationSettings(today_fixing="historical",
                use_at_par_coupons_curves=source.use_at_par_coupons_curves,
                use_at_par_coupons_trades=source.use_at_par_coupons_trades))
