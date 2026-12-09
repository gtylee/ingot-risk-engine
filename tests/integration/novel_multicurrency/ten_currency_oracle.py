"""Synthetic source-derived ten-currency ORE comparison case.

Raw curve inputs are supplied by the independent ten-currency calibration
fixture. No recorded ORE or INGOT outputs participate in constructing it.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

CURRENCIES = ("CAD", "USD", "EUR", "GBP", "CHF", "JPY", "AUD", "NZD", "SGD", "HKD")
ASOF = "2020-02-10"
START, END = "20200810", "20220810"
CCP = ("CPTY_A", "CPTY_B")
CREDIT = {"CPTY_A": .014, "CPTY_B": .021, "BANK": .009}


def tag(parent, element_name, text=None, **attrs):
    n = ET.SubElement(parent, element_name, **attrs)
    if text is not None:
        n.text = str(text)
    return n


def write(tree, path):
    ET.indent(tree)
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)


def read_map(path):
    root = ET.parse(path).getroot()
    # Select common default configuration's explicit index bindings.
    indexes = {}
    for row in root.findall(".//IndexForwardingCurves/Index"):
        name = row.attrib["name"]
        if name[:3] in CURRENCIES and name.endswith(("3M", "6M")):
            indexes.setdefault(name[:3], name)
    if set(indexes) != set(CURRENCIES):
        raise ValueError(f"Source does not bind one term index for every currency: {indexes}")
    return indexes


def make_simulation(indexes, paths, seed, volatility):
    root = ET.Element("Simulation")
    params = tag(root, "Parameters")
    for k,v in {
        "Discretization":"Exact", "Grid":"10,3M", "Calendar":"WeekendsOnly",
        "Sequence":"SobolBrownianBridge","Scenario":"Simple","Seed":seed,
        "Samples":paths,"Ordering":"Steps","DirectionIntegers":"JoeKuoD7",
    }.items():
        tag(params,k,v)
    model = tag(root, "CrossAssetModel")
    tag(model, "DomesticCcy", "CAD")
    ccys = tag(model, "Currencies")
    for ccy in CURRENCIES:
        tag(ccys, "Currency", ccy)
    tag(model,"BootstrapTolerance","0.0001")
    rates = tag(model, "InterestRateModels")
    for i, ccy in enumerate(CURRENCIES):
        lgm = tag(rates, "LGM", ccy=ccy)
        tag(lgm,"CalibrationType","None")
        vol=tag(lgm,"Volatility")
        tag(vol,"Calibrate","N");tag(vol,"VolatilityType","Hagan");tag(vol,"ParamType","Constant")
        tag(vol,"TimeGrid");tag(vol,"InitialValue",str(.008+.0007*i if volatility else .000000000001))
        mr=tag(lgm,"Reversion")
        tag(mr,"Calibrate","N");tag(mr,"ReversionType","HullWhite");tag(mr,"ParamType","Constant")
        tag(mr,"TimeGrid");tag(mr,"InitialValue",str(.03+.002*i))
        cal=tag(lgm,"CalibrationSwaptions");tag(cal,"Expiries");tag(cal,"Terms");tag(cal,"Strikes")
        tr=tag(lgm,"ParameterTransformation");tag(tr,"ShiftHorizon","0.0");tag(tr,"Scaling","1.0")
    fxs=tag(model,"ForeignExchangeModels")
    for i, ccy in enumerate(CURRENCIES[1:]):
        fx=tag(fxs,"CrossCcyLGM",foreignCcy=ccy)
        tag(fx,"DomesticCcy","CAD");tag(fx,"CalibrationType","None")
        vol=tag(fx,"Sigma");tag(vol,"Calibrate","N");tag(vol,"ParamType","Constant");tag(vol,"TimeGrid")
        tag(vol,"InitialValue",str(.08+.005*i if volatility else .000000000001))
        cal=tag(fx,"CalibrationOptions");tag(cal,"Expiries");tag(cal,"Strikes")
    corr=tag(model,"InstantaneousCorrelations")
    names=[f"IR:{ccy}" for ccy in CURRENCIES]+[f"FX:{ccy}CAD" for ccy in CURRENCIES[1:]]
    load=[-.45+.95*i/(len(names)-1) for i in range(len(names))]
    for i,a in enumerate(names):
        for j,b in enumerate(names[i+1:],i+1):
            tag(corr,"Correlation",load[i]*load[j],factor1=a,factor2=b)
    market=tag(root,"Market")
    tag(market,"BaseCurrency","CAD")
    ccys=tag(market,"Currencies")
    for ccy in CURRENCIES:
        tag(ccys,"Currency",ccy)
    curves=tag(tag(market,"YieldCurves"),"Configuration")
    tag(curves,"Tenors","1M,3M,6M,9M,1Y,18M,2Y,3Y,4Y,5Y,7Y,10Y")
    tag(curves,"Interpolation","LogLinear");tag(curves,"Extrapolation","Y")
    indices=tag(market,"Indices")
    for idx in indexes.values():
        tag(indices,"Index",idx)
    defs=tag(market,"DefaultCurves")
    tag(defs,"Names");tag(defs,"Tenors","6M,1Y,2Y")
    agg=tag(market,"AggregationScenarioDataCurrencies")
    for ccy in CURRENCIES:
        tag(agg,"Currency",ccy)
    inds=tag(market,"AggregationScenarioDataIndices")
    for idx in indexes.values():
        tag(inds,"Index",idx)
    return root


def prepare_case(curves_input: Path, destination: Path, *, paths=64, seed=345, volatility=True):
    """Generate source simulation and book; no reference-output dependency."""
    from .wider_currency_cases import _local_swap, _trade
    from .cases import _set
    destination.mkdir(parents=True,exist_ok=False)
    input_dir=destination/"Input"
    shutil.copytree(curves_input,input_dir)
    tm_path=input_dir/"todaysmarket.xml"
    conf_path=input_dir/"curveconfig.xml"
    indexes=read_map(tm_path)
    raw_market = next((p for p in input_dir.iterdir() if "marketdata" in p.name.lower() and p.is_file()),None)
    if raw_market is None:
        raise ValueError("Missing source marketdata file")
    # Raw source file format, including synthetic CAD-per-unit FX rates.
    quotes = {}
    for row in raw_market.read_text().splitlines():
        parts=row.strip().replace(","," ").split()
        if len(parts)==3 and parts[1].startswith("FX/RATE/"):
            quotes[parts[1]]=float(parts[2])
    spots={"CAD":1.0}
    for ccy in CURRENCIES[1:]:
        direct=f"FX/RATE/{ccy}/CAD"
        inverse=f"FX/RATE/CAD/{ccy}"
        spots[ccy]=quotes[direct] if direct in quotes else 1/quotes[inverse]
    trades=ET.Element("Portfolio")
    for i,ccy in enumerate(CURRENCIES):
        cp=CCP[i%2]
        idx=indexes[ccy]
        tenor=idx.rsplit("-",1)[-1]
        dc="A365" if ccy in {"CAD","GBP","AUD","NZD","HKD","SGD"} else "A360"
        trades.append(_local_swap(f"IRS-{ccy}",ccy,idx,tenor,dc,str(.02+.003*i),
                                  round(2e6/spots[ccy],4),START,END,i%2==0,cp))
        if i:
            fwd=_trade(f"FX-{ccy}","FxForward",cp)
            data=tag(fwd,"FxForwardData")
            for k,v in (("ValueDate","20211110"),("BoughtCurrency",ccy),
                        ("BoughtAmount",round(1e6/spots[ccy],4)),("SoldCurrency","CAD"),
                        ("SoldAmount",1e6*(1+.003*i))):
                tag(data,k,v)
            trades.append(fwd)
    write(trades,input_dir/"portfolio.xml")
    write(make_simulation(indexes,paths,seed,volatility),input_dir/"simulation.xml")
    # Embed independent constant hazard inputs, no calibrated stochastic credit.
    config=ET.parse(conf_path).getroot()
    dc=config.find("DefaultCurves")
    if dc is None:dc=tag(config,"DefaultCurves")
    tm=ET.parse(tm_path).getroot()
    today=tm.find("DefaultCurves")
    if today is None:today=tag(tm,"DefaultCurves",id="default")
    quote_lines=[]
    convention_path=input_dir/"conventions.xml"
    conventions=ET.parse(convention_path).getroot()
    swaption_cfg=tag(config,"SwaptionVolatilities")
    swaption_tm=tag(tm,"SwaptionVolatilities",id="default")
    swapindex_tm=tag(tm,"SwapIndexCurves",id="default")
    fxvol_cfg=tag(config,"FXVolatilities")
    fxvol_tm=tag(tm,"FxVolatilities",id="default")
    root_config=tm.find("Configuration[@id='default']")
    for role in ("SwaptionVolatilitiesId","SwapIndexCurvesId","DefaultCurvesId","FxVolatilitiesId"):
        tag(root_config,role,"default")
    for ccy,index in indexes.items():
        swap_convention=next(row.findtext("Id") for row in conventions.findall("Swap")
                             if row.findtext("Index")==index)
        ois_index=next(row.attrib["name"] for row in tm.findall(".//IndexForwardingCurves/Index")
                       if row.attrib["name"][:3]==ccy and row.text.endswith("discount-"+ccy))
        for tenor in ("1Y","30Y"):
            name=f"{ccy}-CMS-{tenor}"
            swap_index=tag(conventions,"SwapIndex")
            tag(swap_index,"Id",name);tag(swap_index,"Conventions",swap_convention)
            market_index=tag(swapindex_tm,"SwapIndex",name=name)
            tag(market_index,"Discounting",ois_index)
        vol=tag(swaption_cfg,"SwaptionVolatility")
        for key,value in (("CurveId",ccy+"-SWVOL"),("CurveDescription","unused synthetic constant ATM"),
                          ("Dimension","ATM"),("VolatilityType","Normal"),("Extrapolation","Flat"),
                          ("DayCounter","A365"),("Calendar","TARGET"),("BusinessDayConvention","Following"),
                          ("OptionTenors","1Y"),("SwapTenors","1Y"),("ShortSwapIndexBase",ccy+"-CMS-1Y"),
                          ("SwapIndexBase",ccy+"-CMS-30Y")):
            tag(vol,key,value)
        tag(swaption_tm,"SwaptionVolatility",f"SwaptionVolatility/{ccy}/{ccy}-SWVOL",currency=ccy)
        quote_lines.append((f"SWAPTION/RATE_NVOL/{ccy}/1Y/1Y/ATM",.005))
        if ccy!="CAD":
            fx=tag(fxvol_cfg,"FXVolatility")
            pair=ccy+"CAD"
            for key,value in (("CurveId",pair),("CurveDescription","unused synthetic ATM FX volatility"),
                ("Dimension","ATM"),("Expiries","1Y"),("FXSpotID",f"FX/{ccy}/CAD")):
                tag(fx,key,value)
            tag(fxvol_tm,"FxVolatility",f"FXVolatility/{ccy}/CAD/{pair}",pair=pair)
            quote_lines.append((f"FX_OPTION/RATE_LNVOL/{ccy}/CAD/1Y/ATM",.1))
    cds=tag(conventions,"CDS")
    for key,value in (("Id","CDS-STANDARD-CONVENTIONS"),("SettlementDays","1"),
        ("Calendar","WeekendsOnly"),("Frequency","Quarterly"),("PaymentConvention","Following"),
        ("Rule","CDS2015"),("DayCounter","A360"),("SettlesAccrual","true"),("PaysAtDefaultTime","true")):
        tag(cds,key,value)
    write(conventions,convention_path)
    for name,hazard in CREDIT.items():
        curve=tag(dc,"DefaultCurve")
        cid=f"{name}-CAD"
        for k,v in (("CurveId",cid),("CurveDescription",f"synthetic {name} hazard"),
            ("Currency","CAD"),("Type","HazardRate"),("DiscountCurve",""),("DayCounter","A365"),
            ("RecoveryRate",f"RECOVERY_RATE/RATE/{name}/SR/CAD")):
            tag(curve,k,v)
        quote_lines.append((f"RECOVERY_RATE/RATE/{name}/SR/CAD",.4))
        rows=tag(curve,"Quotes")
        for tenor in ("0Y","1Y","3Y","5Y"):
            key=f"HAZARD_RATE/RATE/{name}/SR/CAD/{tenor}"
            tag(rows,"Quote",key);quote_lines.append((key,hazard))
        tag(curve,"Conventions","CDS-STANDARD-CONVENTIONS")
        tag(curve,"Extrapolation","true")
        tag(today,"DefaultCurve",f"Default/CAD/{cid}",name=name)
    write(config,conf_path);write(tm,tm_path)
    # Use same delimiter as input market.
    delimiter="," if "," in next(line for line in raw_market.read_text().splitlines() if "FX/RATE/" in line) else " "
    with raw_market.open("a") as stream:
        for quote,value in quote_lines:
            stream.write(delimiter.join((ASOF.replace("-",""),quote,str(value)))+"\n")
    net=ET.Element("NettingSetDefinitions")
    for cp in CCP:
        row=tag(net,"NettingSet");tag(row,"NettingSetId",cp);tag(row,"ActiveCSAFlag","false")
    write(net,input_dir/"netting.xml")
    ore=ET.Element("ORE")
    setup=tag(ore,"Setup")
    for name,value in {
        "asofDate":ASOF,"inputPath":"Input","outputPath":"Output","logFile":"log.txt",
        "logMask":"31","marketDataFile":raw_market.name,
        "fixingDataFile":"fixings.txt","implyTodaysFixings":"N","curveConfigFile":conf_path.name,
        "conventionsFile":"conventions.xml","marketConfigFile":tm_path.name,
        "pricingEnginesFile":"pricingengine.xml","portfolioFile":"portfolio.xml",
        "observationModel":"None","continueOnError":"false",
        "useAtParCouponsTrades":"false","useAtParCouponsCurves":"false",
    }.items():tag(setup,"Parameter",value,name=name)
    if not (input_dir/"fixings.txt").exists():(input_dir/"fixings.txt").write_text("")
    pricing=ET.Element("PricingEngines")
    for kind,engine in (("Swap","DiscountingSwapEngine"),("FxForward","DiscountingFxForwardEngine")):
        prod=tag(pricing,"Product",type=kind)
        tag(prod,"Model","DiscountedCashflows");tag(prod,"ModelParameters");tag(prod,"Engine",engine);tag(prod,"EngineParameters")
    write(pricing,input_dir/"pricingengine.xml")
    markets=tag(ore,"Markets")
    for role in ("lgmcalibration","fxcalibration","pricing","simulation"):
        tag(markets,"Parameter","default",name=role)
    analytics=tag(ore,"Analytics")
    for typ, fields in (
        ("npv",{"active":"Y","baseCurrency":"CAD","outputFileName":"npv.csv"}),
        ("cashflow",{"active":"Y","outputFileName":"flows.csv"}),
        ("simulation",{"active":"Y","simulationConfigFile":"simulation.xml","pricingEnginesFile":"pricingengine.xml",
                        "baseCurrency":"CAD","cubeFile":"cube.csv.gz","aggregationScenarioDataFileName":"scenariodata.csv.gz",
                        "scenariodump":"scenario_dump.csv"}),
        ("xva",{"active":"Y","useXvaRunner":"N","csaFile":"netting.xml","cubeFile":"cube.csv.gz",
                "scenarioFile":"scenariodata.csv.gz","baseCurrency":"CAD","exposureProfiles":"Y",
                "exposureProfilesByTrade":"Y","cva":"Y","dva":"Y","dvaName":"BANK",
                "rawCubeOutputFile":"rawcube.csv","netCubeOutputFile":"netcube.csv"}),
    ):
        a=tag(analytics,"Analytic",type=typ)
        for k,v in fields.items():tag(a,"Parameter",v,name=k)
    write(ore,input_dir/"ore.xml")
    return destination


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
