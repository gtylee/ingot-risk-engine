"""Changed source terms for optionlet and money-market stress portfolios."""
from __future__ import annotations
from xml.etree import ElementTree as ET

from .cases import _load, _named, _set, _cap, _swap, _stage
from .tough_cases import _local


def _option(template,name,cp,currency,notional,strike,start,end,direction,*,day_count="A365F"):
    trade=_cap(template,name,cp,notional,strike,end,direction)
    leg=trade.find("./CapFloorData/LegData");rules=leg.find("./ScheduleData/Rules")
    _set(rules,"StartDate",start)
    if currency=="GBP":
        _set(leg,"Currency","GBP");_set(leg,"DayCounter",day_count)
        _set(leg,"FloatingLegData/Index","GBP-LIBOR-6M")
        _set(leg,"FloatingLegData/FixingDays",0)
        _set(rules,"Calendar","UK");_set(rules,"Tenor","6M")
    return trade


def optionlet_book(source, *, stretch=False):
    """Three independent selected optionlet grids, foreign IRS, near offsets."""
    exp=_load(source/"Exposure/Input/portfolio_capfloor.xml")
    risk=_load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    usd_cap,usd_floor=(exp.find(f"Trade[@id='{t}']") for t in ("cap_01","floor_01"))
    eur_cap,eur_floor=(risk.find(f"Trade[@id='{t}']") for t in ("CAP_EUR","FLOOR_EUR"))
    eur,usd=(risk.find(f"Trade[@id='SWAP_{c}']") for c in ("EUR","USD"))
    options=(
        (usd_cap,"O-USD-Cap-Long","CPTY_A","USD",12_500_000,.021,"20160209","20240209","Long"),
        (usd_cap,"O-USD-Cap-Short","CPTY_A","USD",11_800_000,.0205,"20160209","20240209","Short"),
        (usd_floor,"O-USD-Floor","CPTY_B","USD",7_300_000,.008,"20160509","20210510","Long"),
        (eur_cap,"O-EUR-Cap","CPTY_A","EUR",8_400_000,.012,"20160809","20240809","Short"),
        (eur_floor,"O-EUR-Floor","CPTY_A","EUR",10_200_000,-.004,"20160209","20220209","Long"),
        (eur_floor,"O-EUR-Floor-Offset","CPTY_A","EUR",9_700_000,-.0035,"20160209","20220209","Short"),
        (eur_cap,"O-GBP-Cap","CPTY_C","GBP",9_500_000,.025,"20160309","20230309","Long"),
        (eur_cap,"O-GBP-Cap-Offset","CPTY_C","GBP",9_100_000,.0255,"20160309","20230309","Short"),
        (eur_floor,"O-GBP-Floor","CPTY_B","GBP",4_500_000,.007,"20160711","20200713","Short"),
    )
    # All five model currencies, different tenor schedules and simple IRS.
    locals_=(
        (eur,"H-EUR","CPTY_A","EUR",3_100_000,.0063,"20160209","20280209",False),
        (usd,"H-USD","CPTY_B","USD",6_200_000,.0195,"20160309","20230309",True),
        (eur,"H-GBP","CPTY_C","GBP",8_400_000,.0187,"20160809","20260810",False),
        (eur,"H-CHF","CPTY_B","CHF",13_400_000,-.0022,"20160309","20250310",True),
        (eur,"H-JPY","CPTY_C","JPY",1_200_000_000,.0027,"20160909","20260909",False),
    )
    trades=[_option(*row,day_count="A365" if stretch in {"daycount","calendar"} else "A365F") for row in options]
    for row in locals_:
        trade=_local(*row)
        if row[3]=="JPY":
            for leg in trade.findall("./SwapData/LegData"):
                _set(leg,"ScheduleData/Rules/Calendar","JP" if stretch=="calendar" else "TARGET")
                if leg.findtext("LegType")=="Floating":
                    _set(leg,"FloatingLegData/Index","JPY-LIBOR-6M")
        trades.append(trade)
    if stretch=="collar":
        # Genuine source-valid extra collar (a known unsupported mixed shape)
        # and a seasoned cap already carrying accrued/paid coupons.
        collar=_named(exp.find("Trade[@id='collar_02']"),"O-USD-Collar","CPTY_C")
        leg=collar.find("./CapFloorData/LegData")
        _set(leg,"Notionals/Notional",5_300_000)
        _set(leg,"ScheduleData/Rules/EndDate","20220323")
        trades.append(collar)
    return tuple(sorted(trades,key=lambda t:t.get("id")))


def _fra(template,name,cp,ccy,index,notional,strike,start,end,pos):
    trade=_named(template,name,cp);data=trade.find("ForwardRateAgreementData")
    for tag,value in (("Currency",ccy),("Index",index),("Notional",notional),("Strike",strike),
                      ("StartDate",start),("EndDate",end),("LongShort",pos)):
        _set(data,tag,value)
    return trade


def _averaged(template,name,cp,ccy,amount,fixed,start,end,pay,lag,spread):
    trade=_swap(template,name,cp,ccy,amount,fixed,start,end,pay_fixed=pay)
    for leg in trade.findall("./SwapData/LegData"):
        if ccy=="EUR": _set(leg,"ScheduleData/Rules/Calendar","TARGET")
        if leg.findtext("LegType")=="Floating":
            _set(leg,"FloatingLegData/Index","EUR-EONIA" if ccy=="EUR" else "USD-FedFunds")
            _set(leg,"FloatingLegData/FixingDays",lag)
            _set(leg,"FloatingLegData/Spreads/Spread",spread)
    return trade


def fra_book(source, *, stretch=False):
    """FRA tenor and currency diversity + economically offsetting average ON swaps."""
    exp=_load(source/"Exposure/Input/portfolio_fra.xml")
    fra=exp.find("Trade[@id='fra1']");ois=exp.find("Trade[@id='averageOIS']")
    inputs=(
        ("F-EUR-Long","CPTY_A","EUR","EUR-EURIBOR-6M",14_500_000,.0011,"2016-11-07","2017-05-08","Long"),
        ("F-EUR-Short","CPTY_A","EUR","EUR-EURIBOR-6M",13_900_000,.0013,"2016-11-07","2017-05-08","Short"),
        ("F-USD-3M","CPTY_B","USD","USD-LIBOR-3M",10_400_000,.0107,"2016-08-09","2016-11-09","Long"),
        ("F-USD-6M","CPTY_B","USD","USD-LIBOR-6M",9_700_000,.0122,"2017-02-09","2017-08-09","Short"),
        ("F-GBP-Long","CPTY_C","GBP","GBP-LIBOR-6M",8_600_000,.0091,"2016-09-09","2017-03-09","Long"),
        ("F-GBP-Short","CPTY_C","GBP","GBP-LIBOR-6M",8_300_000,.0094,"2016-09-09","2017-03-09","Short"),
        ("F-CHF","CPTY_B","CHF","CHF-LIBOR-6M",20_100_000,-.0061,"2017-03-09","2017-09-11","Short"),
        ("F-JPY","CPTY_C","JPY","JPY-LIBOR-6M",1_300_000_000,.0011,"2016-12-09","2017-06-09","Long"),
    )
    avg=(
        ("A-USD-Pay","CPTY_B","USD",15_100_000,.0098,"20160209","20200209",True,2,.000188),
        ("A-USD-Receive","CPTY_B","USD",14_600_000,.0101,"20160209","20200209",False,2,.000188),
        ("A-EUR-Pay","CPTY_A","EUR",19_400_000,-.0017,"20160809","20230809",True,0,.0001),
        ("A-EUR-Receive","CPTY_A","EUR",18_900_000,-.0013,"20160809","20230809",False,0,.0001),
    )
    trades=[_fra(fra,*row) for row in inputs]+[_averaged(ois,*row) for row in avg]
    if stretch:
        # Native accepts compounded (rather than average) OIS. Test the
        # currently unrepresented term without changing existing baseline.
        extra=_averaged(ois,"A-USD-Compounded","CPTY_C","USD",7_800_000,.0112,
                        "20160509","20220509",True,2,.0000)
        _set(extra.find("./SwapData/LegData[FloatingLegData]"),"FloatingLegData/IsAveraged","false")
        trades.append(extra)
    return tuple(sorted(trades,key=lambda t:t.get("id")))


def stage_capfra(source,destination,kind,*,stretch=False,samples=128,seed=829):
    trades=optionlet_book(source,stretch=stretch) if kind=="capfloor" else fra_book(source,stretch=stretch)
    case=_stage(source,destination,kind,trades,base="EUR",analytics=("npv","cashflow","simulation","xva"),seed=seed)
    path=case/"Input/simulation.xml";tree=ET.parse(path)
    _set(tree.getroot(),"Parameters/Samples",samples);tree.write(path)
    # Scope source analytics; optional today's-market metadata isn't compared.
    path=case/"Input/ore.xml";tree=ET.parse(path)
    npv=tree.getroot().find("./Analytics/Analytic[@type='npv']")
    for node in npv.findall("Parameter"):
        if node.get("name") in {"additionalResults","additionalResultsReportPrecision"}: npv.remove(node)
    tree.write(path)
    return case,trades
