"""Large, deliberately nontrivial five-currency mixed derivatives stress book.

The stress is constructed solely from pinned raw examples; no native outputs enter
the fixture. Near cancellation within legal agreements must not be confused
with matching trades across separate agreements.
"""
from __future__ import annotations

from copy import deepcopy
from xml.etree import ElementTree as ET

from .cases import _load, _set, _named, _forward, _stage
from .tough_cases import _funding_trade, _local

NETS = (
    ('CPTY_A', 'A-EUR-CSA', 'EUR', 'EUR-EONIA'),
    ('CPTY_A', 'A-USD-CSA', 'USD', 'USD-FedFunds'),
    ('CPTY_B', 'B-GBP-CSA', 'GBP', 'GBP-SONIA'),
    ('CPTY_B', 'B-EUR-CSA', 'EUR', 'EUR-EONIA'),
    ('CPTY_C', 'C-UNCOLLATERALISED', 'EUR', 'EUR-EONIA'),
)
CURRENCIES = ('EUR','USD','GBP','CHF','JPY')
LOCAL = dict(EUR=.009, USD=.021, GBP=.015, CHF=-.001, JPY=.002)


def stress_book(source):
    """128 trades: 60 IRS, 24 CCS, 20 FX forwards, 16 collars, 8 exercise."""
    risk = _load(source/'MarketRisk/Input/portfolio_parsensi.xml')
    mixed = _load(source/'Exposure/Input/portfolio_ccs.xml')
    options = _load(source/'Exposure/Input/portfolio_capfloor.xml')
    exercise = _load(source/'Exposure/Input/portfolio_swaption.xml')
    spots = {}
    for line in (source/'Input/market_20160205.txt').read_text().splitlines():
        fields = line.split()
        if len(fields)==3 and fields[0]=='20160205' and fields[1].startswith('FX/RATE/EUR/'):
            spots[fields[1].split('/')[-1]] = float(fields[2])
    spots['EUR'] = 1.
    book = []
    def bind(t, group):
        cp, net, _, _ = NETS[group]
        _set(t, 'Envelope/CounterParty', cp)
        _set(t, 'Envelope/NettingSetId', net)
        book.append(t)
    for i in range(30):
        ccy = CURRENCIES[i%5]
        group = (i//5+i)%5
        template = risk.find(f"Trade[@id='SWAP_{'USD' if ccy=='USD' else 'EUR'}']")
        amount = (8_700_000 + 710_000*i) * spots[ccy]
        fixed = LOCAL[ccy] + (i//5)*.0003
        start = f"2016{3+i%7:02}09"
        end = f"{2019+i%8}{3+i%7:02}09"
        for k in range(2):
            # One exact pair per currency, then economically near but not
            # identical hedges, plus exact positions in separate agreements.
            ratio = 1. if i<10 else 0.995 - .002*(i%4)
            delta = 0. if i<10 else .000025*(1+i%3)
            t = _local(template,f'IRS-{i:02}-{k}','CPTY_A',ccy,
                       round(amount*(ratio if k else 1.)),fixed+(delta if k else 0.),
                       start,end,not k)
            if ccy=='JPY':
                for leg in t.findall('SwapData/LegData'):
                    _set(leg,'ScheduleData/Rules/Calendar','JP')
                    if leg.findtext('LegType')=='Floating':
                        _set(leg,'FloatingLegData/Index','JPY-LIBOR-6M')
            # Exact offset across distinct agreements under the same obligor.
            other = (1 if group==0 else 0) if i in (5,6) else group
            if i==6: group,other=2,3
            bind(t,other if k and i in (5,6) else group)
    for i in range(12):
        foreign = ('USD','GBP','CHF','JPY')[i%4]
        reset = foreign=='USD' and i%3==0
        template = mixed.find(f"Trade[@id='XCCY_Swap_EUR_USD{'_RESET' if reset else ''}']")
        amount = (13_100_000+i*710_000)*spots[foreign]
        start = '20160205' if reset else f"2016{4+i%6:02}09"
        end = f"{2020+i%8}{4+i%6:02}09"
        for k in range(2):
            t = _funding_trade(template,f'CCS-{foreign}-{i:02}-{k}','CPTY_A',foreign,
                round(amount*(.992 if k else 1.)),spots[foreign],start,end,
                (-9+3*i)+(1 if k else 0),reverse=bool(k))
            bind(t,i%5)
    for i in range(10):
        bought, sold = [('EUR','USD'),('GBP','USD'),('EUR','CHF'),('JPY','EUR'),('GBP','CHF')][i%5]
        n = (4_300_000+i*270_000)
        buy=round(n*spots[bought]);sell=round(n*spots[sold]*(1+.001*i))
        maturity=f"{2017+i%5}-{3+i%7:02}-09"
        for k in range(2):
            b,s=((bought,buy),(sold,sell)) if not k else ((sold,sell),(bought,round(buy*.997)))
            t=_forward(risk.find("Trade[@id='FXFWD_EURUSD_10Y']"),f'FX-{i:02}-{k}',
                       'CPTY_A',b,s,maturity)
            bind(t,(i+2)%5)
    for i in range(8):
        for k in range(2):
            t=_named(options.find("Trade[@id='collar_02']"),f'Collar-USD-{i:02}-{k}','CPTY_A')
            data=t.find('CapFloorData')
            _set(data,'LongShort','Long' if not k else 'Short')
            _set(data,'LegData/Notionals/Notional',round((5_000_000+300_000*i)*(.993 if k else 1)))
            _set(data,'LegData/ScheduleData/Rules/StartDate',f"2016{3+i%6:02}09")
            _set(data,'LegData/ScheduleData/Rules/EndDate',f"{2021+i%5}{3+i%6:02}09")
            _set(data,'Caps/Cap',.027+.0004*i+.0001*k)
            _set(data,'Floors/Floor',.008+.0003*i+.0001*k)
            bind(t,(i+1)%5)
    for i in range(4):
        for k in range(2):
            t=_named(exercise.find("Trade[@id='BermudanSwaptionPhysical']"),
                     f'Exercise-{i:02}-{k}','CPTY_A')
            data=t.find('SwaptionData')
            if i%2:
                _set(t,'TradeType','CallableSwap');data.tag='CallableSwapData'
            o=data.find('OptionData')
            _set(o,'LongShort','Long' if not k else 'Short')
            dates=o.find('ExerciseDates');dates.clear()
            for y in range(2019+i,2022+i):
                ET.SubElement(dates,'ExerciseDate').text=f'{y}-04-15'
            for field,value in [('MidCouponExercise','true'),('NoticePeriod','2D'),
                ('NoticeCalendar','TARGET'),('NoticeConvention','MF'),
                ('ExerciseFeeSettlementPeriod','3D'),('ExerciseFeeSettlementCalendar','TARGET'),
                ('ExerciseFeeSettlementConvention','MF')]:
                ET.SubElement(o,field).text=value
            fees=ET.SubElement(o,'ExerciseFees')
            ET.SubElement(fees,'ExerciseFee',type='Percentage').text='0.001'
            for leg in data.findall('LegData'):
                _set(leg,'Notionals/Notional',round((7_800_000+500_000*i)*(.991 if k else 1.)))
                _set(leg,'ScheduleData/Rules/StartDate','2017-03-01')
                _set(leg,'ScheduleData/Rules/EndDate','2029-03-01')
                if leg.findtext('LegType')=='Fixed':
                    _set(leg,'FixedLegData/Rates/Rate',.012+.0004*i+.0001*k)
            bind(t,(i+3)%5)
    assert len(book)==128 and len({t.get('id') for t in book})==128
    return tuple(sorted(book,key=lambda t:t.get('id')))


def stage_stress(source,root,*,samples=128,seed=1937,subset='mixed',active_csa=True,
                 grid='81,3M',large_reports=True,inactive_foreign_terms=False):
    all_trades=stress_book(source)
    if subset=='swaps':
        trades=tuple(t for t in all_trades if t.findtext('TradeType')=='Swap')
        kind='ccs'
    elif subset=='mixed':
        trades=all_trades;kind='swaption'
    else:
        raise ValueError('unknown independent stress projection')
    case=_stage(source,root,kind,trades,analytics=('npv','cashflow','simulation','xva'),seed=seed)
    simulation=case/'Input'/('simulation_ccs.xml' if kind=='ccs' else 'simulation.xml')
    model=_load(simulation)
    _set(model,'Parameters/Samples',samples)
    _set(model,'Parameters/Grid',grid)
    if active_csa:
        market=model.find('Market')
        for path,tag,values in (
            ('Indices','Index',['USD-FedFunds','GBP-SONIA']),
            ('AggregationScenarioDataCurrencies','Currency',['GBP']),
            ('AggregationScenarioDataIndices','Index',['USD-FedFunds','GBP-SONIA']),
        ):
            node=market.find(path)
            for value in values:
                if value not in {c.text for c in node}: ET.SubElement(node,tag).text=value
    ET.ElementTree(model).write(simulation)
    net_path=case/'Input/netting.xml'
    base=_load(net_path)
    definitions=ET.Element('NettingSetDefinitions')
    for i,(cp,net,ccy,index) in enumerate(NETS):
        if not active_csa and not inactive_foreign_terms:
            ccy,index='EUR','EUR-EONIA'
        node=deepcopy(base.find(f"NettingSet[NettingSetId='{cp}']"))
        _set(node,'NettingSetId',net)
        _set(node,'ActiveCSAFlag','true' if active_csa and i<4 else 'false')
        _set(node,'CSADetails/CSACurrency',ccy)
        _set(node,'CSADetails/Index',index)
        _set(node,'CSADetails/EligibleCollaterals/Currencies/Currency',ccy)
        # Threshold / MTA asymmetry and 2W/1W MPOR by independent agreement.
        unit={'EUR':1.,'GBP':.8,'USD':1.1}[ccy]
        for field,amount in (('ThresholdPay',550_000+150_000*i),
            ('ThresholdReceive',400_000+100_000*i),('MinimumTransferAmountPay',75_000),
            ('MinimumTransferAmountReceive',125_000)):
            _set(node,'CSADetails/'+field,round(amount*unit))
        _set(node,'CSADetails/MarginPeriodOfRisk',('2W' if i%2==0 else '1W') if active_csa and i<4 else '0W')
        # Separate netting agreements, same counterparty; do not net their
        # offsetting marks or credit results across legal agreements.
        definitions.append(node)
    ET.ElementTree(definitions).write(net_path)
    entry=case/'Input/ore.xml';config=_load(entry)
    if subset == 'mixed':
        _set(config,"Analytics/Analytic[@type='npv']/Parameter[@name='additionalResults']",'N')
    xva=config.find("Analytics/Analytic[@type='xva']")
    if active_csa:
        ET.SubElement(xva,'Parameter',name='calculationType').text='Symmetric'
    if not large_reports:
        for name in ('rawCubeOutputFile','netCubeOutputFile'):
            node=xva.find(f"Parameter[@name='{name}']")
            if node is not None: xva.remove(node)
    ET.ElementTree(config).write(entry)
    return case,trades
