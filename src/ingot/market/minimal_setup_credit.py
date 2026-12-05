"""Pinned original MinimalSetup BANK/CPTY credit and EUR funding roles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from math import isfinite, log
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.minimal_setup import _dated_zero_curve
from ingot.market.minimal_setup_gbp_fx import _PINNED, _quote


_ROLES = (
    ('credit:BANK','Default/EUR/BANK_SR_EUR'),
    ('credit:CPTY_A','Default/EUR/CPTY_A_SR_EUR'),
    ('credit:CPTY_B','Default/EUR/CPTY_A_SR_EUR'),
    ('funding:BANK_EUR_LEND','Yield/EUR/EUR1D'),
    ('funding:BANK_EUR_BORROW','Yield/EUR/EUR1D'),
)
_BANK_SPREAD='CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y'
_BANK_RECOVERY='RECOVERY_RATE/RATE/BANK/SR/EUR'
_CPTY_HAZARD='HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y'
_CPTY_RECOVERY='RECOVERY_RATE/RATE/CPTY_A/SR/EUR'
_EUR1D='ZERO/RATE/EUR/EUR1D/A360/1Y'
_EUR6M='ZERO/RATE/EUR/EUR6M/A360/1Y'


@dataclass(frozen=True, slots=True)
class MinimalSetupCreditFundingClosure:
    asof: date
    bank: ql.DefaultProbabilityTermStructure
    cpty_a: ql.DefaultProbabilityTermStructure
    cpty_b: ql.DefaultProbabilityTermStructure
    bank_recovery: float
    cpty_recovery: float
    funding_lend: ql.YieldTermStructure
    funding_borrow: ql.YieldTermStructure
    cds_discount: ql.YieldTermStructure
    bank_pillar: date
    cpty_pillar: date
    bank_hazard: float
    cpty_hazard: float
    named_roles: tuple[tuple[str,str], ...]
    quote_values: tuple[tuple[str,float], ...]
    quote_residual: float
    instrument_residual: float
    source_hashes: tuple[tuple[str,str], ...]


def _only(root: ET.Element, path: str, label: str) -> ET.Element:
    found=root.findall(path)
    if len(found)!=1:
        raise UnsupportedInputError(f'MinimalSetup requires exactly one {label}')
    return found[0]


def _value(root: ET.Element, path: str, expected: str, label: str) -> None:
    if (_only(root,path,label).text or '').strip()!=expected:
        raise UnsupportedInputError(f'MinimalSetup {label} differs from pinned source')


def _read_pinned(root: Path) -> dict[str,bytes]:
    files={}
    for name,digest in _PINNED.items():
        path=root/name
        if path.is_symlink() or not path.is_file():
            raise UnsupportedInputError(f'MinimalSetup {name} must be a regular file')
        data=path.read_bytes()
        if sha256(data).hexdigest()!=digest:
            raise UnsupportedInputError(f'MinimalSetup {name} differs from pinned source')
        files[name]=data
    return files


def _validate(root: Path) -> tuple[dict[str,bytes], tuple[tuple[str,float], ...]]:
    files=_read_pinned(root)
    setup=ET.fromstring(files['ore.xml'])
    _value(setup,"./Setup/Parameter[@name='asofDate']",'2016-02-05','asof')
    for role in ('pricing','simulation','lgmcalibration'):
        _value(setup,f"./Markets/Parameter[@name='{role}']",'default',role)
    market=ET.fromstring(files['todaysmarket.xml'])
    default=_only(market,"./Configuration[@id='default']",'default configuration')
    _value(default,'./DiscountingCurvesId','default','discount selector')
    _value(default,'./YieldCurvesId','default','yield selector')
    for role,path in _ROLES:
        kind,name=role.split(':',1)
        xpath=(f"./DefaultCurves[@id='default']/DefaultCurve[@name='{name}']"
               if kind=='credit' else
               f"./YieldCurves[@id='default']/YieldCurve[@name='{name}']")
        _value(market,xpath,path,role)
    config=ET.fromstring(files['curveconfig.xml'])
    for curve_id,curve_type,discount,recovery,quote in (
        ('BANK_SR_EUR','SpreadCDS','Yield/EUR/EUR6M',_BANK_RECOVERY,_BANK_SPREAD),
        ('CPTY_A_SR_EUR','HazardRate','',_CPTY_RECOVERY,_CPTY_HAZARD),
    ):
        node=_only(config,f"./DefaultCurves/DefaultCurve[CurveId='{curve_id}']",curve_id)
        for field,expected in (('Currency','EUR'),('Type',curve_type),('DiscountCurve',discount),
                               ('DayCounter','A365'),('RecoveryRate',recovery),
                               ('Quotes/Quote',quote),('Conventions','CDS-STANDARD-CONVENTIONS')):
            _value(node,'./'+field,expected,f'{curve_id} {field}')
        if len(node.findall('./Quotes/Quote'))!=1:
            raise UnsupportedInputError(f'{curve_id} quote count changed')
    cds=_only(ET.fromstring(files['conventions.xml']),"./CDS[Id='CDS-STANDARD-CONVENTIONS']",'CDS convention')
    expected={'Id':'CDS-STANDARD-CONVENTIONS','SettlementDays':'0','Calendar':'WeekendsOnly',
              'Frequency':'Quarterly','PaymentConvention':'ModifiedFollowing',
              'Rule':'TwentiethIMM','DayCounter':'A360','SettlesAccrual':'true',
              'PaysAtDefaultTime':'true'}
    if len(cds)!=len(expected) or {x.tag:(x.text or '').strip() for x in cds}!=expected:
        raise UnsupportedInputError('CDS convention changed')
    for curve_id,key in (('EUR1D',_EUR1D),('EUR6M',_EUR6M)):
        node=_only(config,f"./YieldCurves/YieldCurve[CurveId='{curve_id}']",curve_id)
        _value(node,'./Currency','EUR',f'{curve_id} currency')
        _value(node,'./Segments/Direct/Type','Zero',f'{curve_id} direct type')
        _value(node,'./Segments/Direct/Quotes/Quote',key,f'{curve_id} source quote')
        _value(node,'./Segments/Direct/Conventions','EUR-ZERO-CONVENTIONS-TENOR-BASED',f'{curve_id} convention')
    zero=_only(ET.fromstring(files['conventions.xml']),"./Zero[Id='EUR-ZERO-CONVENTIONS-TENOR-BASED']",'EUR zero convention')
    zero_fields={'Id':'EUR-ZERO-CONVENTIONS-TENOR-BASED','TenorBased':'true','DayCounter':'A360',
                 'Compounding':'Simple','TenorCalendar':'TARGET','SpotLag':'2',
                 'SpotCalendar':'TARGET','EOM':'false'}
    if len(zero)!=len(zero_fields) or {x.tag:(x.text or '').strip() for x in zero}!=zero_fields:
        raise UnsupportedInputError('EUR zero convention changed')
    lines=tuple(files['market_20160205_flat.txt'].decode().splitlines())
    values=tuple((key,_quote(lines,key)) for key in (_BANK_SPREAD,_BANK_RECOVERY,_CPTY_HAZARD,
                                                     _CPTY_RECOVERY,_EUR1D,_EUR6M))
    q=dict(values)
    if (not 0<q[_BANK_RECOVERY]<1 or not 0<q[_CPTY_RECOVERY]<1 or
            q[_BANK_SPREAD]<0 or q[_CPTY_HAZARD]<0 or
            not all(isfinite(v) for v in q.values())):
        raise UnsupportedInputError('credit quote domain invalid')
    return files,values


def _build(root: Path) -> dict:
    files,values=_validate(root)
    q=dict(values)
    asof=date(2016,2,5)
    funding,_,_= _dated_zero_curve(asof,q[_EUR1D])
    discount,_,_= _dated_zero_curve(asof,q[_EUR6M])
    ql.Settings.instance().evaluationDate=ql.Date(5,2,2016)
    anchor=ql.Settings.instance().evaluationDate
    helper=ql.SpreadCdsHelper(q[_BANK_SPREAD],ql.Period(1,ql.Years),0,
        ql.WeekendsOnly(),ql.Quarterly,ql.ModifiedFollowing,
        ql.DateGeneration.TwentiethIMM,ql.Actual360(),q[_BANK_RECOVERY],
        ql.YieldTermStructureHandle(discount),True,True,
        lastPeriodDayCounter=ql.Actual360(True))
    bank=ql.PiecewiseFlatHazardRate(anchor,[helper],ql.Actual365Fixed())
    bank.enableExtrapolation()
    bank_pillar=helper.latestDate()
    survival=bank.survivalProbability(bank_pillar)
    hazard=-log(survival)/ql.Actual365Fixed().yearFraction(anchor,bank_pillar)
    quote_residual=helper.impliedQuote()-q[_BANK_SPREAD]
    cpty_pillar=ql.WeekendsOnly().advance(anchor,ql.Period(1,ql.Years),ql.Following,False)
    # Standalone trade, independent of helper.impliedQuote and its schedule object.
    schedule=ql.Schedule(anchor,bank_pillar,ql.Period(ql.Quarterly),ql.WeekendsOnly(),
        ql.ModifiedFollowing,ql.Unadjusted,ql.DateGeneration.TwentiethIMM,False)
    trade=ql.CreditDefaultSwap(ql.Protection.Buyer,1.0,q[_BANK_SPREAD],schedule,
        ql.ModifiedFollowing,ql.Actual360(),True,True,anchor,
        ql.FaceValueClaim(),ql.Actual360(True))
    trade.setPricingEngine(ql.MidPointCdsEngine(ql.DefaultProbabilityTermStructureHandle(bank),
        q[_BANK_RECOVERY],ql.YieldTermStructureHandle(discount)))
    instrument_residual=trade.fairSpread()-q[_BANK_SPREAD]
    if abs(quote_residual)>1e-10 or abs(instrument_residual)>1e-10 or abs(trade.NPV())>1e-10:
        raise UnsupportedInputError('BANK CDS fails independent reprice')
    return dict(asof=asof.isoformat(),bank_hazard=hazard,cpty_hazard=q[_CPTY_HAZARD],
        bank_pillar=date(bank_pillar.year(),bank_pillar.month(),bank_pillar.dayOfMonth()).isoformat(),
        cpty_pillar=date(cpty_pillar.year(),cpty_pillar.month(),cpty_pillar.dayOfMonth()).isoformat(),
        bank_survival=survival,bank_recovery=q[_BANK_RECOVERY],cpty_recovery=q[_CPTY_RECOVERY],
        funding_rate=q[_EUR1D],cds_discount_rate=q[_EUR6M],quote_residual=quote_residual,
        instrument_residual=instrument_residual,quote_values=values,named_roles=_ROLES,
        source_hashes=tuple((name,sha256(data).hexdigest()) for name,data in files.items()))


def build_minimal_setup_credit_funding_closure(source_input: Path) -> MinimalSetupCreditFundingClosure:
    """Build source-bound credit in a fresh process; preserve proxy object identities."""
    run=subprocess.run([sys.executable,'-m','ingot.market.minimal_setup_credit','--worker'],
        input=json.dumps(str(Path(source_input).resolve())),text=True,capture_output=True,timeout=30,check=False)
    if run.returncode:
        raise UnsupportedInputError(run.stderr.strip() or 'MinimalSetup credit worker failed')
    data=json.loads(run.stdout)
    asof=date.fromisoformat(data['asof']); anchor=ql.Date.from_date(asof)
    def hazard(value: float) -> ql.DefaultProbabilityTermStructure:
        curve=ql.FlatHazardRate(anchor,ql.QuoteHandle(ql.SimpleQuote(value)),ql.Actual365Fixed())
        curve.enableExtrapolation()
        return curve
    bank=hazard(data['bank_hazard']); cpty=hazard(data['cpty_hazard'])
    funding,_,_=_dated_zero_curve(asof,data['funding_rate'])
    discount,_,_=_dated_zero_curve(asof,data['cds_discount_rate'])
    return MinimalSetupCreditFundingClosure(asof,bank,cpty,cpty,data['bank_recovery'],
        data['cpty_recovery'],funding,funding,discount,date.fromisoformat(data['bank_pillar']),
        date.fromisoformat(data['cpty_pillar']),data['bank_hazard'],data['cpty_hazard'],
        tuple(tuple(x) for x in data['named_roles']),tuple(tuple(x) for x in data['quote_values']),
        data['quote_residual'],data['instrument_residual'],tuple(tuple(x) for x in data['source_hashes']))


if __name__=='__main__' and sys.argv[1:]==['--worker']:
    try:
        print(json.dumps(_build(Path(json.load(sys.stdin)))))
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1) from None
