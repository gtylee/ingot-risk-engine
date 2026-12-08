
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from datetime import date
from hashlib import sha256
from math import exp, log
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.errors import UnsupportedInputError
from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure

SOURCE=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_pinned_roles_quotes_proxy_and_survival_nodes():
    c=build_minimal_setup_credit_funding_closure(SOURCE)
    assert c.asof==date(2016,2,5)
    assert c.bank_pillar==date(2017,3,20)
    assert c.cpty_pillar==date(2017,2,6)
    assert c.bank_recovery==c.cpty_recovery==0.4
    assert c.cpty_b is c.cpty_a
    assert c.funding_lend is c.funding_borrow
    assert {role.semantic_role: role.market_reference for role in c.market_object_roles}=={
        'credit:BANK':'Default/EUR/BANK_SR_EUR',
        'credit:CPTY_A':'Default/EUR/CPTY_A_SR_EUR',
        'credit:CPTY_B':'Default/EUR/CPTY_A_SR_EUR',
        'funding:BANK_EUR_LEND':'Yield/EUR/EUR1D',
        'funding:BANK_EUR_BORROW':'Yield/EUR/EUR1D',
    }
    assert dict(c.quote_values)=={
        'CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y':0.01,
        'RECOVERY_RATE/RATE/BANK/SR/EUR':0.4,
        'HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y':0.01,
        'RECOVERY_RATE/RATE/CPTY_A/SR/EUR':0.4,
        'ZERO/RATE/EUR/EUR1D/A360/1Y':0.02,
        'ZERO/RATE/EUR/EUR6M/A360/1Y':0.021,
    }
    assert dict(c.source_hashes)=={name:sha256((SOURCE/name).read_bytes()).hexdigest()
                                   for name in ('ore.xml','curveconfig.xml','conventions.xml',
                                                'todaysmarket.xml','market_20160205_flat.txt')}
    anchor=ql.Date(5,2,2016)
    for curve,hazard,pillar in ((c.bank,c.bank_hazard,c.bank_pillar),
                                 (c.cpty_a,c.cpty_hazard,c.cpty_pillar)):
        d=ql.Date.from_date(pillar)
        t=ql.Actual365Fixed().yearFraction(anchor,d)
        assert abs(curve.survivalProbability(d)-exp(-hazard*t))<1e-15
        assert abs(curve.survivalProbability(anchor)-1)<1e-15
    assert abs(c.bank.survivalProbability(ql.Date(20,3,2017))-0.9812446949543379)<1e-14
    assert abs(c.cpty_a.survivalProbability(ql.Date(6,2,2017))-exp(-0.01*367/365))<1e-14
    assert abs(c.bank_hazard-0.01689656957304324)<1e-14
    assert c.bank_hazard>c.cpty_hazard


def test_independent_bank_cds_and_discount_curve_repricing():
    c=build_minimal_setup_credit_funding_closure(SOURCE)
    anchor=ql.Date(5,2,2016); maturity=ql.Date.from_date(c.bank_pillar)
    assert abs(c.quote_residual)<1e-12
    assert abs(c.instrument_residual)<1e-12
    discount_maturity=ql.TARGET().advance(ql.TARGET().advance(anchor,2,ql.Days),
        ql.Period(1,ql.Years),ql.Following)
    accrual=ql.Actual360().yearFraction(anchor,discount_maturity)
    assert abs(c.cds_discount.discount(discount_maturity)-1/(1+0.021*accrual))<1e-15
    assert abs(c.funding_lend.discount(discount_maturity)-1/(1+0.02*accrual))<1e-15
    settings=ql.Settings.instance()
    current=settings.evaluationDate
    previous=ql.Date(current.dayOfMonth(),current.month(),current.year())
    settings.evaluationDate=anchor
    try:
        schedule=ql.Schedule(anchor,maturity,ql.Period(ql.Quarterly),ql.WeekendsOnly(),
            ql.ModifiedFollowing,ql.Unadjusted,ql.DateGeneration.TwentiethIMM,False)
        assert tuple(schedule)[-1]==maturity
        trade=ql.CreditDefaultSwap(ql.Protection.Buyer,1.0,0.01,schedule,
            ql.ModifiedFollowing,ql.Actual360(),True,True,anchor,
            ql.FaceValueClaim(),ql.Actual360(True))
        last=ql.as_fixed_rate_coupon(trade.coupons()[-1])
        assert last.accrualStartDate()==ql.Date(20,12,2016)
        assert last.accrualEndDate()==ql.Date(20,3,2017)
        assert last.date()==ql.Date(20,3,2017)
        assert last.accrualPeriod()==91/360
        assert abs(last.amount()-0.01*91/360)<1e-15
        trade.setPricingEngine(ql.MidPointCdsEngine(ql.DefaultProbabilityTermStructureHandle(c.bank),
            c.bank_recovery,ql.YieldTermStructureHandle(c.cds_discount)))
        assert abs(trade.fairSpread()-0.01)<1e-12
        assert abs(trade.NPV())<1e-12
        assert abs(trade.couponLegNPV()+trade.defaultLegNPV()+trade.accrualRebateNPV())<1e-12
    finally:
        settings.evaluationDate=previous


def test_reprices_changed_credit_quote_and_rejects_unsupported_proxy(tmp_path):
    for name in ('ore.xml','curveconfig.xml','conventions.xml','todaysmarket.xml','market_20160205_flat.txt'):
        (tmp_path/name).write_bytes((SOURCE/name).read_bytes())
    market=tmp_path/'market_20160205_flat.txt'
    market.write_bytes(market.read_bytes().replace(b'BANK/SR/EUR/1Y 0.01',b'BANK/SR/EUR/1Y 0.02'))
    changed_quote=build_minimal_setup_credit_funding_closure(tmp_path)
    assert dict(changed_quote.quote_values)['CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y']==0.02
    assert changed_quote.bank_hazard!=pytest.approx(0.01689656957304324)
    market.write_bytes((SOURCE/'market_20160205_flat.txt').read_bytes())
    mapping=tmp_path/'todaysmarket.xml'
    mapping.write_bytes(mapping.read_bytes().replace(b'name="CPTY_B">Default/EUR/CPTY_A_SR_EUR',
                                                     b'name="CPTY_B">Default/EUR/BANK_SR_EUR'))
    with pytest.raises(UnsupportedInputError,match='CPTY_B role'):
        build_minimal_setup_credit_funding_closure(tmp_path)


def test_ambient_date_does_not_move_credit_or_funding():
    settings=ql.Settings.instance()
    current=settings.evaluationDate
    old=ql.Date(current.dayOfMonth(),current.month(),current.year())
    try:
        settings.evaluationDate=ql.Date(1,1,2025)
        a=build_minimal_setup_credit_funding_closure(SOURCE)
        settings.evaluationDate=ql.Date(1,1,2030)
        b=build_minimal_setup_credit_funding_closure(SOURCE)
        assert a.bank.referenceDate()==b.bank.referenceDate()==ql.Date(5,2,2016)
        assert a.bank.survivalProbability(ql.Date(20,3,2017))==b.bank.survivalProbability(ql.Date(20,3,2017))
        assert a.funding_lend.discount(ql.Date(9,2,2026))==b.funding_lend.discount(ql.Date(9,2,2026))
        assert settings.evaluationDate==ql.Date(1,1,2030)
    finally:
        settings.evaluationDate=old
