from datetime import date
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import QuantLib as ql
import pytest

from ingot.market_builders.exposure_usd_in_eur import (
    ExposureUsdInEurSourceError, ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)

RAW=Path('/private/tmp/pythonore-e2dff507c/Examples/Input')
SOURCES=ExposureUsdInEurSources(RAW/'curveconfig.xml',RAW/'conventions.xml',RAW/'market_20160205.txt')


def _cal():
    return ql.JointCalendar(ql.TARGET(),ql.UnitedStates(ql.UnitedStates.Settlement),
                            ql.UnitedKingdom())


def test_pinned_source_quote_units_selection_and_pillar_dates():
    c=build_exposure_usd_in_eur_closure(SOURCES)
    assert c.asof==date(2016,2,5)
    assert c.spot_eur_usd==1.132337
    assert len(c.pillars)==len({p.key for p in c.pillars})==15
    assert [p.kind for p in c.pillars].count('FX Forward')==4
    assert [p.kind for p in c.pillars].count('MtM basis')==11
    assert c.quote_key_sha256=='8217577425ee48cd594a37f4a6933c3ecbc445abd3dd9b43eef647fd22b06a7f'
    assert dict(c.source_sha256)=={n:sha256(getattr(SOURCES,n).read_bytes()).hexdigest() for n in ('curveconfig','conventions','market')}
    raw={parts[1]:float(parts[2]) for line in SOURCES.market.read_text().splitlines()
         if len(parts:=line.split())==3 and parts[0]=='20160205'}
    cal=_cal(); today=ql.Date(5,2,2016); spot=cal.advance(today,2,ql.Days)
    dated=lambda d:date(d.year(),d.month(),d.dayOfMonth())
    for p in c.pillars:
        assert p.quote==raw[p.key]
        assert abs(p.residual)<8e-14
        tenor=ql.Period(p.key.rsplit('/',1)[1])
        expected=cal.advance(today,tenor,ql.Following) if p.kind=='FX Forward' else cal.adjust(spot+tenor,ql.ModifiedFollowing)
        assert p.maturity==dated(expected),p.key
    assert c.pillars[0].maturity==date(2016,5,5)
    assert c.pillars[-1].maturity==date(2066,2,9)
    assert abs(c.usd_in_eur.discount(ql.Date(9,2,2026))-c.eur1d.discount(ql.Date(9,2,2026)))>1e-3


def test_independent_fx_forward_parity_and_mtm_swap_repricing():
    c=build_exposure_usd_in_eur_closure(SOURCES)
    for p in c.pillars[:4]:
        maturity=ql.Date.from_date(p.maturity)
        fwd=c.spot_eur_usd*c.eur1d.discount(maturity)/c.usd_in_eur.discount(maturity)
        assert abs((fwd-c.spot_eur_usd)-p.quote/10000)<8e-14,p.key
    previous=ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate=ql.Date(5,2,2016)
    try:
        cal=_cal(); spot=cal.advance(ql.Date(5,2,2016),2,ql.Days)
        eur_index=ql.Euribor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(c.eur3m))
        usd_index=ql.USDLibor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(c.usd3m))
        engine=ql.DiscountingMtMCrossCurrencyBasisSwapEngine(ql.USDCurrency(),
            ql.YieldTermStructureHandle(c.usd_in_eur),ql.EURCurrency(),
            ql.YieldTermStructureHandle(c.eur1d),ql.QuoteHandle(ql.SimpleQuote(c.spot_eur_usd)))
        for p in c.pillars[4:]:
            tenor=ql.Period(p.key.rsplit('/',1)[1])
            schedule=ql.Schedule(spot,spot+tenor,ql.Period(3,ql.Months),cal,
                ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False)
            swap=ql.MtMCrossCurrencyBasisSwap(ql.MtMCrossCurrencyBasisSwap.PayFxBaseCurrency,
                1,ql.EURCurrency(),schedule,eur_index,0,1,
                c.spot_eur_usd,ql.USDCurrency(),schedule,usd_index,0,1,False)
            swap.setPricingEngine(engine)
            assert abs(swap.fairFxBaseSpread()-p.quote)<3e-16,p.key
    finally:
        ql.Settings.instance().evaluationDate=previous


def test_rejects_unpinned_fx_input_and_asof(tmp_path):
    market=tmp_path/'market.txt'
    market.write_bytes(SOURCES.market.read_bytes().replace(b'20160205 FX/RATE/EUR/USD 1.132337',b'20160205 FX/RATE/EUR/USD 1.132338'))
    with pytest.raises(ExposureUsdInEurSourceError,match='differs from pinned'):
        build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(SOURCES.curveconfig,SOURCES.conventions,market))
    with pytest.raises(ExposureUsdInEurSourceError,match='pinned'):
        build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(SOURCES.curveconfig,SOURCES.conventions,SOURCES.market,date(2016,2,8)))


def test_ambient_quantlib_state_cannot_change_discount_nodes():
    code='''
from pathlib import Path
import QuantLib as ql
from ingot.market_builders.exposure_usd_in_eur import ExposureUsdInEurSources,build_exposure_usd_in_eur_closure
p=Path('/private/tmp/pythonore-e2dff507c/Examples/Input')
s=ExposureUsdInEurSources(p/'curveconfig.xml',p/'conventions.xml',p/'market_20160205.txt')
a=build_exposure_usd_in_eur_closure(s)
ql.Settings.instance().evaluationDate=ql.Date(1,1,2025)
ql.IborCoupon.createIndexedCoupons()
ql.USDLibor(ql.Period(3,ql.Months)).addFixing(ql.Date(5,2,2016),0.9,True)
ql.Euribor(ql.Period(3,ql.Months)).addFixing(ql.Date(5,2,2016),0.9,True)
b=build_exposure_usd_in_eur_closure(s)
assert ql.Settings.instance().evaluationDate==ql.Date(1,1,2025)
assert not ql.IborCoupon.usingAtParCoupons()
for name in ('usd_in_eur','eur1d','eur3m','usd3m'):
    left,right=getattr(a,name),getattr(b,name)
    assert left.dates()==right.dates()
    assert left.discounts()==right.discounts()
'''
    run=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True)
    assert run.returncode==0,run.stderr
