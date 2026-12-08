
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from datetime import date
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSourceError, ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)

RAW=PYTHONORE_ROOT / 'Examples/Input'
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


def test_independent_fx_forward_parity_and_native_style_reset_cashflows():
    c=build_exposure_usd_in_eur_closure(SOURCES)
    for p in c.pillars[:4]:
        maturity=ql.Date.from_date(p.maturity)
        fwd=c.spot_eur_usd*c.eur1d.discount(maturity)/c.usd_in_eur.discount(maturity)
        assert abs((fwd-c.spot_eur_usd)-p.quote/10000)<8e-14,p.key
    previous=ql.Settings.instance().evaluationDate
    previous_mode=ql.IborCoupon.usingAtParCoupons()
    ql.Settings.instance().evaluationDate=ql.Date(5,2,2016)
    ql.IborCoupon.createAtParCoupons()
    try:
        cal=_cal(); reference=cal.advance(ql.Date(5,2,2016),2,ql.Days)
        E,D=c.eur1d.discount,c.usd_in_eur.discount
        assert abs(D(reference)/E(reference)-0.9998945024624873)<1e-14
        naive_first=c.spot_eur_usd*E(reference)/D(reference)
        assert abs(naive_first-1.1324564713690697)<1e-12
        eur_index=ql.Euribor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(c.eur3m))
        usd_index=ql.USDLibor(ql.Period(3,ql.Months),ql.YieldTermStructureHandle(c.usd3m))
        for p in c.pillars[4:]:
            tenor=ql.Period(p.key.rsplit('/',1)[1])
            schedule=ql.Schedule(reference,reference+tenor,ql.Period(3,ql.Months),cal,
                ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False)
            eur_leg=[ql.as_floating_rate_coupon(x) for x in ql.IborLeg([1.0],schedule,eur_index)]
            usd_leg=[ql.as_floating_rate_coupon(x) for x in ql.IborLeg([1.0],schedule,usd_index)]
            # Separate signed payment ledger: constant EUR principal and coupons;
            # reset USD principal out/in at every accrual boundary plus coupons.
            eur_payments=[(-1.0,reference),(1.0,schedule[-1])]
            usd_payments=[]
            spread_annuity=0.0
            for e_coupon,u_coupon in zip(eur_leg,usd_leg):
                start,end=e_coupon.accrualStartDate(),e_coupon.accrualEndDate()
                fixing=cal.advance(start,-2,ql.Days)
                assert cal.advance(fixing,2,ql.Days)==start
                reset_fx=c.spot_eur_usd*E(start)*D(reference)/(D(start)*E(reference))
                if start==reference:
                    assert abs(reset_fx-c.spot_eur_usd)<1e-15
                eur_payments.append((e_coupon.amount(),e_coupon.date()))
                usd_payments.extend(((-reset_fx,start),(reset_fx,end),
                                     (reset_fx*u_coupon.amount(),u_coupon.date())))
                spread_annuity+=e_coupon.accrualPeriod()*E(e_coupon.date())
            pv_eur=sum(amount*E(payment) for amount,payment in eur_payments)
            pv_usd=sum(amount*D(payment) for amount,payment in usd_payments)
            implied=(pv_usd/c.spot_eur_usd-pv_eur)/spread_annuity
            assert abs(implied-p.quote)<1e-12,p.key
    finally:
        ql.Settings.instance().evaluationDate=previous
        if previous_mode: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()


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
from ingot.adapters.market_inputs.exposure_usd_in_eur import ExposureUsdInEurSources,build_exposure_usd_in_eur_closure
p = Path(__import__("os").environ["INGOT_TEST_SOURCE_ROOT"]) / "pythonore/Examples/Input"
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


def test_source_owned_bundle_retains_standalone_dependency_economics(monkeypatch):
    from ingot.adapters.market_inputs.exposure_usd import (
        ExposureUsdSources, build_exposure_usd_closure,
    )
    from ingot.adapters.market_inputs import exposure_usd6m as tenor
    from ingot.adapters.market_inputs.exposure_usd_in_eur import _build_exposure_usd_and_cross_closure

    src = ExposureUsdSources(SOURCES.curveconfig, SOURCES.conventions, SOURCES.market, SOURCES.asof)
    standalone = build_exposure_usd_closure(src)
    cross_reference = build_exposure_usd_in_eur_closure(SOURCES)
    base, cross = _build_exposure_usd_and_cross_closure(SOURCES)
    assert base.curve_economic_signatures == standalone.curve_economic_signatures
    assert base.pillars == standalone.pillars
    assert base.rate_helper_cashflows == standalone.rate_helper_cashflows
    assert base.source_sha256 == cross.source_sha256 == standalone.source_sha256
    assert cross.pillars == cross_reference.pillars
    assert cross.usd_in_eur.nodes() == cross_reference.usd_in_eur.nodes()
    public = tenor.build_exposure_usd6m_closure(src, base=base, usd3m=cross.usd3m)
    def unexpected_build(*a, **k):
        pytest.fail('source-owned in-run dependency should not be rebuilt')
    monkeypatch.setattr(tenor, 'build_exposure_usd_closure', unexpected_build)
    internal = tenor._build_exposure_usd6m_from_source(src, base, cross.usd3m)
    assert internal.usd6m.nodes() == public.usd6m.nodes()
    assert internal.pillars == public.pillars
    assert internal.source_sha256 == public.source_sha256
