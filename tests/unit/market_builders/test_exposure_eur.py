
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_eur import (
    ExposureEurSourceError, ExposureEurSources, build_exposure_eur_closure,
)
from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import read_quotes
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows

RAW = PYTHONORE_ROOT / 'Examples/Input'
SOURCES = ExposureEurSources(RAW/'curveconfig.xml',RAW/'conventions.xml',RAW/'market_20160205.txt')


def test_pinned_source_curve_selection_dates_and_residuals():
    result = build_exposure_eur_closure(SOURCES)
    assert result.asof == date(2016,2,5)
    assert [p.segment for p in result.pillars].count('Deposit') == 5
    assert [p.segment for p in result.pillars].count('OIS') == 31
    assert [p.segment for p in result.pillars].count('FRA') == 8
    assert [p.segment for p in result.pillars].count('Swap') == 15
    assert len(result.pillars) == len({p.key for p in result.pillars}) == 59
    assert result.quote_key_sha256 == '4e53f85b8cbdfe68ed0b19472200c3b2a0122af1172f2046854ea635520e8f64'
    assert dict(result.source_sha256) == {name:sha256(getattr(SOURCES,name).read_bytes()).hexdigest() for name in ('curveconfig','conventions','market')}
    quotes = {}
    for line in SOURCES.market.read_text().splitlines():
        parts = line.split()
        if len(parts)==3 and parts[0]=='20160205': quotes[parts[1]]=float(parts[2])
    for p in result.pillars:
        assert p.quote == quotes[p.key]
        assert abs(p.residual) < 6e-12
    assert result.pillars[0].maturity == date(2016,2,8)
    assert result.pillars[1].maturity == date(2016,2,17)
    assert result.pillars[32].maturity == date(2016,2,16)
    assert result.pillars[-1].maturity == date(2066,2,9)
    # Source selects EUR1D to discount EUR3M swaps; projection differs.
    assert abs(result.eur1d.discount(ql.Date(9,2,2026))-result.eur3m.discount(ql.Date(9,2,2026))) > 1e-5


def test_live_helper_cashflows_preserve_eur_roles_and_quotes():
    result = build_exposure_eur_closure(SOURCES)
    groups = result.rate_helper_cashflows
    assert len(groups) == 59
    assert sum(len(group.cashflows) for group in groups) == 1_495
    assert Counter(group.helper_type for group in groups) == {
        "Deposit": 5, "OIS": 31, "FRA": 8, "Swap": 15,
    }
    assert {(group.curve_id, group.quote_key) for group in groups} == {
        (pillar.curve, pillar.key) for pillar in result.pillars
    }
    assert all(group.base_currency == "EUR"
               and dict(group.fx_rates_to_base) == {"EUR": 1.0}
               and all(row.currency == "EUR" for row in group.cashflows)
               for group in groups)

    # EUR3M swaps project on EUR3M but the configured EUR1D curve discounts.
    for group in groups:
        if group.curve_id != "EUR3M" or group.helper_type != "Swap":
            continue
        for row in group.cashflows:
            pay_date = ql.Date(row.pay_date.day, row.pay_date.month, row.pay_date.year)
            assert row.discount_factor == pytest.approx(result.eur1d.discount(pay_date), abs=1e-14)
        sample = group.cashflows[0]
        pay_date = ql.Date(sample.pay_date.day, sample.pay_date.month, sample.pay_date.year)
        assert abs(sample.discount_factor - result.eur3m.discount(pay_date)) > 1e-8


def test_resolved_swap_quote_change_recalibrates_curve_and_cashflows():
    result = build_exposure_eur_closure(SOURCES)
    request = SimpleNamespace(curve_config_file=SOURCES.curveconfig,
                               conventions_file=SOURCES.conventions)
    spec = resolve_curve_specs(request, {"EUR1D", "EUR3M"})["EUR3M"]
    quote_ids = {item.quote_id for item in spec.quote_specs}
    quotes = read_quotes(SOURCES.market.read_bytes(), quote_ids, SOURCES.asof)
    target = next(key for key in quotes
                  if key.startswith("IR_SWAP/") and key.endswith("/2Y"))
    quotes[target] += 0.0001

    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_at_par = ql.IborCoupon.usingAtParCoupons()
    settings.evaluationDate = ql.Date.from_date(SOURCES.asof)
    ql.IborCoupon.createAtParCoupons()
    try:
        changed = build_helper_curve_with_cashflows(
            SOURCES.asof, spec, quotes, dependency_curves={"EUR1D": result.eur1d},
        )
    finally:
        settings.evaluationDate = previous_date
        if previous_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()

    changed_pillar = next(pillar for pillar in changed.pillars if pillar.quote_key == target)
    baseline_pillar = next(pillar for pillar in result.pillars if pillar.key == target)
    assert changed_pillar.quote == quotes[target] == baseline_pillar.quote + 0.0001
    at = ql.Date(9, 2, 2026)
    assert changed.curve.discount(at) != result.eur3m.discount(at)
    changed_group = next(group for group in changed.cashflows if group.quote_key == target)
    baseline_group = next(group for group in result.rate_helper_cashflows if group.quote_key == target)
    assert changed_group.cashflows != baseline_group.cashflows


def test_independent_cashflow_repricing_all_quotes():
    c = build_exposure_eur_closure(SOURCES)
    cal=ql.TARGET(); today=ql.Date(5,2,2016); spot=cal.advance(today,2,ql.Days)
    for p in c.pillars:
        if p.curve=='EUR1D':
            if p.segment=='Deposit':
                end=cal.advance(today,1,ql.Days)
                rate=(c.eur1d.discount(today)/c.eur1d.discount(end)-1)/ql.Actual360().yearFraction(today,end)
            else:
                tenor=ql.Period(p.key.rsplit('/',1)[1]); end=spot+tenor
                schedule=list(ql.Schedule(spot,end,ql.Period(1,ql.Years),cal,ql.Following,ql.Following,ql.DateGeneration.Backward,False))
                annuity=sum(ql.Actual360().yearFraction(a,b)*c.eur1d.discount(cal.advance(b,1,ql.Days)) for a,b in zip(schedule[:-1],schedule[1:]))
                floating=sum((c.eur1d.discount(a)/c.eur1d.discount(b)-1)*c.eur1d.discount(cal.advance(b,1,ql.Days)) for a,b in zip(schedule[:-1],schedule[1:]))
                rate=floating/annuity
        elif p.segment=='Deposit':
            tenor=ql.Period(p.key.rsplit('/',1)[1]); index=ql.Euribor(tenor)
            start=cal.advance(today,2,ql.Days)
            end=cal.advance(start,tenor,index.businessDayConvention(),index.endOfMonth())
            rate=(c.eur3m.discount(start)/c.eur3m.discount(end)-1)/index.dayCounter().yearFraction(start,end)
        elif p.segment=='FRA':
            start=cal.advance(spot,ql.Period(p.key.split('/')[-2]),ql.ModifiedFollowing)
            end=cal.advance(start,ql.Period(3,ql.Months),ql.ModifiedFollowing)
            rate=(c.eur3m.discount(start)/c.eur3m.discount(end)-1)/ql.Actual360().yearFraction(start,end)
        else:
            years=int(p.key.rsplit('/',1)[1][:-1]); end=spot+ql.Period(years,ql.Years)
            fixed=list(ql.Schedule(spot,end,ql.Period(1,ql.Years),cal,ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False))
            floating_dates=list(ql.Schedule(spot,end,ql.Period(3,ql.Months),cal,ql.ModifiedFollowing,ql.ModifiedFollowing,ql.DateGeneration.Backward,False))
            annuity=sum(ql.Thirty360(ql.Thirty360.BondBasis).yearFraction(a,b)*c.eur1d.discount(b) for a,b in zip(fixed[:-1],fixed[1:]))
            floating=sum((c.eur3m.discount(a)/c.eur3m.discount(b)-1)*c.eur1d.discount(b) for a,b in zip(floating_dates[:-1],floating_dates[1:]))
            rate=floating/annuity
        assert abs(rate-p.quote) < 6e-12,p.key


def test_rejects_unpinned_source_and_wrong_date(tmp_path):
    market=tmp_path/'market.txt'
    market.write_bytes(SOURCES.market.read_bytes().replace(b'20160205 MM/RATE/EUR/0D/1D',b'20160205 MM/RATE/EUR/0D/2D'))
    with pytest.raises(ExposureEurSourceError,match='differs from pinned'):
        build_exposure_eur_closure(ExposureEurSources(SOURCES.curveconfig,SOURCES.conventions,market))
    with pytest.raises(ExposureEurSourceError,match='pinned'):
        build_exposure_eur_closure(ExposureEurSources(SOURCES.curveconfig,SOURCES.conventions,SOURCES.market,date(2016,2,8)))


def test_hostile_global_date_coupon_mode_and_fixings():
    code='''
from pathlib import Path
import QuantLib as ql
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources,build_exposure_eur_closure
p = Path(__import__("os").environ["INGOT_TEST_SOURCE_ROOT"]) / "pythonore/Examples/Input"
s=ExposureEurSources(p/'curveconfig.xml',p/'conventions.xml',p/'market_20160205.txt')
a=build_exposure_eur_closure(s)
ql.Settings.instance().evaluationDate=ql.Date(1,1,2025)
ql.IborCoupon.createIndexedCoupons()
ql.Euribor(ql.Period(3,ql.Months)).addFixing(ql.Date(5,2,2016),0.9,True)
ql.Eonia().addFixing(ql.Date(5,2,2016),0.9,True)
b=build_exposure_eur_closure(s)
assert ql.Settings.instance().evaluationDate==ql.Date(1,1,2025)
assert not ql.IborCoupon.usingAtParCoupons()
for name in ('eur1d','eur3m'):
    left,right=getattr(a,name),getattr(b,name)
    assert left.dates()==right.dates()
    assert left.discounts()==right.discounts()
    assert left.discount(ql.Date(9,2,2066))==right.discount(ql.Date(9,2,2066))
'''
    completed=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True)
    assert completed.returncode==0,completed.stderr


def test_all_pillar_dates_follow_source_calendars():
    c=build_exposure_eur_closure(SOURCES)
    cal=ql.TARGET(); today=ql.Date(5,2,2016); spot=cal.advance(today,2,ql.Days)
    dated=lambda d:date(d.year(),d.month(),d.dayOfMonth())
    for p in c.pillars:
        if p.curve=='EUR1D' and p.segment=='Deposit':
            expected=cal.advance(today,1,ql.Days)
        elif p.segment=='OIS':
            maturity=cal.adjust(spot+ql.Period(p.key.rsplit('/',1)[1]),ql.Following)
            expected=cal.advance(maturity,1,ql.Days)
        elif p.segment=='Deposit':
            tenor=ql.Period(p.key.rsplit('/',1)[1]); index=ql.Euribor(tenor)
            expected=cal.advance(spot,tenor,index.businessDayConvention(),index.endOfMonth())
        elif p.segment=='FRA':
            start=cal.advance(spot,ql.Period(p.key.split('/')[-2]),ql.ModifiedFollowing)
            expected=cal.advance(start,ql.Period(3,ql.Months),ql.ModifiedFollowing)
        else:
            years=int(p.key.rsplit('/',1)[1][:-1])
            expected=cal.adjust(spot+ql.Period(years,ql.Years),ql.ModifiedFollowing)
        assert p.maturity==dated(expected),p.key
