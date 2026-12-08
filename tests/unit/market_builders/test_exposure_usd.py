
from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSourceError, ExposureUsdSources, build_exposure_usd_closure,
)


RAW = PYTHONORE_ROOT / 'Examples/Input'
SOURCES = ExposureUsdSources(RAW/'curveconfig.xml', RAW/'conventions.xml', RAW/'market_20160205.txt')


def test_pinned_source_hashes_quotes_pillars_and_residuals():
    result = build_exposure_usd_closure(SOURCES)
    assert result.asof == date(2016, 2, 5)
    assert [p.segment for p in result.pillars].count('Deposit') == 5
    assert [p.segment for p in result.pillars].count('OIS') == 19
    assert [p.segment for p in result.pillars].count('FRA') == 4
    assert [p.segment for p in result.pillars].count('Swap') == 14
    assert len({p.key for p in result.pillars}) == 42
    assert result.quote_key_sha256 == 'bee56c25baa83b110b20ab533ab49b9eeb37a51937a48478cabc3e95cb5fb6b3'
    assert dict(result.source_sha256) == {name: sha256(getattr(SOURCES,name).read_bytes()).hexdigest() for name in ('curveconfig','conventions','market')}
    raw_quotes = {}
    for line in SOURCES.market.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == '20160205':
            raw_quotes[fields[1]] = float(fields[2])
    for p in result.pillars:
        assert p.quote == raw_quotes[p.key]
        assert abs(p.residual) < 2e-12
    assert result.pillars[0].maturity == date(2016, 2, 8)
    assert result.pillars[1].maturity == date(2016, 3, 11)
    assert result.pillars[20].maturity == date(2016, 2, 16)
    assert result.pillars[28].maturity == date(2018, 2, 9)
    assert result.pillars[-1].maturity == date(2046, 2, 9)


def test_live_helper_cashflows_preserve_usd_roles_and_quotes():
    result = build_exposure_usd_closure(SOURCES)
    groups = result.rate_helper_cashflows
    assert len(groups) == 42
    assert sum(len(group.cashflows) for group in groups) == 1_263
    assert Counter(group.helper_type for group in groups) == {
        "Deposit": 5, "OIS": 19, "FRA": 4, "Swap": 14,
    }
    assert {(group.curve_id, group.quote_key) for group in groups} == {
        (pillar.curve, pillar.key) for pillar in result.pillars
    }
    assert all(group.base_currency == "USD"
               and dict(group.fx_rates_to_base) == {"USD": 1.0}
               and all(row.currency == "USD" for row in group.cashflows)
               for group in groups)

    # USD3M swaps project on USD3M but the configured USD1D curve discounts.
    for group in groups:
        if group.curve_id != "USD3M" or group.helper_type != "Swap":
            continue
        for row in group.cashflows:
            pay_date = ql.Date(row.pay_date.day, row.pay_date.month, row.pay_date.year)
            assert row.discount_factor == pytest.approx(result.usd1d.discount(pay_date), abs=1e-14)
        sample = group.cashflows[0]
        pay_date = ql.Date(sample.pay_date.day, sample.pay_date.month, sample.pay_date.year)
        assert abs(sample.discount_factor - result.usd3m.discount(pay_date)) > 1e-8


def test_independent_short_deposit_and_forward_checks():
    result = build_exposure_usd_closure(SOURCES)
    d = lambda x: ql.Date(x.day, x.month, x.year)
    # Date and ACT/360 accrual from index calendar, not helper.impliedQuote.
    fed = ql.FedFunds()
    start = d(date(2016, 2, 5))
    end = fed.fixingCalendar().advance(start, ql.Period(1, ql.Days))
    alpha = fed.dayCounter().yearFraction(start, end)
    rate = (result.usd1d.discount(start) / result.usd1d.discount(end) - 1) / alpha
    assert abs(rate - result.pillars[0].quote) < 2e-12
    libor = ql.USDLibor(ql.Period(3, ql.Months))
    spot = libor.fixingCalendar().advance(start, libor.fixingDays(), ql.Days)
    end = libor.fixingCalendar().advance(spot, ql.Period(3, ql.Months), libor.businessDayConvention())
    alpha = libor.dayCounter().yearFraction(spot, end)
    rate = (result.usd3m.discount(spot) / result.usd3m.discount(end) - 1) / alpha
    assert abs(rate - result.pillars[23].quote) < 2e-12
    # The projection curve differs from the USD1D discount curve at 3M.
    assert abs(result.usd3m.discount(end) - result.usd1d.discount(end)) > 1e-5


def test_rejects_unpinned_quote_and_wrong_asof(tmp_path):
    changed = tmp_path/'market.txt'
    changed.write_bytes(SOURCES.market.read_bytes().replace(b'20160205 MM/RATE/USD/0D/1D 0.00448', b'20160205 MM/RATE/USD/0D/1D 0.00449'))
    with pytest.raises(ExposureUsdSourceError, match='differs from pinned'):
        build_exposure_usd_closure(ExposureUsdSources(SOURCES.curveconfig,SOURCES.conventions,changed))
    with pytest.raises(ExposureUsdSourceError, match='pinned'):
        build_exposure_usd_closure(ExposureUsdSources(SOURCES.curveconfig,SOURCES.conventions,SOURCES.market,date(2016,2,8)))


def test_source_convention_schedule_dates():
    result = build_exposure_usd_closure(SOURCES)
    us = ql.UnitedStates(ql.UnitedStates.Settlement)
    overnight_calendar = ql.FedFunds().fixingCalendar()
    spot = overnight_calendar.advance(ql.Date(5, 2, 2016), 2, ql.Days)
    d = lambda x: date(x.year(), x.month(), x.dayOfMonth())
    for pillar in result.pillars:
        if pillar.segment == 'OIS':
            tenor = pillar.key.rsplit('/',1)[1]
            years, months = 0, 0
            import re
            for number, unit in re.findall(r'(\d+)([YM])', tenor):
                if unit == 'Y': years += int(number)
                else: months += int(number)
            maturity = overnight_calendar.adjust(spot + ql.Period(12*years+months, ql.Months), ql.Following)
            payment = overnight_calendar.advance(maturity, 2, ql.Days)
            assert pillar.maturity == d(payment)
        elif pillar.segment == 'Swap':
            years = int(pillar.key.rsplit('/',1)[1][:-1])
            assert pillar.maturity == d(us.adjust(spot + ql.Period(years, ql.Years), ql.ModifiedFollowing))


def test_all_instruments_reprice_from_cashflow_schedules():
    result = build_exposure_usd_closure(SOURCES)
    today = ql.Date(5, 2, 2016)
    overnight = ql.FedFunds()
    libor = ql.USDLibor(ql.Period(3, ql.Months))
    on_cal = overnight.fixingCalendar()
    libor_cal = libor.fixingCalendar()
    swap_cal = ql.JointCalendar(ql.UnitedStates(ql.UnitedStates.Settlement),
                                ql.UnitedKingdom(ql.UnitedKingdom.Exchange))
    on_spot = on_cal.advance(today, 2, ql.Days)
    libor_spot = libor_cal.advance(today, 2, ql.Days)
    for p in result.pillars:
        if p.curve == 'USD1D' and p.segment == 'Deposit':
            end = on_cal.advance(today, 1, ql.Days)
            accrual = overnight.dayCounter().yearFraction(today, end)
            calculated = (result.usd1d.discount(today)/result.usd1d.discount(end)-1)/accrual
        elif p.segment == 'OIS':
            tenor = p.key.rsplit('/', 1)[1]
            import re
            months = sum(int(n)*(12 if u == 'Y' else 1) for n,u in re.findall(r'(\d+)([YM])', tenor))
            end = on_spot + ql.Period(months, ql.Months)
            schedule = ql.Schedule(on_spot, end, ql.Period(1, ql.Years), on_cal,
                                   ql.Following, ql.Following, ql.DateGeneration.Backward, False)
            annuity = 0.0
            floating = 0.0
            for start, finish in zip(list(schedule)[:-1], list(schedule)[1:]):
                pay = on_cal.advance(finish, 2, ql.Days)
                df = result.usd1d.discount(pay)
                annuity += ql.Actual360().yearFraction(start, finish)*df
                floating += (result.usd1d.discount(start)/result.usd1d.discount(finish)-1)*df
            calculated = floating/annuity
        elif p.segment in ('Deposit', 'FRA'):
            if p.segment == 'Deposit':
                tenor = ql.Period(p.key.rsplit('/', 1)[1])
                index = ql.USDLibor(tenor)
                start = index.fixingCalendar().advance(today, 2, ql.Days)
                finish = index.fixingCalendar().advance(start, tenor, index.businessDayConvention(), index.endOfMonth())
            else:
                forward = p.key.split('/')[-2]
                months = int(forward[:-1])*(12 if forward.endswith('Y') else 1)
                start = libor_cal.advance(libor_spot, ql.Period(months, ql.Months), libor.businessDayConvention())
                finish = libor_cal.advance(start, ql.Period(3, ql.Months), libor.businessDayConvention())
                index = libor
            accrual = index.dayCounter().yearFraction(start, finish)
            calculated = (result.usd3m.discount(start)/result.usd3m.discount(finish)-1)/accrual
        else:
            years = int(p.key.rsplit('/',1)[1][:-1])
            end = libor_spot + ql.Period(years, ql.Years)
            fixed = ql.Schedule(libor_spot, end, ql.Period(6, ql.Months), swap_cal,
                                ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
            floating_schedule = ql.Schedule(libor_spot, end, ql.Period(3, ql.Months), swap_cal,
                                ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
            annuity = sum(ql.Thirty360(ql.Thirty360.USA).yearFraction(start, finish)*result.usd1d.discount(finish)
                          for start,finish in zip(list(fixed)[:-1], list(fixed)[1:]))
            floating = sum((result.usd3m.discount(start)/result.usd3m.discount(finish)-1)*result.usd1d.discount(finish)
                           for start,finish in zip(list(floating_schedule)[:-1], list(floating_schedule)[1:]))
            calculated = floating/annuity
        assert abs(calculated-p.quote) < 2e-12, p.key


def test_ambient_globals_cannot_change_fixed_curves():
    import subprocess
    import sys
    code = """
from pathlib import Path
import QuantLib as ql
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
p = Path(__import__("os").environ["INGOT_TEST_SOURCE_ROOT"]) / "pythonore/Examples/Input"
s = ExposureUsdSources(p/'curveconfig.xml', p/'conventions.xml', p/'market_20160205.txt')
a = build_exposure_usd_closure(s)
ql.Settings.instance().evaluationDate = ql.Date(1, 1, 2025)
ql.IborCoupon.createIndexedCoupons()
ql.USDLibor(ql.Period(3, ql.Months)).addFixing(ql.Date(5, 2, 2016), 0.9, True)
ql.FedFunds().addFixing(ql.Date(5, 2, 2016), 0.9, True)
b = build_exposure_usd_closure(s)
assert ql.Settings.instance().evaluationDate == ql.Date(1, 1, 2025)
assert not ql.IborCoupon.usingAtParCoupons()
for name in ('usd1d','usd3m'):
    left, right = getattr(a,name), getattr(b,name)
    assert left.dates() == right.dates()
    assert left.discounts() == right.discounts()
    assert left.discount(ql.Date(9, 2, 2046)) == right.discount(ql.Date(9, 2, 2046))
"""
    completed = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
