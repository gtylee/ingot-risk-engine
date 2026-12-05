from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql
import pytest

from ingot.market_builders.exposure_usd import (
    ExposureUsdSourceError, ExposureUsdSources, build_exposure_usd_closure,
)


RAW = Path('/private/tmp/pythonore-e2dff507c/Examples/Input')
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
    assert result.pillars[20].maturity == date(2016, 2, 18)
    assert result.pillars[28].maturity == date(2018, 2, 9)
    assert result.pillars[-1].maturity == date(2046, 2, 9)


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
