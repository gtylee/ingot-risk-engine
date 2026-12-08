"""ORE WeekendsOnly is not the all-days-business NullCalendar."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar as surface_calendar
from ingot.adapters.ore_fx_conventions import _calendar as fx_calendar, resolve_fx_value_date
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.capfloor.conventions import _calendar as capfloor_calendar
from ingot.cashflows.schedules import _calendar as schedule_calendar
from ingot.conventions.calendars import resolve_calendar
from ingot.conventions.indices import IndexOverrideSpec, _override_calendar, resolve_index_dates
from ingot.market.build import build_market_from_snapshot
from ingot.market.ql_conventions import _calendar as market_calendar, _source_calendar


@pytest.mark.parametrize("resolver", [market_calendar, fx_calendar, _override_calendar, surface_calendar, schedule_calendar, capfloor_calendar])
@pytest.mark.parametrize("token,expected", [
    ("WeekendsOnly", ql.Date(8, 12, 2026)),
    ("weekends only", ql.Date(8, 12, 2026)),
    ("Weekends", ql.Date(8, 12, 2026)),
    ("UNMAPPED", ql.Date(8, 12, 2026)),
    ("Null", ql.Date(6, 12, 2026)),
    ("NullCalendar", ql.Date(6, 12, 2026)),
])
def test_all_resolvers_distinguish_weekend_and_null_calendars(resolver, token, expected):
    friday = ql.Date(4, 12, 2026)
    assert resolver(token).advance(friday, 2, ql.Days, ql.Following) == expected


@pytest.mark.parametrize("resolver", [market_calendar, fx_calendar, _override_calendar, surface_calendar, schedule_calendar, capfloor_calendar])
def test_unknown_simple_calendar_remains_fail_closed(resolver):
    with pytest.raises(ValueError, match="unsupported.*calendar"):
        resolver("UNKNOWN_SOURCE_CALENDAR")


@pytest.mark.parametrize("resolver", [_source_calendar, fx_calendar, _override_calendar, surface_calendar])
def test_join_holidays_keeps_explicit_weekend_holidays(resolver):
    friday = ql.Date(4, 12, 2026)
    calendar = resolver("WeekendsOnly,NullCalendar")
    assert calendar.advance(friday, 2, ql.Days, ql.Following) == ql.Date(8, 12, 2026)


@pytest.mark.parametrize("token,expected", [
    ("WeekendsOnly", date(2026, 12, 8)), ("NullCalendar", date(2026, 12, 6)),
])
def test_source_index_override_preserves_explicit_calendar(token, expected):
    override = IndexOverrideSpec("GBP-LIBOR-3M", token, "A365F", 2, "Following", False)
    dates = resolve_index_dates(override.identifier, date(2026, 12, 4), override=override)
    assert dates.value_date == expected


def test_ordinary_fx_source_spot_roll_and_value_dates_skip_weekends(tmp_path):
    source = Path(__file__).resolve().parents[2] / "fixtures/fx_gbp_usd/Input"
    case = tmp_path / "Input"
    shutil.copytree(source, case)
    conventions = case / "conventions.xml"
    tree = ET.parse(conventions)
    for item in tree.getroot().findall("FX"):
        item.find("AdvanceCalendar").text = "WeekendsOnly"
    tree.write(conventions)
    request = read_request(case / "ore.xml")
    snapshot = load_market_snapshot(request)
    assert request.context.asof == date(2016, 2, 5)  # Friday
    market = build_market_from_snapshot(request, snapshot)
    tuesday = ql.Date(9, 2, 2016)
    sunday = ql.Date(7, 2, 2016)
    assert snapshot.fx_spots
    for pair, spot in snapshot.fx_spots.items():
        convention = snapshot.fx_spot_conventions[pair]
        assert resolve_fx_value_date(request.context.asof, convention) == date(2016, 2, 9)
        base, quote = (market.discount_curves[ccy] for ccy in pair)
        expected = spot * quote.discount(tuesday) / base.discount(tuesday)
        erroneous = spot * quote.discount(sunday) / base.discount(sunday)
        assert market.fx_spots_asof[pair] == pytest.approx(expected, abs=1e-14, rel=0.)
        assert abs(expected - erroneous) > 1e-10



@pytest.mark.parametrize("resolver", [resolve_calendar, schedule_calendar, market_calendar, capfloor_calendar])
@pytest.mark.parametrize("alias", ["JP", "JPY", "JPTO", "JPN", "Japan"])
def test_shared_japanese_calendar_aliases_preserve_holidays(resolver, alias):
    expected = ql.Japan()
    actual = resolver(alias)
    d = ql.Date(9, ql.February, 2024)
    # National Foundation Day is observed Monday, not a TARGET holiday.
    assert actual.name() == expected.name()
    assert actual.advance(d, 1, ql.Days) == expected.advance(d, 1, ql.Days)
    assert actual.advance(d, 1, ql.Days) == ql.Date(13, ql.February, 2024)


@pytest.mark.parametrize("resolver", [_source_calendar, schedule_calendar, market_calendar, capfloor_calendar])
def test_shared_joint_calendar_keeps_selected_holidays(resolver):
    expected = ql.JointCalendar([ql.Japan(), ql.TARGET()], ql.JoinHolidays)
    actual = resolver("JoinBusinessDays(JP,TARGET)")
    assert actual.name() == expected.name()
    assert not actual.isBusinessDay(ql.Date(12, ql.February, 2024))


def test_shared_calendar_rejects_unknown_and_does_not_infer_currency():
    assert resolve_calendar("") is None
    assert resolve_calendar("JP,INVALID") is None
    assert resolve_calendar("NOT_A_CALENDAR") is None


def test_fx_settlement_uses_shared_explicit_eur_and_zub_aliases():
    from ingot.market_types import FXSpotConventionSpec
    # Swiss national holiday August 1 (not a TARGET holiday): two settlement
    # business days from Wed Jul 31 are Fri Aug 2 and Mon Aug 5.
    spec = FXSpotConventionSpec("EUR-CHF", ("EUR", "CHF"), 2, "EUR,ZUB", 10000.)
    assert resolve_fx_value_date(date(2024, 7, 31), spec) == date(2024, 8, 5)
    assert fx_calendar("EUR").name() == ql.TARGET().name()
    assert fx_calendar("ZUB").name() == ql.Switzerland().name()
    assert fx_calendar("SEK").name() == ql.Sweden().name()
    assert fx_calendar("").name() == ql.NullCalendar().name()
    with pytest.raises(ValueError, match="unsupported FX advance calendar"):
        fx_calendar("EUR,NOT_A_CALENDAR")
