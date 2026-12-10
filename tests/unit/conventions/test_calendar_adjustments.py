from datetime import date

import QuantLib as ql
import pytest

from ingot.conventions.calendar_adjustments import applied_calendar_adjustments
from ingot.conventions.calendars import resolve_calendar


def _day(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def test_calendar_adjustment_a_b_a_restores_shared_target_calendar():
    target = resolve_calendar("TARGET")
    day = _day(date(2016, 3, 1))
    assert target.isBusinessDay(day)
    holiday = (("TARGET", ("2016-03-01",), ()),)
    business = (("TARGET", (), ("2016-03-01",)),)
    with applied_calendar_adjustments(holiday):
        assert not target.isBusinessDay(day)
    with applied_calendar_adjustments(business):
        assert target.isBusinessDay(day)
    with applied_calendar_adjustments(holiday):
        assert not target.isBusinessDay(day)
    assert target.isBusinessDay(day)


def test_calendar_adjustment_restores_shared_state_after_failure():
    target = resolve_calendar("TARGET")
    day = _day(date(2016, 3, 1))
    assert target.isBusinessDay(day)
    adjustments = (("TARGET", ("2016-03-01",), ()),
                   ("unknown-calendar", (), ("2016-03-02",)))
    with pytest.raises(ValueError, match="unsupported calendar adjustment"):
        with applied_calendar_adjustments(adjustments):
            pytest.fail("the unsupported calendar should fail before entering the context")
    assert target.isBusinessDay(day)
