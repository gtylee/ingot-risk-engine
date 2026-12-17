from datetime import date
import subprocess
import sys

import QuantLib as ql
import pytest

from ingot.conventions.calendar_adjustments import applied_calendar_adjustments
from ingot.conventions.calendars import resolve_calendar


def _day(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _assert_a_b_a_restoration():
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


def _assert_failure_restoration():
    target = resolve_calendar("TARGET")
    day = _day(date(2016, 3, 1))
    assert target.isBusinessDay(day)
    adjustments = (("TARGET", ("2016-03-01",), ()),
                   ("unknown-calendar", (), ("2016-03-02",)))
    with pytest.raises(ValueError, match="unsupported calendar adjustment"):
        with applied_calendar_adjustments(adjustments):
            pytest.fail("the unsupported calendar should fail before entering the context")
    assert target.isBusinessDay(day)


def _in_calendar_worker(assertion):
    code = (
        "from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker\n"
        f"from tests.unit.conventions.test_calendar_adjustments import {assertion}\n"
        f"with _isolated_cli_calendar_worker(): {assertion}()\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_calendar_adjustment_a_b_a_restores_shared_target_calendar():
    _in_calendar_worker("_assert_a_b_a_restoration")


def test_calendar_adjustment_restores_shared_state_after_failure():
    _in_calendar_worker("_assert_failure_restoration")


def test_effective_calendar_adjustment_refused_in_process():
    target, day = ql.TARGET(), _day(date(2016, 3, 1))
    original = (tuple(target.addedHolidays()), tuple(target.removedHolidays()))
    assert target.isBusinessDay(day)
    with pytest.raises(ValueError, match="requires the isolated ordinary CLI"):
        with applied_calendar_adjustments((("TARGET", ("2016-03-01",), ()),)):
            pytest.fail("in-process calendar mutation was allowed")
    assert target.isBusinessDay(day)
    assert original == (tuple(target.addedHolidays()), tuple(target.removedHolidays()))
