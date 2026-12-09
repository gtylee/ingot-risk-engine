"""Actual QuantLib shared calendar amendments change reuse identity."""
import QuantLib as ql

from ingot.conventions.runtime import quantlib_runtime_identity


def test_shared_primitive_calendars_and_hidden_libor_financial_centres():
    before = quantlib_runtime_identity()
    # USD LIBOR exposes a London fixing calendar, not its US LiborImpact
    # financial centre calendar. Both are real shared primitive variants.
    for calendar in (ql.UnitedKingdom(ql.UnitedKingdom.Exchange),
                     ql.UnitedStates(ql.UnitedStates.LiborImpact),
                     ql.UnitedStates(ql.UnitedStates.SOFR)):
        day = ql.Date(2, ql.April, 2025)
        assert calendar.isBusinessDay(day)
        try:
            calendar.addHoliday(day)
            assert quantlib_runtime_identity() != before
        finally:
            calendar.removeHoliday(day)
        assert quantlib_runtime_identity() == before
    removed_calendar = ql.TARGET()
    holiday = ql.Date(25, ql.December, 2025)
    try:
        removed_calendar.removeHoliday(holiday)
        assert quantlib_runtime_identity() != before
    finally:
        removed_calendar.addHoliday(holiday)
    assert quantlib_runtime_identity() == before


def test_global_ql_flags_but_not_scoped_evaluation_date_change_identity():
    before = quantlib_runtime_identity()
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    old_reference = settings.includeReferenceDateEvents
    old_today = settings.includeTodaysCashFlows
    old_historic = settings.enforcesTodaysHistoricFixings
    at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date(7, ql.June, 2025)
        assert quantlib_runtime_identity() == before
        settings.includeReferenceDateEvents = not old_reference
        assert quantlib_runtime_identity() != before
        settings.includeReferenceDateEvents = old_reference
        settings.includeTodaysCashFlows = not old_today
        assert quantlib_runtime_identity() != before
        settings.includeTodaysCashFlows = old_today
        settings.enforcesTodaysHistoricFixings = not old_historic
        assert quantlib_runtime_identity() != before
        settings.enforcesTodaysHistoricFixings = old_historic
        (ql.IborCoupon.createIndexedCoupons if at_par else ql.IborCoupon.createAtParCoupons)()
        assert quantlib_runtime_identity() != before
    finally:
        settings.evaluationDate = old
        settings.includeReferenceDateEvents = old_reference
        settings.includeTodaysCashFlows = old_today
        settings.enforcesTodaysHistoricFixings = old_historic
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()
    assert quantlib_runtime_identity() == before
