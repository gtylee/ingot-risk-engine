"""Shared native swap-leg schedule materialization."""
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.registry import IndexConventionRegistry


def native_swap_schedule(leg, conventions: IndexConventionRegistry = IndexConventionRegistry()) -> ScheduleTerms:
    return ScheduleTerms(
        start=leg.start, end=leg.end, tenor=leg.tenor, calendar=leg.calendar,
        convention=leg.convention, term_convention=leg.term_convention,
        rule=leg.schedule_rule, end_of_month=leg.end_of_month,
        payment_lag=leg.payment_lag, payment_calendar=leg.payment_calendar,
        payment_convention=leg.payment_convention or leg.convention,
        coupon_day_count=leg.day_count, notional=leg.notional, payer=leg.payer,
        fixed_rate=leg.fixed_rate if leg.leg_type == "fixed" else None,
        index_name=leg.index if leg.leg_type == "float" else None,
        index_override=conventions.override(leg.index) if leg.leg_type == "float" else None,
        spread=leg.spread,
        fixing_days=leg.fixing_days if leg.fixing_days_explicit else None,
        first_date=leg.first_date, next_to_last_date=leg.next_to_last_date,
    )
