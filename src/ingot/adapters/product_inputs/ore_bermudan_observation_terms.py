"""Shared native numerical rollback inputs for source physical Bermudan options."""
from __future__ import annotations

from ingot.lifecycle.exercise import ExerciseStyle, ExerciseSettlement
from ingot.products.bermudan_swaption import (
    _schedules, _rebates, _notice_dates, _fee_payment_dates,
)
from ingot.products.exercise_aware_swaption import _pricing_spec


def _is_physical_bermudan(item) -> bool:
    return (item.terms.style == ExerciseStyle.BERMUDAN
            and item.terms.settlement == ExerciseSettlement.PHYSICAL)


def _special_terms(item) -> bool:
    terms = item.terms
    return bool(terms.exercise_fees or terms.notice_period.length
                or (terms.mid_coupon_exercise and terms.style != ExerciseStyle.AMERICAN))


def native_wrapper_has_noncontractual_delivery(item) -> bool:
    """Identify terms requiring a native-wrapper delivery disclosure."""
    return _is_physical_bermudan(item) and _special_terms(item)


def native_observation_rollback_terms(item, *, calendar_resolver) -> dict:
    """Validate source-supported options and compile physical Bermudan terms."""
    if _is_physical_bermudan(item):
        return native_bermudan_rollback_terms(item, calendar_resolver=calendar_resolver)
    if _special_terms(item):
        raise ValueError("fee/notice lag or broken coupons require the native physical Bermudan lane")
    return {}


def native_bermudan_rollback_terms(item, *, calendar_resolver) -> dict:
    """Resolve identical source fee/notice terms for ordinary and scenario pricing.

    These arguments describe the unsigned option-holder continuation only.
    ORE's unexercised MultiLegOption handles rebates and partial coupons;
    its simulated OptionWrapper subsequently delivers a separate whole-coupon
    swap, without that conditional fee ledger. Do not reuse this mode as a
    contractual exercise cashflow policy.
    """
    terms = item.terms
    if not _is_physical_bermudan(item):
        raise ValueError("native fee/proration inputs require a physical Bermudan option")
    spec = _pricing_spec(
        item.underlying, terms, long=item.long,
        calendar_resolver=calendar_resolver, allow_mid_coupon=True,
    )
    if tuple(day.to_date() for day in _notice_dates(spec)) != terms.notice_dates:
        raise ValueError("resolved numerical notice dates differ from source lifecycle")
    rebates = ()
    if terms.exercise_fees:
        fixed, floating = _schedules(spec.underlying, allow_resolved=True)
        values, _ = _rebates(spec, fixed, floating)
        payment_dates = tuple(day.to_date() for day in _fee_payment_dates(spec))
        if payment_dates != terms.fee_payment_dates:
            raise ValueError("resolved numerical rebate dates differ from source fee settlements")
        rebates = tuple(zip(payment_dates, values, strict=True))
    return dict(
        notice_days=spec.notice_days, mid_coupon=terms.mid_coupon_exercise,
        notice_calendar=spec.notice_calendar, notice_convention=spec.notice_convention,
        rebates=rebates,
    )
