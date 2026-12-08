"""QuantLib leg construction shared by callable-swap pricing and lifecycle.

Use the resolved schedule to let QuantLib attach the correct Actual/Actual
reference periods. Recomputing ``yearFraction(start, end)`` alone loses those
periods for irregular coupons and can change cash amounts.
"""
from __future__ import annotations

import QuantLib as ql


def build_nonstandard_swap(underlying, fixed_schedule, floating_schedule, *,
                           index=None, forwarding_curve=None, payer=None):
    """Build the exact QL fixed/Ibor legs from a resolved underlying.

    ``payer`` controls the constructed swap direction independently of the
    source swap. CallableSwap uses the source legs for its live swap but may
    reverse them for its long option leg.
    """
    if fixed_schedule is None or floating_schedule is None:
        raise ValueError("resolved fixed and floating schedules are required")
    u = underlying
    fixed_rates = u.fixed_rates or (u.fixed_rate,) * len(u.fixed_notionals)
    gearings = u.floating_gearings or (1.0,) * len(u.floating_notionals)
    spreads = u.floating_spreads or (0.0,) * len(u.floating_notionals)
    fixed_dc = u.fixed_day_counter or ql.Thirty360(ql.Thirty360.BondBasis)
    floating_dc = u.floating_day_counter or ql.Actual360()
    payment = u.payment_convention if u.payment_convention is not None else ql.ModifiedFollowing
    selected_index = index or u.index
    if forwarding_curve is not None:
        selected_index = u.index.clone(forwarding_curve)
    selected_payer = u.payer if payer is None else payer
    if not isinstance(selected_payer, bool):
        raise ValueError("swap payer direction must be explicitly resolved")
    return ql.NonstandardSwap(
        ql.VanillaSwap.Payer if selected_payer else ql.VanillaSwap.Receiver,
        list(u.fixed_notionals), list(u.floating_notionals), fixed_schedule,
        list(fixed_rates), fixed_dc, floating_schedule, selected_index,
        list(gearings), list(spreads), floating_dc, False, False, payment,
    )


def coupon_legs(swap):
    """Return QL coupon objects, rejecting any non-coupon cashflow."""
    legs = []
    for leg in (swap.fixedLeg(), swap.floatingLeg()):
        coupons = []
        for cashflow in leg:
            coupon = ql.as_coupon(cashflow)
            if coupon is None:
                raise ValueError("callable swap legs must contain resolved QL coupons")
            coupons.append(coupon)
        legs.append(tuple(coupons))
    return tuple(legs)


def option_underlying_payer(source_payer: bool, *, long: bool,
                            reverse_legs_for_long: bool = False) -> bool:
    """Resolve the option leg direction separately from its live source swap."""
    if not isinstance(source_payer, bool) or not isinstance(long, bool):
        raise ValueError("source payer and option position must be explicit booleans")
    if not isinstance(reverse_legs_for_long, bool):
        raise ValueError("long-option leg reversal rule must be explicit")
    return not source_payer if long and reverse_legs_for_long else source_payer


__all__ = ["build_nonstandard_swap", "coupon_legs", "option_underlying_payer"]
