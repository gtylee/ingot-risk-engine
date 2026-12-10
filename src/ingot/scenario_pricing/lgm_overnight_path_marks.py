"""Exact event-grid conditional marks of simple compounded overnight coupons."""
from __future__ import annotations

from math import isfinite

import numpy as np

from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment


def validate_overnight_path_source(market, coupons, observed, treatment):
    """Daily exact history is a native event policy, not ORE update backfill."""
    if not coupons:
        if observed:
            raise ValueError("overnight history requires compiled overnight coupons")
        return
    if (market.conditional_curve_grid is not None or market.conditional_projection_curves
            or market.conditional_discount_curves):
        raise ValueError("native overnight paths do not support sampled ORE conditional curve grids")
    if treatment is not AsOfFixingTreatment.RESOLVED_AT_T0:
        raise ValueError("overnight coupons require native exact-event fixing treatment")
    if any(not isinstance(c, OvernightPathCoupon) for c in coupons):
        raise TypeError("compiled overnight path coupons required")
    asof = market.paths.grid.calendar_dates[0]
    dates = set(market.paths.grid.calendar_dates)
    required = {(c.index, d) for c in coupons if c.pay_date > asof
                for d in c.fixing_dates if d <= asof}
    if set(observed) != required or any(not isfinite(v) for v in observed.values()):
        raise ValueError("overnight historical fixings must exactly cover live source periods")
    for coupon in coupons:
        if coupon.pay_date <= asof:
            continue
        projection = market.projection_curves.get(coupon.index)
        if projection is None or projection.currency != coupon.currency:
            raise ValueError("overnight coupon requires its exact named index projection curve")
        if coupon.pay_date not in dates or any(d > asof and d not in dates for d in coupon.fixing_dates):
            raise ValueError("overnight fixing and payment events must be on the exact grid")


def compounded_coupon_amount(coupon, realized, remaining):
    """Resolved QL rate denominator and additive spread on the coupon clock."""
    scale = -coupon.notional*coupon.accrual if coupon.payer else coupon.notional*coupon.accrual
    return scale*(coupon.gearing*(realized*remaining-1.)/coupon.rate_accrual+coupon.spread)


def iter_overnight_path_contributions(coupons, dates, market, observed_fixings):
    """Accumulate released daily fixings once, then telescope future forecasts.

    For bounded native QL compounded coupons, at each event row the realized
    prefix uses the state at its fixing date and the unobserved suffix is a
    ratio of the current conditional projection discounts. This is QL
    conditional repricing of the coupon, not an additional convexity model.
    """
    asof = dates[0]
    # Per-coupon chronological prefix and next unresolved daily observation;
    # no [coupon, daily fixing, path] matrix is materialized.
    prefixes = []
    for coupon in coupons:
        i, prefix = 0, 1.
        if coupon.pay_date > asof:
            while i < len(coupon.weights) and coupon.fixing_dates[i] <= asof:
                prefix *= 1.+observed_fixings[coupon.index,coupon.fixing_dates[i]]*coupon.weights[i]
                i += 1
        prefixes.append((i,prefix))
    for row, valuation in enumerate(dates):
        # Same fixing identity can serve different overlapping coupons. This
        # cache is only for the newly released fixing events at this row.
        released = {}
        for n, coupon in enumerate(coupons):
            if coupon.pay_date <= valuation:
                prefixes[n] = (len(coupon.weights),1.)  # release expired prefix vector
                continue
            i,prefix = prefixes[n]
            while i < len(coupon.weights) and coupon.fixing_dates[i] <= valuation:
                fixing = coupon.fixing_dates[i]
                identity = (coupon.index, fixing, coupon.value_dates[i],
                            coupon.value_dates[i+1], coupon.weights[i])
                if identity not in released:
                    released[identity] = market.forward_rate(*identity)
                prefix = prefix*(1.+released[identity]*coupon.weights[i])
                i += 1
            prefixes[n] = (i,prefix)
            remaining = 1.
            if i < len(coupon.weights):
                curve = market.projection_curves[coupon.index].curve
                start = market.conditional_bond(coupon.currency, valuation, coupon.value_dates[i], curve=curve)
                end = market.conditional_bond(coupon.currency, valuation, coupon.value_dates[-1], curve=curve)
                remaining = start/end
            amount = compounded_coupon_amount(coupon,prefix,remaining)
            yield coupon,row,market.cashflow_mark(coupon.currency,amount,valuation,coupon.pay_date)
