"""Exact event-grid conditional marks of simple compounded overnight coupons."""
from __future__ import annotations

from datetime import timedelta
from math import isfinite, sqrt

import numpy as np
import QuantLib as ql

from ingot.cashflows.native_path_book import OvernightOptionletPathCoupon, OvernightPathCoupon
from ingot.capfloor.conventions import _day_counter, _qldate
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


def iter_overnight_rate_path_states(coupons, dates, market, fixings_by_index):
    """Yield (coupon, row, realised-prefix, future-DF-ratio, compounded-rate).

    Daily known fixings use the same scenario-backfill object as term fixings;
    the remaining suffix is forecast from the moved conditional projection
    curve. The payment accrual and index rate denominator stay distinct.
    """
    coupons, dates = tuple(coupons), tuple(dates)
    if any(not isinstance(c, OvernightPathCoupon) for c in coupons):
        raise TypeError("typed overnight path coupon geometry required")
    if not dates or any(c.index not in fixings_by_index for c in coupons):
        raise ValueError("overnight path states require dates and selected index fixings")
    if any(b < a for a, b in zip(dates, dates[1:])):
        raise ValueError("overnight valuation dates must be ordered")
    prefixes = [(0, 1.) for _ in coupons]
    for row, today in enumerate(dates):
        for n, coupon in enumerate(coupons):
            if coupon.pay_date <= today:
                prefixes[n] = (len(coupon.weights), 1.)
                continue
            i, prefix = prefixes[n]
            fixing = fixings_by_index[coupon.index]
            # ORE's scenario FixingManager publishes fixings in [previous, today).
            # Today's forecast belongs in the suffix; freezing it now would use
            # a different scenario curve from the next update's backfilled fixing.
            while i < len(coupon.weights) and coupon.fixing_dates[i] < today:
                rate = fixing.rate(today, coupon.fixing_dates[i], coupon.value_dates[i],
                                   coupon.value_dates[i+1], coupon.weights[i])
                prefix *= 1. + rate * coupon.weights[i]
                i += 1
            prefixes[n] = (i, prefix)
            remaining = 1.
            if i < len(coupon.weights):
                binding = market.projection_curves[coupon.index]
                curve = (market.conditional_projection_curves or {}).get(coupon.index, binding.curve)
                start = market.conditional_bond(coupon.currency, today,
                    coupon.value_dates[i], curve=curve)
                end = market.conditional_bond(coupon.currency, today,
                    coupon.value_dates[-1], curve=curve)
                remaining = start / end
            rate = (prefix * remaining - 1.) / coupon.rate_accrual
            yield coupon, row, prefix, remaining, rate


def price_overnight_optionlet_path_coupons(optionlets, dates, market, fixings_by_index,
                                           surfaces_by_index):
    """Return scenario marks for globally capped/floored compounded coupons.

    The effective variance time matches QuantLib's BlackCompounding ON
    coupon pricer. Volatility is queried on the moving clock at the first
    remaining fixing (or valuation date + 1 day); paid coupons are zero and
    fully fixed coupons are intrinsic.
    """
    optionlets, dates = tuple(optionlets), tuple(dates)
    if any(not isinstance(o, OvernightOptionletPathCoupon) for o in optionlets):
        raise TypeError("typed compounded overnight optionlet coupons required")
    by_trade = {}
    by_geometry = {}
    for optionlet in optionlets:
        coupon = optionlet.coupon
        surface = surfaces_by_index.get(coupon.index)
        if surface is None or surface.index != coupon.index:
            raise ValueError(f"missing selected ON optionlet surface for {coupon.index}")
        by_trade.setdefault(coupon.trade_id, np.zeros((len(dates), len(market.paths.path_ids))))
        by_geometry.setdefault(id(coupon), []).append(optionlet)
    coupons = tuple({id(o.coupon): o.coupon for o in optionlets}.values())
    for coupon, row, prefix, remaining, forward in iter_overnight_rate_path_states(
            coupons, dates, market, fixings_by_index):
        matching = by_geometry[id(coupon)]
        today = dates[row]
        if coupon.pay_date <= today:
            continue
        last_fixing = coupon.fixing_dates[-1]
        for optionlet in matching:
            surface = surfaces_by_index[coupon.index]
            strike = optionlet.strike
            if last_fixing <= today:
                unit = np.maximum(forward - strike, 0.) if optionlet.option_type == "cap" else np.maximum(strike - forward, 0.)
            else:
                first_fixing = coupon.fixing_dates[0]
                vol_date = max(first_fixing, today + timedelta(days=1))
                dc = _day_counter(surface.day_counter)
                reference = _qldate(today)
                vol_time = dc.yearFraction(reference, _qldate(vol_date))
                # ORE's ConstantVariance wrapper queries the original surface
                # at the moving reference-date time, not the original date.
                sigma = surface.volatility_at_time(vol_time, strike)
                start_time = dc.yearFraction(reference, _qldate(first_fixing))
                end_time = dc.yearFraction(reference, _qldate(last_fixing))
                start = max(start_time, 0.)
                denominator = end_time - start_time
                if denominator <= 0 or end_time <= 0:
                    raise ValueError("live overnight optionlet has invalid fixing clock")
                variance_time = start
                if abs(end_time - start) > 1.e-14:
                    variance_time += (end_time - start) ** 3 / denominator ** 2 / 3.
                stddev = sigma * sqrt(max(variance_time, 0.))
                if surface.volatility_type == "Normal":
                    option = ql.Option.Call if optionlet.option_type == "cap" else ql.Option.Put
                    unit = np.fromiter((ql.bachelierBlackFormula(option, strike, float(f), stddev)
                        for f in forward), dtype=float, count=len(forward))
                else:
                    displacement = surface.displacement
                    if (strike + displacement <= 0 or not np.isfinite(forward).all()
                            or np.any(forward + displacement <= 0)):
                        raise ValueError("overnight Black forward and strike must be positive after displacement")
                    option = ql.Option.Call if optionlet.option_type == "cap" else ql.Option.Put
                    unit = np.fromiter((ql.blackFormula(option, strike, float(f), stddev, 1., displacement)
                        for f in forward), dtype=float, count=len(forward))
            amount = (optionlet.position * coupon.notional * coupon.accrual
                      * np.asarray(unit, dtype=float))
            by_trade[coupon.trade_id][row] += market.cashflow_mark(
                coupon.currency, amount, today, coupon.pay_date)
    return {trade: marks for trade, marks in by_trade.items()}


def iter_overnight_path_contributions(coupons, dates, market, observed_fixings, *,
                                      capture_payment=None):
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
            if capture_payment is not None and valuation == max(asof, coupon.fixing_dates[-1]):
                capture_payment(coupon, amount)
            yield coupon,row,market.cashflow_mark(coupon.currency,amount,valuation,coupon.pay_date)
