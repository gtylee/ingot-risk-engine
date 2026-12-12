"""Price exercise underlyings and bind realised recorded-physical payments."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ingot.scenario_pricing.lgm_swap_paths import (
    build_lgm_swap_path_bindings, price_lgm_swap_path_marks,
)


def price_exercise_underlyings(
    market, *, grid, recorded, assignments, active_netting_sets,
    flow_map, indices, fixing_days, fixings,
):
    """Use the source ActualDate fixing timeline only for active recorded delivery.

    Returns the selected market, coupon bindings, editable marks, and the optional
    recorded-physical signed payment rows for downstream closeout validation.
    """
    dates = market.paths.grid.calendar_dates
    asof = dates[0]
    physical_keys = {
        key: tid for tid, (_, key, _) in recorded.items()
        if key is not None and assignments[tid] in active_netting_sets
    }
    if physical_keys:
        if grid is None or grid.mode != "ActualDate":
            raise ValueError("active recorded physical CSA requires ActualDate scenario updates")
        # Native ActualDate applies FixingManager on auxiliary closeout days
        # as well as default dates. Keep the ordinary/shared market unchanged.
        market = replace(market, fixing_update_dates=dates)
        if any(flow.fixing_date is not None and flow.fixing_date >= asof and flow.fixing_date not in dates
               for key in physical_keys for flow in flow_map[key] if flow.pay_date > asof):
            raise ValueError("recorded physical CSA requires exact fixing rows for every surviving coupon")
    all_flows = tuple(flow for flows in flow_map.values() for flow in flows)
    live_indices = {flow.index for flow in all_flows if flow.index and flow.pay_date > asof}
    active_legs = {(flow.trade_id,flow.leg_no) for flow in all_flows if flow.index and flow.pay_date > asof}
    bound = build_lgm_swap_path_bindings(all_flows, market,
        ibor_indices={key:indices[key] for key in live_indices},
        fixing_days_by_leg={key:fixing_days[key] for key in active_legs},
        observed_fixings=fixings) if all_flows else None
    physical_paid = {tid: {} for tid in physical_keys.values()}

    def capture_physical_payment(flow, amount):
        if flow.trade_id not in physical_keys:
            return
        leg = (flow.leg_no, flow.cashflow_no)
        paid = physical_paid[physical_keys[flow.trade_id]]
        if leg in paid:
            raise ValueError("recorded physical coupon captured more than once")
        paid[leg] = (flow.pay_date, tuple(float(value) for value in np.broadcast_to(
            amount, (len(market.paths.path_ids),))))

    physical_payments = {}
    underlying_marks = ({key:np.array(value,copy=True)
                         for key,value in price_lgm_swap_path_marks(
                             bound, capture_payment=capture_physical_payment if physical_keys else None,
                             capture_realized_backfill=bool(physical_keys)
                         ).marks.items()}
                        if bound is not None else {})
    for key, tid in physical_keys.items():
        paid = physical_paid[tid]
        expected = {(f.leg_no, f.cashflow_no) for f in flow_map[key] if f.pay_date > asof}
        if set(paid) != expected:
            raise ValueError("recorded physical CSA requires every surviving coupon to be realised before payment")
        physical_payments[tid] = tuple(
            (f"coupon/{leg}/{number}", day, amounts)
            for (leg, number), (day, amounts) in sorted(paid.items())
        ) + tuple((kind, day, (amount,) * len(market.paths.path_ids))
                  for kind, day, amount in recorded[tid][2] if day > asof)
    return market, bound, underlying_marks, physical_payments
