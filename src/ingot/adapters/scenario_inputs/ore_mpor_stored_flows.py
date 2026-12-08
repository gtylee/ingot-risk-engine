"""Source swap flow cube in native ORE's next-observation convention."""
from __future__ import annotations

from bisect import bisect_left
import numpy as np

from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathBindings


def stored_swap_flows(bindings: LgmSwapPathBindings, trade_ids: tuple[str, ...]) -> np.ndarray:
    """Return stored float32 positive/negative flow depths [trade,path,date,2].

    CashflowCalculator includes payments in (t, next simulation date], using
    coupons and FX evaluated on t. Net flows per leg are signed *before* the
    positive/negative split and then divided by the t numeraire. T0 and the
    final scenario date have no stored future interval.
    """
    market = bindings.market
    dates = tuple(market.paths.grid.calendar_dates)
    path_count = len(market.paths.path_ids)
    trade_index = {name:i for i,name in enumerate(trade_ids)}
    by_leg: dict[tuple[int,int,int], np.ndarray] = {}
    for flow in bindings.cashflows:
        if flow.pay_date <= dates[0] or flow.pay_date > dates[-1]:
            continue
        row = bisect_left(dates, flow.pay_date) - 1
        if row < 1:
            continue
        day = dates[row]
        key = flow.trade_id, flow.leg_no, flow.cashflow_no
        if flow.fixed_rate is not None:
            rate = flow.fixed_rate
        elif flow.fixing_date <= dates[0]:
            rate = bindings.observed_fixings[(flow.index, flow.fixing_date)]
        elif flow.fixing_date < day:
            backfill = bindings.index_backfills[key]
            period = backfill.period
            rate = market.forward_rate(flow.index, backfill.update_date, period.value_date,
                                       period.maturity_date, period.accrual)
        else:
            period = bindings.index_periods[key]
            rate = market.forward_rate(flow.index, day, period.value_date,
                                       period.maturity_date, period.accrual)
        amount = flow.notional * flow.accrual * (rate + flow.spread)
        if flow.payer:
            amount = -amount
        fx = (1. if flow.currency == market.measure_currency else
              market.fx_spot(flow.currency, market.measure_currency, day))
        stored = market.deflate(np.broadcast_to(amount, (path_count,)) * fx, day)
        leg_key = trade_index[flow.trade_id], flow.leg_no, row
        if leg_key not in by_leg:
            by_leg[leg_key] = np.zeros(path_count)
        by_leg[leg_key] += stored
    result = np.zeros((len(trade_ids), path_count, len(dates), 2), dtype=float)
    for (t, leg, row), values in by_leg.items():
        result[t,:,row,0] += np.maximum(values, 0.)
        result[t,:,row,1] += np.minimum(values, 0.)
    return result.astype(np.float32)
