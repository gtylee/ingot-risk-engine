"""Source surface interpolation helpers for native swaption market data."""
from __future__ import annotations

from math import isfinite

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _period
from ingot.sensitivity.types import UnsupportedSensitivityError


def swaption_tenor_times(asof, day_counter, tenors):
    result = tuple(day_counter.yearFraction(asof, asof + _period(tenor)) for tenor in tenors)
    if result[0] <= 0 or any(right <= left for left, right in zip(result, result[1:])):
        raise UnsupportedSensitivityError("swaption matrix tenors must increase")
    return result


def source_swaption_volatility(surface, smile_expiries, smile_terms, smile_strikes,
                               smile_vol_spreads, expiry: ql.Date, term: ql.Period,
                               strike_spread: float) -> float:
    """Interpolate ATM plus raw ORE smile vol-spread quotes."""
    atm = float(surface.volatility(expiry, term, 0.0, True))
    if not smile_expiries:
        return atm
    dc, asof = surface.dayCounter(), surface.referenceDate()
    option_time = dc.yearFraction(asof, expiry)
    term_time = dc.yearFraction(asof, asof + term)
    option_times = swaption_tenor_times(asof, dc, smile_expiries)
    term_times = swaption_tenor_times(asof, dc, smile_terms)
    spread_rows = []
    for i in range(len(smile_expiries)):
        row = []
        for j in range(len(smile_terms)):
            spreads = smile_vol_spreads[i][j]
            row.append(float(np.interp(strike_spread, smile_strikes, spreads,
                                       left=spreads[0], right=spreads[-1])))
        spread_rows.append(row)
    values = np.asarray(spread_rows)
    option_index = np.interp(option_time, option_times, np.arange(len(option_times)))
    term_index = np.interp(term_time, term_times, np.arange(len(term_times)))
    e0, t0 = int(np.floor(option_index)), int(np.floor(term_index))
    e1, t1 = min(e0 + 1, values.shape[0] - 1), min(t0 + 1, values.shape[1] - 1)
    ew, tw = option_index - e0, term_index - t0
    spread = float((1-ew)*((1-tw)*values[e0,t0] + tw*values[e0,t1])
                   + ew*((1-tw)*values[e1,t0] + tw*values[e1,t1]))
    result = atm + spread
    if not isfinite(result) or result <= 0:
        raise UnsupportedSensitivityError("invalid source smile swaption volatility")
    return result
