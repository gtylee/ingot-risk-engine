"""Source surface interpolation helpers for native swaption market data."""
from __future__ import annotations

from math import isfinite
from pathlib import Path

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _period
from ingot.sensitivity.types import UnsupportedSensitivityError


def read_raw_swaption_smile_quotes(path, asof, currency, expiries, terms, strikes):
    """Read exact-dated source quotes for the configured swaption smile grid."""
    prefix = f"SWAPTION/RATE_NVOL/{currency}/"
    selected, values = {}, {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise UnsupportedSensitivityError("swaption raw smile source is unavailable") from exc
    for line in lines:
        fields = line.partition("#")[0].split()
        if len(fields) != 3 or not fields[1].startswith(prefix):
            continue
        parts = fields[1][len(prefix):].split("/")
        if len(parts) != 4 or parts[2] != "Smile":
            continue
        expiry, term, _, raw_spread = parts
        if expiry not in expiries or term not in terms:
            continue
        try:
            spread, value = float(raw_spread), float(fields[2])
        except ValueError as exc:
            raise UnsupportedSensitivityError("invalid raw swaption smile quote") from exc
        if spread not in strikes:
            raise UnsupportedSensitivityError("raw swaption smile quote is outside configured strike spreads")
        if fields[0] != asof.strftime("%Y%m%d") or (expiry, term, spread) in values:
            raise UnsupportedSensitivityError("duplicate or wrong-date raw swaption smile quote")
        if not isfinite(value) or value < 0:
            raise UnsupportedSensitivityError("invalid raw swaption smile quote value")
        values[expiry, term, spread] = value
        selected[fields[1]] = value
    return values, tuple(sorted(selected))


def swaption_tenor_times(asof, day_counter, tenors):
    result = tuple(day_counter.yearFraction(asof, asof + _period(tenor)) for tenor in tenors)
    if result[0] <= 0 or any(right <= left for left, right in zip(result, result[1:])):
        raise UnsupportedSensitivityError("swaption matrix tenors must increase")
    return result


def _tenor_length(tenor: ql.Period) -> float:
    if tenor.units() == ql.Months:
        return tenor.length() / 12.0
    if tenor.units() == ql.Years:
        return float(tenor.length())
    raise UnsupportedSensitivityError("swaption smile interpolation needs month or year tenors")


def source_swaption_volatility(surface, smile_expiries, smile_terms, smile_strikes,
                               smile_vol_spreads, expiry: ql.Date, term: ql.Period,
                               strike_spread: float) -> float:
    """Interpolate ATM plus raw ORE smile vol-spread quotes."""
    atm = float(surface.volatility(expiry, term, 0.0, True))
    if not smile_expiries:
        return atm
    dc, asof = surface.dayCounter(), surface.referenceDate()
    option_time = float(surface.timeFromReference(expiry))
    term_time = _tenor_length(term)
    option_times = tuple(float(surface.timeFromReference(surface.optionDateFromTenor(_period(tenor))))
                         for tenor in smile_expiries)
    term_times = tuple(_tenor_length(_period(tenor)) for tenor in smile_terms)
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
