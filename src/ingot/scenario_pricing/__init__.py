"""Small single-currency EUR swap path valuation on explicit continuous curves."""
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Sequence

import numpy as np

from ingot.curve_views import ContinuousCurveView
from ingot.domain import CashflowSpec
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation import LGM1F, LGMParams, ScenarioPaths
from ingot.exposure import TradeMarkCube


@dataclass(frozen=True, slots=True)
class SwapPathValues:
    dates: tuple[date, ...]
    values: np.ndarray                 # [date, path], ex-dividend
    paid_cashflows: np.ndarray         # [date, path], signed at payment dates
    identity: ScenarioIdentity


def _times(identity: ScenarioIdentity, dates: Sequence[date], clock) -> tuple[float, ...]:
    result = tuple(float(clock(d)) for d in dates)
    if any(not isfinite(t) or t < 0 for t in result) or any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError("event dates must map to strictly increasing scenario times")
    return result


def price_swap_paths(specs: Sequence[CashflowSpec], paths: ScenarioPaths,
                     curves: dict[str, ContinuousCurveView], params: LGMParams,
                     *, observed_fixings: dict[tuple[str, date, int], float] | None = None) -> SwapPathValues:
    """Price compiled EUR fixed/6M float coupons; event grid must contain all dates."""
    if paths.measure != "LGM" or paths.base_currency != "EUR" or paths.measure_currency != "EUR":
        raise ValueError("swap path valuation requires EUR LGM measure")
    if set(curves) != {"EUR"}:
        raise ValueError("first path valuation requires one explicit EUR curve")
    curve = curves["EUR"]
    if curve.reference_date != paths.identity.clock_reference_date or curve.day_counter != paths.identity.day_counter:
        raise ValueError("curve clock/reference date must match scenario identity")
    rows = tuple(specs)
    if not rows or any(s.currency != "EUR" for s in rows):
        raise ValueError("non-empty EUR cashflow specs required")
    if any(s.index and abs(s.accrual - _year_fraction(s.accrual_start, s.accrual_end, s.index)) > 1e-10 for s in rows):
        raise ValueError("index/payment accrual mismatch is unsupported in the first slice")
    fixings = dict(observed_fixings or {})
    for s in rows:
        if s.fixing_date is not None and s.fixing_date < paths.identity.clock_reference_date:
            key = (s.trade_id, s.fixing_date, s.cashflow_no)
            if key not in fixings:
                raise ValueError(f"missing historical fixing for {key}")
    event_dates = tuple(sorted({paths.identity.clock_reference_date,
                                *(d for s in rows for d in (s.accrual_start, s.accrual_end, s.pay_date)),
                                *(s.fixing_date for s in rows if s.fixing_date)}))
    grid = paths.grid.calendar_dates
    if any(d not in grid for d in event_dates):
        raise ValueError("scenario grid must contain each fixing and payment date")
    ts = _times(paths.identity, event_dates, curve.time_from_date)
    date_index = {d: i for i,d in enumerate(grid)}
    model = LGM1F(params)
    npath = len(paths.identity.path_ids)
    values = np.zeros((len(grid), npath)); paid = np.zeros_like(values)
    for di, d in enumerate(grid):
        t = curve.time_from_date(d)
        x = paths.rate_states["EUR"][di]
        for s in rows:
            sign = -1.0 if s.payer else 1.0
            if s.pay_date < d:
                continue
            if s.fixed_rate is not None:
                coupon = np.full(npath, s.fixed_rate)
            else:
                fixing_date = s.fixing_date
                if fixing_date is None: raise ValueError("floating spec lacks fixing date")
                key = (s.trade_id, fixing_date, s.cashflow_no)
                if fixing_date <= d and key in fixings:
                    coupon = np.broadcast_to(np.asarray(fixings[key], dtype=float), (npath,))
                elif fixing_date < d:
                    raise ValueError(f"missing historical fixing for {key}")
                else:
                    start = max(d, s.accrual_start)
                    st, et = curve.time_from_date(start), curve.time_from_date(s.accrual_end)
                    ps = model.conditional_bond(t, st, x, curve)
                    pe = model.conditional_bond(t, et, x, curve)
                    coupon = (ps / pe - 1.0) / s.accrual + s.spread
                    if fixing_date == d:
                        fixings[key] = np.array(coupon, copy=True)
            amount = sign * s.notional * s.accrual * coupon
            if d == s.pay_date:
                paid[di] += amount
                continue
            pay_t = curve.time_from_date(s.pay_date)
            bond = model.conditional_bond(t, pay_t, x, curve) if pay_t >= t else np.zeros(npath)
            values[di] += amount * bond
    values.setflags(write=False); paid.setflags(write=False)
    return SwapPathValues(grid, values, paid, paths.identity)


def to_trade_mark_cube(result: SwapPathValues, trade_id: str, currency: str = "EUR") -> TradeMarkCube:
    if currency.upper() != result.identity.base_currency:
        raise ValueError("path marks must be in scenario base currency")
    return TradeMarkCube((trade_id,), result.dates, (tuple(map(tuple, result.values.T)),),
                         currency.upper(), result.identity.day_counter,
                         result.identity.path_ids, result.identity)


def _year_fraction(start: date, end: date, index: str) -> float:
    # EURIBOR 6M supported convention in this first slice is Actual/360.
    if "EURIBOR" not in index.upper(): return 0.0
    return (end-start).days/360.0
