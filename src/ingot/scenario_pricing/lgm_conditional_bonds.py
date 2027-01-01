"""One source-bound conditional bond and bounded per-date vector reuse."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from datetime import date
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from ingot.simulation.lgm import DiscountCurve, LGM1F, lgm_conditional_bond_value

if TYPE_CHECKING:
    from .lgm_market import LgmScenarioMarket


_ROW_BOND_CACHE_MAX_BYTES = 16 * 1024 * 1024


def _discount_at(curve: DiscountCurve, value_date: date, time: float) -> float:
    discount_at_date = getattr(curve, "discount_at_date", None)
    value = discount_at_date(value_date) if callable(discount_at_date) else curve.discount(time)
    result = float(value)
    if not isfinite(result) or result <= 0:
        raise ValueError("conditional bond source discounts must be finite and positive")
    return result


def price_conditional_bond(market: LgmScenarioMarket, currency: str, valuation_date: date,
                           maturity_date: date, *, curve: DiscountCurve | None = None,
                           scenario_date: date | None = None) -> np.ndarray:
    """Original ORE moving-curve valuation, preserving clock and role distinctions."""
    code = currency.upper()
    row, t, maturity = market._coordinates(code, valuation_date, maturity_date)
    state_row = row if scenario_date is None else market._clock.row(scenario_date)
    if maturity == t:
        result = np.ones(len(market.paths.path_ids), dtype=float)
    elif market.conditional_curve_grid is not None:
        node_date = valuation_date if scenario_date is None else scenario_date
        node_time = (t if scenario_date is None else
                     market._clock.process_time(scenario_date))
        # The moving grid already produces a fresh, checked, read-only
        # vector over these paths. A second copy and reduction are redundant.
        result = market._moving_curve.discount(
            code, state_row, t, valuation_date, maturity_date, curve=curve,
            scenario_date=node_date, scenario_time=node_time)
        if result.shape != (len(market.paths.path_ids),):
            raise ValueError("conditional bond must be a finite positive path vector")
        return result
    else:
        selected = ((market.conditional_discount_curves or {}).get(
            code, market.discount_curves[code].curve) if curve is None else curve)
        state = market.paths.rate_states[code][state_row]
        model = LGM1F(dict(market.spec.rate_params)[code])
        p0_t = _discount_at(selected, valuation_date, t)
        p0_maturity = _discount_at(selected, maturity_date, maturity)
        h_t, h_maturity = model.H(t), model.H(maturity)
        result = np.asarray(lgm_conditional_bond_value(
            p0_t, p0_maturity, h_t, h_maturity, model.zeta(t), state, exp_fn=np.exp), dtype=float)
    result = np.array(result, dtype=float, copy=True)
    if result.shape != (len(market.paths.path_ids),) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("conditional bond must be a finite positive path vector")
    result.setflags(write=False)
    return result


class RowBondCache:
    """Opt-in per-market pricing session; retain only the current exact date.

    Inputs remain source-bound for the session. Explicit curve identity is part
    of the key, so a projection and discount request never share by currency
    alone. Cache entries retain the curve object as well as its identity.
    Returned hit vectors are backed by immutable bytes, not an owning NumPy
    array whose readonly flag a caller could reverse.
    """

    def __init__(self) -> None:
        self._depth = 0
        self._date: date | None = None
        self._entries: OrderedDict[tuple, tuple[object, bytes]] = OrderedDict()
        self._bytes = 0

    def _clear(self) -> None:
        self._date = None
        self._entries.clear()
        self._bytes = 0

    @contextmanager
    def session(self):
        """Keep reuse local to the pricing call, even on exceptions."""
        if self._depth == 0:
            self._clear()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._clear()

    def price(self, market: LgmScenarioMarket, currency: str, valuation_date: date,
              maturity_date: date, *, curve: DiscountCurve | None,
              scenario_date: date | None = None) -> np.ndarray:
        if not self._depth:
            return price_conditional_bond(market, currency, valuation_date, maturity_date,
                                          curve=curve, scenario_date=scenario_date)
        if self._date != valuation_date:
            self._clear()
            self._date = valuation_date
        key = (currency.upper(), maturity_date, id(curve), scenario_date)
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            return np.frombuffer(cached[1], dtype=np.float64)
        value = price_conditional_bond(market, currency, valuation_date, maturity_date,
                                       curve=curve, scenario_date=scenario_date)
        if value.nbytes > _ROW_BOND_CACHE_MAX_BYTES:
            return value
        while self._entries and self._bytes + value.nbytes > _ROW_BOND_CACHE_MAX_BYTES:
            _, (_, old) = self._entries.popitem(last=False)
            self._bytes -= len(old)
        # Retain bytes, not even ndarray metadata. A read-only ndarray's
        # shape/dtype can still be changed by the caller. Return a fresh view
        # over immutable bytes on insertion and every hit, without copying data.
        payload = value.tobytes()
        self._entries[key] = (curve, payload)
        self._bytes += len(payload)
        return np.frombuffer(payload, dtype=np.float64)


class RowVectorCache:
    """Opt-in exact-date forward and FX vector memoization, bounded to one row."""

    def __init__(self) -> None:
        self._depth = 0
        self._date = None
        self._entries = OrderedDict()
        self._bytes = 0

    def _clear(self):
        self._date = None
        self._entries.clear()
        self._bytes = 0

    @contextmanager
    def session(self):
        if not self._depth:
            self._clear()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if not self._depth:
                self._clear()

    def vector(self, value_date, key, compute):
        if not self._depth:
            return compute()
        if value_date != self._date:
            self._clear()
            self._date = value_date
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            return np.frombuffer(cached, dtype=np.float64)
        value = compute()
        if value.nbytes > _ROW_BOND_CACHE_MAX_BYTES:
            return value
        while self._entries and self._bytes + value.nbytes > _ROW_BOND_CACHE_MAX_BYTES:
            _, old = self._entries.popitem(last=False)
            self._bytes -= len(old)
        payload = value.tobytes()
        self._entries[key] = payload
        self._bytes += len(payload)
        return np.frombuffer(payload, dtype=np.float64)
