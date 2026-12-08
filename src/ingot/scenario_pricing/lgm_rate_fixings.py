"""ORE FixingManager's scenario-grid backfill for named rate indices."""
from __future__ import annotations

from bisect import bisect_right
from datetime import date
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


def pydate(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


class LgmIndexFixings:
    """Resolve future and historical fixings without adding scenario dates.

    QuantExt FixingManager::applyFixings(start,end) forecasts the next valid
    fixing at end and stores it for past required fixing dates in [start,end).
    Each distinct scenario update is cached per named index.
    """

    def __init__(self, market: LgmScenarioMarket, name: str, index: ql.IborIndex,
                 history: Mapping[date, float]):
        if name not in market.projection_curves:
            raise ValueError(f"no selected scenario forwarding curve for {name}")
        if index.currency().code() != market.projection_curves[name].currency:
            raise ValueError("selected index currency differs from projection binding")
        self.market, self.name, self.index = market, name, index
        self.history = dict(history)
        self.dates = market.paths.grid.calendar_dates
        self._cache: dict[date, np.ndarray] = {}

    def index_forecast(self, today: date, fixing: date) -> np.ndarray:
        index = self.index
        value = index.valueDate(ql.Date.from_date(fixing))
        end = index.maturityDate(value)
        accrual = float(index.dayCounter().yearFraction(value, end))
        return self.market.forward_rate(self.name, today, pydate(value), pydate(end), accrual)

    def backfill(self, fixing: date) -> np.ndarray:
        """Return the stored pseudo fixing (or explicitly observed as-of fixing)."""
        if fixing <= self.dates[0]:
            if fixing in self.history:
                return np.full(len(self.market.paths.path_ids), self.history[fixing])
            if fixing < self.dates[0]:
                raise ValueError(f"missing historical {self.name} fixing: {fixing}")
            # Today's missing fixing is forecast by ORE then stored on the first
            # future scenario update, in the same [start,end) backfill interval.
        i = bisect_right(self.dates, fixing)
        if i == len(self.dates):
            raise ValueError("fixing has no later scenario update")
        update = self.dates[i]
        if update not in self._cache:
            qdate = ql.Date.from_date(update)
            candidate = self.index.fixingCalendar().adjust(qdate, ql.Following)
            for _ in range(15):
                if self.index.isValidFixingDate(candidate):
                    break
                candidate += 1
            else:
                raise ValueError("no valid fixing date at scenario update")
            self._cache[update] = self.index_forecast(update, pydate(candidate))
        return self._cache[update]

    def rate(self, today: date, fixing: date,
             value_date: date, maturity: date, accrual: float) -> np.ndarray:
        if fixing < today or (fixing == self.dates[0] and fixing in self.history):
            return self.backfill(fixing)
        return self.market.forward_rate(self.name, today, value_date, maturity, accrual)
