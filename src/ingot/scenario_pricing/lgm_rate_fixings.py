"""ORE FixingManager's scenario-grid backfill for named rate indices."""
from __future__ import annotations

from bisect import bisect_right
from datetime import date
from typing import Literal, Mapping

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

    def __init__(self, market: LgmScenarioMarket, name: str, index: ql.Index,
                 history: Mapping[date, float], *,
                 asof_update_policy: Literal["freeze", "scenario_backfill"] = "freeze",
                 scenario_market=None):
        if name not in market.projection_curves:
            raise ValueError(f"no selected scenario forwarding curve for {name}")
        if index.currency().code() != market.projection_curves[name].currency:
            raise ValueError("selected index currency differs from projection binding")
        if asof_update_policy not in {"freeze", "scenario_backfill"}:
            raise ValueError("unsupported as-of fixing update policy")
        self.asof_update_policy = asof_update_policy
        self.market, self.name, self.index = market, name, index
        if (scenario_market is not None
                and (getattr(scenario_market,"source_market",None) is not market
                     or scenario_market.paths is not market.paths)):
            raise ValueError("StickyDate fixing valuation requires the exact source scenario market")
        self.scenario_market=scenario_market
        self.history = dict(history)
        # Closeout scenario dates are state rows, not FixingManager updates.
        self.dates = tuple(getattr(market,"fixing_update_dates",
                                   market.paths.grid.calendar_dates))
        self._cache: dict[date, np.ndarray] = {}

    def index_forecast(self, today: date, fixing: date) -> np.ndarray:
        index = self.index
        value = index.valueDate(ql.Date.from_date(fixing))
        end = index.maturityDate(value)
        accrual = float(index.dayCounter().yearFraction(value, end))
        return self.market.forward_rate(self.name, today, pydate(value), pydate(end), accrual)

    def backfill(self, fixing: date) -> np.ndarray:
        """Return a historical fixing or the next scenario-update pseudo fixing.

        The native FixingManager backfills [start,end), including as-of. Other
        callers explicitly retain the historical frozen-asof convention by
        default until their own source contracts have been independently checked.
        """
        asof = self.dates[0]
        if fixing < asof:
            if fixing not in self.history:
                raise ValueError(f"missing historical {self.name} fixing: {fixing}")
            return np.full(len(self.market.paths.path_ids), self.history[fixing])
        if fixing == asof and self.asof_update_policy == "freeze" and fixing in self.history:
            return np.full(len(self.market.paths.path_ids), self.history[fixing])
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
        if fixing == self.dates[0] == today and fixing in self.history:
            # The time-zero cube uses the actual loaded as-of fixing. If the
            # source uses native scenario backfill, the later [asof,next) batch
            # replaces this value with a pseudo fixing, not frozen history.
            return np.full(len(self.market.paths.path_ids), self.history[fixing])
        if fixing < today:
            return self.backfill(fixing)
        market=(self.market if self.scenario_market is None else self.scenario_market)
        return market.forward_rate(self.name, today, value_date, maturity, accrual)
