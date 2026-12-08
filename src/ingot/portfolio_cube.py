"""Immutable ORE-style portfolio valuation cube over existing INGOT identities.

Raw values are base-currency amounts in [trade,path,date] order. The first
date is simulation t0; future dates are the ORE cube date axis. Ordinary t0
is separate. The ORE overlay applies its correction to deflated depth zero,
without changing the source raw marks or closeout depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Iterator, Mapping

import numpy as np

from ingot.collateral.gap_types import PaidCashflowLedger
from ingot.exposure.kernels import (DiscountedMarkCube, NettingAssignments,
                                    NumerairePaths, TradeMarkCube, deflate_marks)
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class PortfolioValuationCube:
    """Complete, immutable [trade,path,date,depth] raw valuation contract.

    Depth 0 starts as the simulated default-date mark. Optional depth 1 contains a
    closeout-date mark stored at its paired default-date index. Paid cashflows
    stay in signed ledger units and are never added or deflated implicitly.
    """

    marks: TradeMarkCube
    assignments: NettingAssignments
    ordinary_t0: tuple[float, ...]
    closeout_marks: TradeMarkCube | None = None
    closeout_dates: tuple[date, ...] = ()
    paid_ledgers: tuple[PaidCashflowLedger, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.marks, TradeMarkCube):
            raise TypeError("raw TradeMarkCube required; deflated values cannot enter a raw cube")
        if not isinstance(self.assignments, NettingAssignments) or self.assignments.trade_ids != self.marks.trade_ids:
            raise ValueError("netting assignments must match the exact trade axis")
        if len(self.marks.dates) < 2:
            raise ValueError("portfolio cube needs t0 and at least one future valuation date")
        if any(path[0] != trade[0][0] for trade in self.marks.marks for path in trade):
            raise ValueError("simulation t0 must be one path-independent value per trade")
        ordinary = tuple(float(value) for value in self.ordinary_t0)
        if len(ordinary) != len(self.marks.trade_ids) or any(not isfinite(value) for value in ordinary):
            raise ValueError("one finite ordinary t0 NPV is required per trade")
        object.__setattr__(self, "ordinary_t0", ordinary)
        close_dates = tuple(self.closeout_dates)
        if self.closeout_marks is None:
            if close_dates:
                raise ValueError("closeout dates require closeout marks")
        else:
            close = self.closeout_marks
            if not isinstance(close, TradeMarkCube) or (
                close.trade_ids != self.marks.trade_ids or close.dates != self.marks.dates
                or close.path_ids != self.marks.path_ids or close.identity != self.marks.identity
                or close.currency != self.marks.currency or close.clock_id != self.marks.clock_id
            ):
                raise ValueError("closeout depth must match trade, default-date, path and scenario axes")
            if len(close_dates) != len(self.future_dates) or any(type(day) is not date for day in close_dates):
                raise ValueError("one explicit closeout date is required per future default date")
            if any(default > close or (i and close <= close_dates[i - 1])
                   for i, (default, close) in enumerate(zip(self.future_dates, close_dates))):
                raise ValueError("closeout dates must follow defaults and increase strictly")
            if any(path[0] != 0.0 for trade in close.marks for path in trade):
                raise ValueError("closeout depth has no t0 value")
        object.__setattr__(self, "closeout_dates", close_dates)
        ledgers = tuple(self.paid_ledgers)
        allowed_sets = set(self.assignments.netting_sets)
        if any(not isinstance(ledger, PaidCashflowLedger) or ledger.identity != self.marks.identity
               or ledger.path_ids != self.marks.path_ids or ledger.currency != self.marks.currency
               or ledger.netting_set not in allowed_sets for ledger in ledgers):
            raise ValueError("paid-flow ledger identity, currency and netting set must match the cube")
        if len({ledger.ledger_id for ledger in ledgers}) != len(ledgers):
            raise ValueError("paid-flow ledger IDs must be unique")
        payments = [(ledger.netting_set, payment_id) for ledger in ledgers
                    for payment_id in ledger.payment_ids]
        if len(set(payments)) != len(payments):
            raise ValueError("paid-flow payment IDs must be unique within each netting set")
        object.__setattr__(self, "paid_ledgers", ledgers)

    @property
    def identity(self) -> ScenarioIdentity:
        return self.marks.identity

    @property
    def future_dates(self) -> tuple[date, ...]:
        return self.marks.dates[1:]

    @property
    def depth(self) -> int:
        return 1 + int(self.closeout_marks is not None)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (len(self.marks.trade_ids), len(self.marks.path_ids), len(self.future_dates), self.depth)

    def t0(self, trade_id: str, *, view: str) -> float:
        index = self.marks.trade_ids.index(trade_id)
        if view == "ordinary":
            return self.ordinary_t0[index]
        if view == "simulation":
            return self.marks.marks[index, 0, 0]
        raise ValueError("t0 view must be ordinary or simulation")

    def value(self, trade_id: str, path_id: int | str, default_date: date, *,
              depth: str = "default") -> float:
        trade = self.marks.trade_ids.index(trade_id)
        path = self.marks.path_ids.index(path_id)
        day = self.future_dates.index(default_date) + 1
        if depth == "closeout":
            if self.closeout_marks is None:
                raise ValueError("closeout depth requires a simulated closeout mark")
            return self.closeout_marks.marks[trade, path, day]
        if depth != "default":
            raise ValueError("unsupported cube depth")
        return self.marks.marks[trade, path, day]

    def deflated(self, numeraires: NumerairePaths, *, view: str) -> DiscountedMarkCube:
        """Apply the existing typed numeraire kernel exactly once."""
        if not isinstance(numeraires, NumerairePaths):
            raise TypeError("typed NumerairePaths required for one-time deflation")
        discounted = deflate_marks(self.marks, numeraires)
        if view == "simulation":
            return discounted
        if view != "ordinary_overlay":
            raise ValueError("deflated view must be simulation or ordinary_overlay")
        raw = self.marks.marks.array
        values = tuple(
            tuple(
                (self.ordinary_t0[t], *(
                    float(value) + self.ordinary_t0[t] - float(raw[t, p, 0])
                    for value in path[1:]))
                for p, path in enumerate(trade))
            for t, trade in enumerate(discounted.values.array))
        return DiscountedMarkCube(discounted.trade_ids, discounted.dates, values,
                                  discounted.currency, discounted.clock_id,
                                  discounted.path_ids, discounted.identity)

    def iter_path_batches(self, batch_size: int
                          ) -> Iterator[tuple[tuple[int | str, ...], np.ndarray]]:
        """Yield ordered raw [trade,path,date] slices without changing identity."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for start in range(0, len(self.marks.path_ids), batch_size):
            ids = self.marks.path_ids[start:start + batch_size]
            values = self.marks.marks[:, start:start + batch_size, :]
            yield ids, values

    def netted_values(self, *, depth: str = "default"
                      ) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Net raw trade marks by set after path alignment; excludes paid flows."""
        if depth not in {"default", "closeout"}:
            raise ValueError("unsupported netting depth")
        result = {}
        for netting_set in dict.fromkeys(self.assignments.netting_sets):
            trades = [trade_id for trade_id, label in zip(self.marks.trade_ids,
                                                           self.assignments.netting_sets)
                      if label == netting_set]
            result[netting_set] = tuple(tuple(sum(self.value(trade_id, path_id, day,
                                                            depth=depth)
                                                   for trade_id in trades)
                                               for day in self.future_dates)
                                        for path_id in self.marks.path_ids)
        return MappingProxyType(result)

    def netted_deflated_values(self, numeraires: NumerairePaths, *, view: str
                              ) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Net the ORE depth-zero deflated view; never deflate a net twice."""
        discounted = self.deflated(numeraires, view=view)
        result = {}
        for netting_set in dict.fromkeys(self.assignments.netting_sets):
            indices = [i for i, label in enumerate(self.assignments.netting_sets)
                       if label == netting_set]
            data = discounted.values.array
            result[netting_set] = tuple(tuple(sum(float(data[i, p, d])
                                                    for i in indices)
                                               for d in range(1, len(self.marks.dates)))
                                        for p in range(len(self.marks.path_ids)))
        return MappingProxyType(result)

    def paid_flows(self, netting_set: str, payment_date: date, path_id: int | str) -> float:
        """Signed paid amount on an exact date, without valuation or discounting."""
        if netting_set not in self.assignments.netting_sets:
            raise KeyError(netting_set)
        path = self.marks.path_ids.index(path_id)
        return sum(ledger.amounts[i][path] for ledger in self.paid_ledgers
                   if ledger.netting_set == netting_set
                   for i, day in enumerate(ledger.payment_dates) if day == payment_date)
