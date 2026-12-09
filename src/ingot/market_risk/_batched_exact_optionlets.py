"""Exact slab evaluation of bound normal optionlets on existing pricing maths."""
from __future__ import annotations

import numpy as np

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.market_risk._batched_exact_geometry import _Points
from ingot.products.normal_option import bachelier_graph_value


class _OptionletGroup:
    """One ordered subset: known payoff, forecast call, or forecast put.

    Each subset has at most one contiguous occurrence of a trade. Reduce
    its coupon values in contractual order, never net a nonlinear payoff.
    """

    def __init__(self, rows, columns, backend, *, known, call=False):
        self.known, self.call, self.backend = known, call, backend
        self.payment = _Points.bind(tuple(r.payment for r in rows))
        self.scale = np.asarray([r.scale for r in rows], dtype=np.float64)
        trade_rows = np.asarray([columns[r.trade] for r in rows], dtype=np.intp)
        self.starts = np.flatnonzero(np.r_[True, trade_rows[1:] != trade_rows[:-1]])
        self.trade_columns = trade_rows[self.starts]
        if known:
            self.payoffs = np.asarray([r.known_payoff for r in rows], dtype=np.float64)
        else:
            self.start = _Points.bind(tuple(r.start for r in rows))
            self.end = _Points.bind(tuple(r.end for r in rows))
            self.accrual = np.asarray([r.index_accrual for r in rows], dtype=np.float64)
            self.expiry_sqrt = np.asarray([r.expiry_sqrt for r in rows], dtype=np.float64)
            self.vol_cols = np.asarray([r.vol_column for r in rows], dtype=np.intp)
            self.strikes = backend.array(np.asarray([r.strike for r in rows], dtype=np.float64))

    def evaluate(self, logs, levels):
        if self.known:
            payoffs = self.payoffs
        else:
            forward = simple_forward_from_discounts(
                self.start.discounts(logs), self.end.discounts(logs), self.accrual)
            stddev = levels[:, self.vol_cols] * self.expiry_sqrt
            # Existing stable graph is mathematically identical for NumPy
            # and Torch (including extreme tails). Only the option primitive
            # uses the optional Torch backend; curve geometry stays NumPy.
            option = bachelier_graph_value(
                self.backend.array(forward), self.strikes,
                self.backend.array(stddev), self.call, ops=self.backend)
            payoffs = (option if self.backend.identity.name == "numpy"
                       else option.detach().numpy())
        values = payoffs * self.payment.discounts(logs)
        values *= self.scale
        return np.add.reduceat(values, self.starts, axis=1)


class _PreparedOptionlets:
    """Bind immutable resolved labels once, sum known/future then convert."""

    def __init__(self, rows, backend):
        trades = tuple(sorted({r.trade for r in rows}))
        columns = {trade: j for j, trade in enumerate(trades)}
        self.trades = np.asarray(trades, dtype=np.intp)
        known = tuple(r for r in rows if r.known_payoff is not None)
        calls = tuple(r for r in rows if r.known_payoff is None and r.call)
        puts = tuple(r for r in rows if r.known_payoff is None and not r.call)
        # Full source grouping only; disjoint future cap/put sides never
        # reorder cashflows within a trade. Known and future sums are
        # combined in the same order as evaluate_capfloor_npv.
        self.groups = tuple(
            _OptionletGroup(group, columns, backend, known=is_known, call=call)
            for group, is_known, call in ((known, True, False), (calls, False, True), (puts, False, False))
            if group)

    def add_values(self, logs, levels, conversion, npvs):
        local = np.zeros((len(levels), len(self.trades)), dtype=np.float64)
        for group in self.groups:
            local[:, group.trade_columns] += group.evaluate(logs, levels)
        npvs[:, self.trades] = local * conversion[:, self.trades]
