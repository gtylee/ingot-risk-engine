"""NumPy scenario-slab arithmetic on the already resolved INGOT geometry."""
from __future__ import annotations

from hashlib import sha256

import numpy as np

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.market_risk._batched_exact_geometry import _Points
from ingot.market_risk._batched_exact_optionlets import _PreparedOptionlets
from ingot.numerical.backend import NumericalBackend
from ingot.products.fx_forward import deliverable_fx_forward_value
from ingot.sensitivity.repricing import ScenarioValuation


def valuation_receipt(plan_identity, row, npv):
    fingerprint = sha256(plan_identity.encode() + row.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
    return ScenarioValuation(float(npv), fingerprint)


def workspace_per_row(plan):
    """Conservative simultaneously live numerical-array allowance in bytes."""
    return 8 * (16 * len(plan._flows) + 12 * len(plan._fx_trades)
                + 96 * len(plan._optionlets) + 7 * len(plan.trade_ids) + 4 * len(plan.factor_keys) + 8)


class _PreparedSlabs:
    """Bind reusable typed array geometry once; scenario slabs own temporaries."""

    def __init__(self, plan, *, optionlet_backend=None):
        backend = NumericalBackend.numpy() if optionlet_backend is None else optionlet_backend
        if not isinstance(backend, NumericalBackend) or backend.identity.device != "cpu":
            raise ValueError("exact optionlet backend must be explicit float64 NumPy or CPU Torch")
        self.optionlet_backend = backend.identity
        self.optionlets = (_PreparedOptionlets(plan._optionlets, backend)
                           if plan._optionlets else None)
        self.n_rates = len(plan.node_times)
        self.times = np.asarray(plan.node_times, dtype=np.float64)
        self.trade_count = len(plan.trade_ids)
        flows, fx = plan._flows, plan._fx_trades
        self.payment = _Points.bind(tuple(f.payment for f in flows))
        self.start = _Points.bind(tuple(f.start for f in flows))
        self.end = _Points.bind(tuple(f.end for f in flows))
        self.accrual = np.asarray([f.accrual for f in flows], dtype=np.float64)
        self.constant = np.asarray([f.constant for f in flows], dtype=np.float64)
        self.slope = np.asarray([f.slope for f in flows], dtype=np.float64)
        self.spread = np.asarray([f.spread for f in flows], dtype=np.float64)
        flow_trades = np.asarray([f.trade for f in flows], dtype=np.intp)
        self.flow_starts = (np.flatnonzero(np.r_[True, flow_trades[1:] != flow_trades[:-1]])
                            if len(flow_trades) else np.empty(0, dtype=np.intp))
        self.swap_rows = flow_trades[self.flow_starts]
        self.fx_rows = np.asarray([f.trade for f in fx], dtype=np.intp)
        self.bought = _Points.bind(tuple(f.bought for f in fx))
        self.sold = _Points.bind(tuple(f.sold for f in fx))
        self.bought_amount = np.asarray([f.bought_amount for f in fx], dtype=np.float64)
        self.sold_amount = np.asarray([f.sold_amount for f in fx], dtype=np.float64)
        self.bought_foreign = np.asarray([f.bought_foreign for f in fx], dtype=bool)
        self.foreign_rows = np.asarray(
            [i for i, (col, _) in enumerate(plan._conversion) if col >= 0], dtype=np.intp)
        self.foreign_columns = np.asarray(
            [col for col, _ in plan._conversion if col >= 0], dtype=np.intp)
        self.reciprocal_mask = np.asarray(
            [inverse for col, inverse in plan._conversion if col >= 0], dtype=bool)

    def reprice(self, values):
        if np.any(values[:, self.n_rates:] <= 0.0):
            raise ValueError("scenario FX spots and flat normal optionlet vols must be positive")
        n = len(values)
        logs = np.empty((n, self.n_rates + 1), dtype=np.float64)
        logs[:, 0] = 0.0
        np.multiply(values[:, :self.n_rates], -self.times, out=logs[:, 1:])
        conversion = np.ones((n, self.trade_count), dtype=np.float64)
        if len(self.foreign_rows):
            spot = values[:, self.foreign_columns]
            spot[:, self.reciprocal_mask] = 1.0 / spot[:, self.reciprocal_mask]
            conversion[:, self.foreign_rows] = spot
        result = np.zeros_like(conversion)
        if len(self.flow_starts):
            payment = self.payment.discounts(logs)
            start, end = self.start.discounts(logs), self.end.discounts(logs)
            # Reuse the existing shared index simple-forward formula. The
            # constant/slope/spread are compiled exact contractual cashflows.
            forward = simple_forward_from_discounts(start, end, self.accrual)
            del start, end
            forward += self.spread
            forward *= self.slope
            forward += self.constant
            forward *= payment
            local = np.add.reduceat(forward, self.flow_starts, axis=1)
            result[:, self.swap_rows] = local * conversion[:, self.swap_rows]
        if len(self.fx_rows):
            direct = conversion[:, self.fx_rows]
            bought_fx = np.where(self.bought_foreign, direct, 1.0)
            sold_fx = np.where(self.bought_foreign, 1.0, direct)
            result[:, self.fx_rows] = deliverable_fx_forward_value(
                self.bought_amount, self.bought.discounts(logs), bought_fx,
                self.sold_amount, self.sold.discounts(logs), sold_fx,
            )
        if self.optionlets is not None:
            self.optionlets.add_values(logs, values, conversion, result)
        if not np.isfinite(result).all():
            raise ValueError("scenario produces nonfinite trade present values")
        return result
