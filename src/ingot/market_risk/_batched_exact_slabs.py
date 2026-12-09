"""NumPy scenario-slab arithmetic on the already resolved INGOT geometry."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.products.fx_forward import deliverable_fx_forward_value
from ingot.sensitivity.repricing import ScenarioValuation


def valuation_receipt(plan_identity, row, npv):
    fingerprint = sha256(plan_identity.encode() + row.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
    return ScenarioValuation(float(npv), fingerprint)


@dataclass(slots=True)
class _Points:
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray

    @classmethod
    def bind(cls, points):
        return cls(np.asarray([p.left for p in points], dtype=np.intp),
                   np.asarray([p.right for p in points], dtype=np.intp),
                   np.asarray([p.weight for p in points], dtype=np.float64))

    def discounts(self, logs):
        # Batched application of the existing resolved log-DF interpolation
        # coordinates; this is the same affine log-DF stencil as the scalar
        # NumericalBackend evaluator, not a new interpolation convention.
        left = np.take(logs, self.left, axis=1)
        delta = np.take(logs, self.right, axis=1)
        delta -= left
        delta *= self.weight
        delta += left
        np.exp(delta, out=delta)
        if not np.all(np.isfinite(delta)) or np.any(delta <= 0.0):
            raise ValueError("scenario produces invalid discount factors")
        return delta


def workspace_per_row(plan):
    """Conservative simultaneously live numerical-array allowance in bytes."""
    return 8 * (16 * len(plan._flows) + 12 * len(plan._fx_trades)
                + 7 * len(plan.trade_ids) + 4 * len(plan.factor_keys) + 8)


class _PreparedSlabs:
    """Bind reusable typed array geometry once; scenario slabs own temporaries."""

    def __init__(self, plan):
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
            raise ValueError("scenario FX spots must be positive")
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
        if not np.isfinite(result).all():
            raise ValueError("scenario produces nonfinite trade present values")
        return result
