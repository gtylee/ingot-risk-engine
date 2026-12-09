"""Immutable output records for the prepared absolute-level pricing API."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.market_risk.empirical_tail import contains_masked_array
from ingot.numerical.tensor_contracts import BackendIdentity


def _ids(scenario_ids, base_id):
    if isinstance(scenario_ids, (str, bytes)):
        raise ValueError("scenario IDs must be an ordered sequence")
    if contains_masked_array(scenario_ids) or contains_masked_array(base_id):
        raise ValueError("scenario and base IDs must not contain masked arrays")
    ids = tuple(scenario_ids)
    valid = lambda item: (type(item) is int or isinstance(item, str)
                          and bool(item.strip()) and item == item.strip())
    if (not ids or not valid(base_id) or any(not valid(item) for item in ids)
            or len(set(ids)) != len(ids) or base_id in ids):
        raise ValueError("scenario and explicit base IDs must be nonempty and unique")
    return ids


@dataclass(frozen=True, slots=True)
class BatchedExactResult:
    """Scenario PVs and loss sign (base minus scenario)."""

    plan_identity: str
    axis_identity: str
    reporting_currency: str
    scenario_ids: tuple[str | int, ...]
    base_id: str | int
    trade_ids: tuple[str, ...]
    base_trade_npvs: Float64Array
    base_npv: float
    portfolio_npvs: Float64Array
    losses: Float64Array
    trade_npvs: Float64Array | None
    values_sha256: str
    slab_rows: int
    measure: str = "P"
    representation: str = "absolute_built_zero_nodes_and_oriented_spot"
    optionlet_backend: BackendIdentity | None = None

    def __post_init__(self):
        ids = _ids(self.scenario_ids, self.base_id)
        if isinstance(self.trade_ids, (str, bytes)):
            raise ValueError("trade IDs must be an ordered sequence")
        if contains_masked_array(self.trade_ids):
            raise ValueError("trade IDs must not contain masked arrays")
        trades = tuple(self.trade_ids)
        if any(not isinstance(x, str) or not x.strip() or x != x.strip() for x in trades):
            raise ValueError("trade IDs must be nonempty, unpadded strings")
        object.__setattr__(self, "scenario_ids", ids)
        object.__setattr__(self, "trade_ids", trades)
        n, t = len(ids), len(trades)
        arrays = (self.base_trade_npvs, self.portfolio_npvs, self.losses)
        linear = self.representation == "absolute_built_zero_nodes_and_oriented_spot"
        optionlets = self.representation == "absolute_built_zero_nodes_oriented_spot_and_flat_normal_vol"
        if (self.measure != "P" or not (linear or optionlets)
                or (linear and self.optionlet_backend is not None)
                or (optionlets and (not isinstance(self.optionlet_backend, BackendIdentity)
                                    or self.optionlet_backend.device != "cpu"))
                or not n or not t or len(set(self.trade_ids)) != t
                or not isinstance(self.reporting_currency, str)
                or len(self.reporting_currency) != 3 or not self.reporting_currency.isascii()
                or not self.reporting_currency.isalpha() or not self.reporting_currency.isupper()
                or any(not isinstance(v, Float64Array) for v in arrays)
                or (self.trade_npvs is not None and not isinstance(self.trade_npvs, Float64Array))
                or any(not isinstance(v, str) or len(v) != 64 or
                       any(c not in "0123456789abcdef" for c in v)
                       for v in (self.plan_identity, self.axis_identity, self.values_sha256))
                or self.base_trade_npvs.shape != (t,)
                or self.portfolio_npvs.shape != (n,)
                or self.losses.shape != (n,)
                or (self.trade_npvs is not None and self.trade_npvs.shape != (n, t))
                or isinstance(self.base_npv, (bool, np.bool_)) or not isfinite(self.base_npv)
                or self.base_npv != float(np.sum(self.base_trade_npvs.array))
                or (self.trade_npvs is not None and not np.array_equal(
                    self.portfolio_npvs.array, np.sum(self.trade_npvs.array, axis=1)))
                or not np.array_equal(self.losses.array, self.base_npv - self.portfolio_npvs.array)
                or type(self.slab_rows) is not int or not 1 <= self.slab_rows <= n):
            raise ValueError("invalid batched exact scenario result")
