"""Immutable source-bound contract geometry for exact P-scenario slabs."""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Mapping

import numpy as np

from ingot.domain.context import ValuationContext
from ingot.domain.risk_objective import RiskAxis
from ingot.market_risk._batched_exact_slabs import _PreparedSlabs, valuation_receipt, workspace_per_row
from ingot.market_risk.empirical_tail import contains_masked_array
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.log_discount import LogDiscountPoint
from ingot.risk_factors.types import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation


_PLAN_TOKEN = object()


@dataclass(frozen=True, slots=True)
class _Flow:
    trade: int
    payment: LogDiscountPoint
    start: LogDiscountPoint
    end: LogDiscountPoint
    accrual: float
    constant: float
    slope: float
    spread: float


@dataclass(frozen=True, slots=True)
class _FxTrade:
    trade: int
    bought: LogDiscountPoint
    sold: LogDiscountPoint
    bought_amount: float
    sold_amount: float
    bought_foreign: bool


@dataclass(frozen=True, slots=True)
class _Optionlet:
    trade: int
    payment: LogDiscountPoint
    start: LogDiscountPoint
    end: LogDiscountPoint
    index_accrual: float
    expiry_sqrt: float
    vol_column: int
    strike: float
    call: bool
    known_payoff: float | None
    scale: float


@dataclass(frozen=True, slots=True)
class BatchedExactPlan:
    """Factory-compiled, immutable geometry and explicit base physical levels.

    Canonical unique built curve/date nodes, oriented spot and flat normal vol quotes;
    original trade order and source-resolved coupon/delivery geometry.
    """

    context: ValuationContext
    trade_ids: tuple[str, ...]
    risk_axis: RiskAxis
    base_values: tuple[float, ...]
    node_times: tuple[float, ...]
    source_plan_ids: tuple[str, ...]
    _flows: tuple[_Flow, ...] = field(repr=False)
    _fx_trades: tuple[_FxTrade, ...] = field(repr=False)
    # One reporting conversion per original trade. (-1, False) means identity;
    # otherwise the physical factor column and whether the quote is reciprocal.
    _conversion: tuple[tuple[int, bool], ...] = field(repr=False)
    _optionlets: tuple[_Optionlet, ...] = field(default=(), repr=False)
    _token: InitVar[object] = None
    identity: str = field(init=False)

    def __post_init__(self, _token):
        if _token is not _PLAN_TOKEN:
            raise TypeError("use prepare_batched_exact to compile a source-bound plan")
        if (not self.trade_ids or len(set(self.trade_ids)) != len(self.trade_ids)
                or len(self.base_values) != len(self.risk_axis.keys)
                or len(self._conversion) != len(self.trade_ids)
                or not self.node_times
                or any(not isfinite(t) or t <= 0 for t in self.node_times)
                or any(not isfinite(v) for v in self.base_values)
                or any(v <= 0 for v in self.base_values[len(self.node_times):])):
            raise ValueError("invalid batched exact physical plan")
        source = (
            self.context, self.trade_ids, self.risk_axis.identity,
            self.base_values, self.node_times, self.source_plan_ids,
            self._flows, self._fx_trades, self._conversion,
        )
        # Legacy purely linear plan identity remains stable; optionlet
        # geometry is incorporated whenever this extra product is present.
        payload = repr(source if not self._optionlets else (*source, self._optionlets))
        object.__setattr__(self, "identity", sha256(payload.encode()).hexdigest())

    @property
    def factor_keys(self) -> tuple[RiskFactorKey, ...]:
        return self.risk_axis.keys

    @property
    def reporting_currency(self) -> str:
        return self.context.base_currency

    @property
    def cashflow_count(self) -> int:
        """Number of live linear swap flows; optionlets are counted separately."""
        return len(self._flows)

    @property
    def optionlet_count(self) -> int:
        return len(self._optionlets)

    @property
    def representation(self) -> str:
        return ("absolute_built_zero_nodes_oriented_spot_and_flat_normal_vol"
                if self._optionlets else "absolute_built_zero_nodes_and_oriented_spot")

    def evaluate_absolute(self, values: Mapping[RiskFactorKey, float], *,
                          workspace_bytes: int = 32*1024**2,
                          optionlet_backend: NumericalBackend | None = None) -> ScenarioValuation:
        """Low-level absolute valuation, not a batch-authenticated risk callback."""
        if not isinstance(values, Mapping) or set(values) != set(self.factor_keys):
            raise ValueError("exact absolute callback requires the plan's full physical axis")
        if type(workspace_bytes) is not int or workspace_bytes < workspace_per_row(self):
            raise ValueError("workspace cannot hold one exact pricing row")
        raw = tuple(values[key] for key in self.factor_keys)
        if contains_masked_array(raw):
            raise ValueError("absolute callback levels must not contain masked arrays")
        if any(isinstance(v, (bool, np.bool_)) or not isfinite(v) for v in raw):
            raise ValueError("absolute callback levels must be finite numeric values")
        row = np.asarray(raw, dtype=np.float64)[None, :]
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                prepared = _PreparedSlabs(self, optionlet_backend=optionlet_backend)
                npv = float(np.sum(prepared.reprice(row)[0], dtype=np.float64))
        except FloatingPointError as exc:
            raise ValueError("nonfinite arithmetic in exact P-scenario repricing") from exc
        return valuation_receipt(self.identity, row, npv)

    # The generic market-risk callback has no batch metadata. The canonical
    # adapter checks denomination, factor definitions and source base first.
    evaluate_absolute._ingot_requires_typed_market_risk_bridge = True
