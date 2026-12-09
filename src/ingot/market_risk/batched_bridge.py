"""Source-authenticated adapter from P-measure shocks to exact batched risk."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ingot.market_risk._batched_exact_result import _ids
from ingot.market_risk._batched_exact_slabs import (
    _PreparedSlabs, valuation_receipt, workspace_per_row,
)
from ingot.market_risk.batched_exact import BatchedExactPlan
from ingot.market_risk.empirical_tail import contains_masked_array, validate_confidence
from ingot.market_risk.exact_reference import (
    ExactMarketRiskResult, ExactScenarioReceipt,
)
from ingot.market_risk.shocks import MarketShockBatch
from ingot.numerical.backend import NumericalBackend


def run_batched_market_risk(
    plan: BatchedExactPlan,
    batch: MarketShockBatch,
    confidence_levels: Sequence[float] = (.99, .999),
    *,
    workspace_bytes: int = 32 * 1024**2,
    max_output_bytes: int = 64 * 1024**2,
    optionlet_backend: NumericalBackend | None = None,
) -> ExactMarketRiskResult:
    """Price the typed batch with one compiled plan and bounded absolute slabs.

    The complete ordered physical definitions (including representation, units,
    currency and source type/key), reporting currency and exact base levels
    must match. No reordering, FX conversion of the output denomination,
    dependency substitution, or quote-to-node transformation is implicit.
    The optional float64 CPU Torch backend is used only for the shared
    normal optionlet kernel (no approximation or differentiation).
    Every scenario gets an exact receipt, including zero-weight scenarios.
    The base is separately valued; the batch's original weights and digest
    feed the same empirical loss-tail reducer as the scalar reference.

    Workspace budgets bound live numerical slab arrays; max_output_bytes
    bounds retained numeric NPV/loss/weight vectors, not Python receipts,
    immutable source inputs, geometry, or the empirical reducer's temporaries.
    """
    if not isinstance(plan, BatchedExactPlan) or not isinstance(batch, MarketShockBatch):
        raise TypeError("typed exact plan and MarketShockBatch required")
    if batch.measure != "P":
        raise ValueError("batched market risk requires P measure")
    if batch.reporting_currency != plan.reporting_currency:
        raise ValueError("reporting currency differs from the authenticated exact plan")
    if batch.risk_axis != plan.risk_axis:
        raise ValueError("batch physical RiskAxis definitions and order differ from the exact plan")
    base = np.asarray(plan.base_values, dtype=np.float64)
    # Match canonical little-endian binary64 coordinates, including signed zero.
    if batch.base_array.astype("<f8", copy=False).tobytes() != base.astype("<f8", copy=False).tobytes():
        raise ValueError("batch base levels differ from the authenticated exact plan")
    ids = _ids(batch.scenario_ids, batch.base_id)
    if contains_masked_array(confidence_levels):
        raise ValueError("confidence levels must not contain masked arrays")
    levels = tuple(validate_confidence(level) for level in confidence_levels)
    if not levels or len(levels) != len(set(levels)):
        raise ValueError("confidence levels must be nonempty and unique")
    if (type(workspace_bytes) is not int or workspace_bytes <= 0
            or type(max_output_bytes) is not int or max_output_bytes <= 0):
        raise ValueError("positive integer workspace and output budgets required")

    n = len(ids)
    # Include bounded shock-row selection and immutable absolute level snapshot
    # alongside the same conservative pricing workspace used by the raw API.
    per_row = workspace_per_row(plan) + 8 * (6 * len(plan.factor_keys) + 8)
    slab_rows = min(n, workspace_bytes // per_row)
    if slab_rows < 1:
        raise ValueError("workspace cannot hold one exact pricing row")
    if 8 * 3 * n > max_output_bytes:
        raise ValueError("requested exact market-risk output exceeds the explicit byte limit")

    prepared = _PreparedSlabs(plan, optionlet_backend=optionlet_backend)
    weights = batch.weights
    receipts: list[ExactScenarioReceipt] = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            base_npv = np.sum(prepared.reprice(base[None, :])[0], dtype=np.float64)
            base_valuation = valuation_receipt(plan.identity, base, base_npv)
            for lo in range(0, n, slab_rows):
                hi = min(n, lo + slab_rows)
                values = batch.scenario_value_matrix(indices=range(lo, hi))
                npvs = np.sum(prepared.reprice(values), axis=1, dtype=np.float64)
                for i, (row, npv) in enumerate(zip(values, npvs, strict=True), start=lo):
                    receipts.append(ExactScenarioReceipt(
                        scenario_id=ids[i],
                        weight=float(weights[i]),
                        valuation=valuation_receipt(plan.identity, row, npv),
                    ))
    except FloatingPointError as exc:
        raise ValueError("nonfinite arithmetic in exact P-scenario repricing") from exc
    return ExactMarketRiskResult(
        batch_digest=batch.digest,
        reporting_currency=batch.reporting_currency,
        base_id=batch.base_id,
        base=base_valuation,
        scenarios=tuple(receipts),
        confidence_levels=levels,
    )


__all__ = ["run_batched_market_risk"]
