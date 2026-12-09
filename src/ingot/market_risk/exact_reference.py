"""Exact full-revaluation P-measure reference and weighted empirical loss tail."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from math import isfinite
from numbers import Real

import numpy as np

from ingot.market_risk.empirical_tail import EmpiricalWeights, finite_vector, validate_confidence
from ingot.exposure.array_storage import Float64Array
from ingot.market_risk.shocks import (
    MarketShockBatch, _currency, _finite_storage, _identifier, _reject_masked,
    _validated_weights,
)
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation


@dataclass(frozen=True, slots=True)
class TailRisk:
    """VaR/ES in the same currency/unit as the signed scenario losses."""

    confidence: float
    var: float
    expected_shortfall: float

    def __post_init__(self) -> None:
        validate_confidence(self.confidence)
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                for value in (self.var, self.expected_shortfall))
                or not isfinite(self.var) or not isfinite(self.expected_shortfall)
                or self.expected_shortfall < self.var):
            raise ValueError("tail risk requires finite VaR and ES >= VaR")


def weighted_var_es(losses, weights, confidence: float) -> TailRisk:
    """Left weighted empirical VaR and fractional-tail expected shortfall.

    Losses are positive downside (`base PV - scenario PV`), not gains. Signed
    losses are valid, so VaR/ES may be negative; they are not floored at zero.
    For positive masses w, VaR is the smallest observed loss for which cumulative
    mass is at least confidence × total mass. ES is the integral of this
    quantile over the upper (1-confidence) fraction of the distribution,
    divided by that fraction. In a discrete sample it uses fractional mass at
    the threshold, including ties without overcounting. Zero masses do not
    participate. Confidence is interpreted by the float's decimal spelling;
    finite float64 weights are used at their exact represented values.

    This is exact for the supplied finite scenario sample, not a claim of
    distributional precision or statistical confidence in an extreme quantile.
    """
    level = validate_confidence(confidence)
    _reject_masked(losses, label="scenario losses")
    values = finite_vector(losses, "scenario losses")
    raw_weights = _validated_weights(weights, count=len(values))
    tail = EmpiricalWeights.from_weights(len(values), raw_weights.array).ordered(values).tail(level)
    return TailRisk(tail.confidence, tail.var, tail.expected_shortfall)


@dataclass(frozen=True, slots=True)
class ExactScenarioReceipt:
    """Receipt for one ordered valuation, including zero-weight rows."""

    scenario_id: str
    weight: float
    valuation: ScenarioValuation

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario receipt requires an ID")
        if (isinstance(self.weight, (bool, np.bool_)) or not isinstance(self.weight, Real)
                or self.weight < 0 or not isfinite(self.weight)):
            raise ValueError("scenario receipt weight must be nonnegative and finite")
        if not isinstance(self.valuation, ScenarioValuation):
            raise TypeError("exact scenario receipt requires a ScenarioValuation")


@dataclass(frozen=True, slots=True, eq=False)
class ExactMarketRiskResult:
    """Full valuation receipts, immutable loss vectors and correct sample risk."""

    batch_digest: str
    reporting_currency: str
    base_id: str
    base: ScenarioValuation
    scenarios: tuple[ExactScenarioReceipt, ...]
    confidence_levels: tuple[float, ...]
    tail_risk: tuple[TailRisk, ...] = field(init=False)
    _npv_storage: Float64Array = field(init=False, repr=False)
    _loss_storage: Float64Array = field(init=False, repr=False)
    _weight_storage: Float64Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.batch_digest, str) or len(self.batch_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.batch_digest)):
            raise ValueError("exact risk requires the source batch SHA-256 digest")
        object.__setattr__(self, "reporting_currency", _currency(self.reporting_currency))
        object.__setattr__(self, "base_id", _identifier(self.base_id, "base market ID"))
        scenarios = tuple(self.scenarios)
        if (not isinstance(self.base, ScenarioValuation) or not scenarios
                or any(not isinstance(row, ExactScenarioReceipt) for row in scenarios)
                or len({row.scenario_id for row in scenarios}) != len(scenarios)):
            raise ValueError("exact risk requires a base and unique ordered valuation receipts")
        if self.base_id in {row.scenario_id for row in scenarios}:
            raise ValueError("scenario and explicit base IDs must be distinct")
        count = len(scenarios)
        npvs = _finite_storage([row.valuation.npv for row in scenarios],
                               label="scenario NPVs", shape=(count,))
        with np.errstate(over="ignore", invalid="ignore"):
            losses = _finite_storage(self.base.npv - npvs.array, label="scenario losses", shape=(count,))
        levels = tuple(validate_confidence(level) for level in self.confidence_levels)
        if not levels or len(levels) != len(set(levels)):
            raise ValueError("exact risk requires unique confidence levels")
        weights = _validated_weights([row.weight for row in scenarios], count=count)
        distribution = EmpiricalWeights.from_weights(count, weights.array).ordered(losses.array)
        tails = tuple(distribution.tail(level) for level in levels)
        object.__setattr__(self, "confidence_levels", levels)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "tail_risk", tuple(
            TailRisk(tail.confidence, tail.var, tail.expected_shortfall) for tail in tails))
        object.__setattr__(self, "_npv_storage", npvs)
        object.__setattr__(self, "_loss_storage", losses)
        object.__setattr__(self, "_weight_storage", weights)

    @property
    def npvs(self) -> np.ndarray:
        return self._npv_storage.array

    @property
    def losses(self) -> np.ndarray:
        return self._loss_storage.array

    @property
    def weights(self) -> np.ndarray:
        return self._weight_storage.array

    @property
    def scenario_ids(self) -> tuple[str, ...]:
        return tuple(item.scenario_id for item in self.scenarios)


def run_exact_market_risk(
    batch: MarketShockBatch,
    evaluate: Callable[[Mapping[RiskFactorKey, float]], ScenarioValuation],
    confidence_levels: Sequence[float] = (.99, .999),
) -> ExactMarketRiskResult:
    """Reprice the explicit base and each scenario via the injected evaluator.

    External evaluators are bound by their caller to the portfolio, unchanged
    market inputs, source dependencies and reporting currency of the batch,
    and must
    return a real valuation receipt for each absolute target-level mapping.
    The callback owns market rebuilding, pricing, caching and FX conversion;
    this function never assumes the first row is base or approximates any
    price. A failed valuation aborts the complete result. All rows are priced
    in input order, even those with zero statistical weight. Built-in
    prepared plans require the separately checked typed batch bridge, not
    this generic callback lane.
    """
    if not isinstance(batch, MarketShockBatch) or not callable(evaluate):
        raise TypeError("exact market risk requires MarketShockBatch and a callable evaluator")
    # Built-in prepared pricing plans carry a marker because a value-only
    # callback cannot verify the shock axis, currency and base identity.
    # Do not import a concrete plan or create a dependency cycle.
    bound = evaluate
    while isinstance(bound, partial):
        bound = bound.func
    if getattr(bound, "_ingot_requires_typed_market_risk_bridge", False) is True:
        raise ValueError("prepared exact plan requires run_batched_market_risk for typed batch binding")
    levels = tuple(validate_confidence(level) for level in confidence_levels)
    if not levels or len(levels) != len(set(levels)):
        raise ValueError("confidence levels must be nonempty and unique")

    def price(values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        result = evaluate(values)
        if not isinstance(result, ScenarioValuation):
            raise TypeError("market risk evaluator must return ScenarioValuation")
        return result

    base = price(batch.base_values)
    scenarios = tuple(
        ExactScenarioReceipt(
            scenario_id=identity, weight=float(weight), valuation=price(batch.scenario_values(index))
        )
        for index, (identity, weight) in enumerate(zip(batch.scenario_ids, batch.weights, strict=True))
    )
    return ExactMarketRiskResult(
        batch_digest=batch.digest, reporting_currency=batch.reporting_currency,
        base_id=batch.base_id, base=base, scenarios=scenarios,
        confidence_levels=levels,
    )


__all__ = ["ExactMarketRiskResult", "ExactScenarioReceipt", "TailRisk",
           "run_exact_market_risk", "weighted_var_es"]
