"""Exact full-revaluation P-measure reference and weighted empirical loss tail."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
from numbers import Real

import numpy as np

from ingot.market_risk.shocks import MarketShockBatch, _currency, _finite_array, _identifier, _validated_weights
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation


def _confidence(value: float) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not 0 < value < 1 or not isfinite(value)):
        raise ValueError("confidence must be a finite number strictly between zero and one")
    level = float(value)
    if not 0 < level < 1:
        raise ValueError("confidence is not representable strictly between zero and one")
    return level


@dataclass(frozen=True, slots=True)
class TailRisk:
    """VaR/ES in the same currency/unit as the signed scenario losses."""

    confidence: float
    var: float
    expected_shortfall: float

    def __post_init__(self) -> None:
        _confidence(self.confidence)
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                for value in (self.var, self.expected_shortfall))
                or not isfinite(self.var) or not isfinite(self.expected_shortfall)
                or self.expected_shortfall < self.var):
            raise ValueError("tail risk requires finite VaR and ES >= VaR")


class _WeightedLossDistribution:
    """Sorted losses and exact integer masses of the supplied float64 weights."""

    def __init__(self, losses, weights) -> None:
        raw = np.asarray(losses)
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError("losses must be a nonempty one-dimensional array")
        losses = _finite_array(losses, label="scenario losses", shape=raw.shape)
        weights = _validated_weights(weights, count=len(losses))
        selected = np.flatnonzero(weights > 0)
        order = selected[np.argsort(losses[selected], kind="stable")]
        self.losses = losses[order]
        # Every finite float64 is exactly a rational with a power-of-two
        # denominator. Align those denominators; no cumulative floating
        # normalization error at a mass boundary, even for 99.9%/large samples.
        ratios = [float(weights[i]).as_integer_ratio() for i in order]
        denominator = max(d for _, d in ratios)
        self.masses = tuple(n * (denominator // d) for n, d in ratios)
        self.total = sum(self.masses)

    def tail(self, confidence: float) -> TailRisk:
        level = _confidence(confidence)
        # The shortest decimal spelling of a float specifies its intended
        # confidence (e.g. .999 means 999/1000, not its binary approximation).
        q = Fraction(str(level))
        n, d = q.numerator, q.denominator
        threshold = self.total * n
        cumulative = 0
        for loss, mass in zip(self.losses, self.masses, strict=True):
            cumulative += mass * d
            if cumulative >= threshold:
                var = float(loss)
                break
        else:  # defensive: positive total and q < 1 guarantee a hit
            raise ArithmeticError("weighted quantile does not have a positive-mass observation")

        # Fractional upper-tail mass, taking only the amount needed at its
        # endpoint. This avoids the common error of averaging all L >= VaR,
        # which may overcount an atom or ties at the quantile. Weighted sums
        # of binary-float losses are accumulated as integers and converted
        # to float once, so cancellation, extreme finite scales and ties
        # cannot change the rank or cause overflow in an intermediate sum.
        tail_mass = self.total * (d - n)
        remaining = tail_mass
        loss_numerator, loss_denominator = 0, 1
        for loss, mass in zip(reversed(self.losses), reversed(self.masses), strict=True):
            amount = min(remaining, mass * d)
            loss_num, loss_den = float(loss).as_integer_ratio()
            if loss_den > loss_denominator:
                loss_numerator *= loss_den // loss_denominator
                loss_denominator = loss_den
            loss_numerator += amount * loss_num * (loss_denominator // loss_den)
            remaining -= amount
            if not remaining:
                break
        if remaining:
            raise ArithmeticError("weighted tail did not exhaust its exact mass")
        es = float(Fraction(loss_numerator, tail_mass * loss_denominator))
        return TailRisk(confidence=level, var=var, expected_shortfall=es)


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
    _confidence(confidence)
    return _WeightedLossDistribution(losses, weights).tail(confidence)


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
    npvs: np.ndarray = field(init=False, repr=False)
    losses: np.ndarray = field(init=False, repr=False)
    weights: np.ndarray = field(init=False, repr=False)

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
        count = len(scenarios)
        npvs = _finite_array([row.valuation.npv for row in scenarios],
                             label="scenario NPVs", shape=(count,))
        with np.errstate(over="ignore", invalid="ignore"):
            losses = _finite_array(self.base.npv - npvs, label="scenario losses", shape=(count,))
        levels = tuple(_confidence(level) for level in self.confidence_levels)
        if not levels or len(levels) != len(set(levels)):
            raise ValueError("exact risk requires unique confidence levels")
        weights = _validated_weights([row.weight for row in scenarios], count=count)
        distribution = _WeightedLossDistribution(losses, weights)
        object.__setattr__(self, "confidence_levels", levels)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "tail_risk", tuple(distribution.tail(level) for level in levels))
        object.__setattr__(self, "npvs", npvs)
        object.__setattr__(self, "losses", losses)
        object.__setattr__(self, "weights", weights)

    @property
    def scenario_ids(self) -> tuple[str, ...]:
        return tuple(item.scenario_id for item in self.scenarios)


def run_exact_market_risk(
    batch: MarketShockBatch,
    evaluate: Callable[[Mapping[RiskFactorKey, float]], ScenarioValuation],
    confidence_levels: Sequence[float] = (.99, .999),
) -> ExactMarketRiskResult:
    """Reprice the explicit base and each scenario via the injected evaluator.

    The evaluator is bound by its caller to the portfolio, unchanged market
    inputs, source dependencies and reporting currency of the batch, and must
    return a real valuation receipt for each absolute target-level mapping.
    The callback owns market rebuilding, pricing, caching and FX conversion;
    this function never assumes the first row is base or approximates any
    price. A failed valuation aborts the complete result. All rows are priced
    in input order, even those with zero statistical weight.
    """
    if not isinstance(batch, MarketShockBatch) or not callable(evaluate):
        raise TypeError("exact market risk requires MarketShockBatch and a callable evaluator")
    levels = tuple(_confidence(level) for level in confidence_levels)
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
