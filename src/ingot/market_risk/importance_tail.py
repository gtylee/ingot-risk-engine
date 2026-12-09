"""Exact discrete self-normalized and direct Gaussian likelihood-ratio tails."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from numbers import Real

import numpy as np

from ingot.market_risk.empirical_tail import (
    EmpiricalWeights, contains_masked_array, finite_vector, validate_confidence,
)
from ingot.market_risk.exact_reference import TailRisk


@dataclass(frozen=True, slots=True)
class ImportanceTailEstimate:
    """Tail result and design diagnostics, not a confidence interval."""
    method: str
    risk: TailRisk
    mean_weight: float
    weight_effective_sample_size: float
    tail_effective_sample_size: float
    tail_count: int
    tail_cutoff: float
    strict_survival_at_var: float
    inclusive_survival_at_var: float


def _inputs(losses, likelihood_ratios):
    values = finite_vector(losses, "scenario losses")
    weights = finite_vector(likelihood_ratios, "raw likelihood ratios", size=len(values))
    if np.any(weights <= 0.):
        raise ValueError("raw likelihood ratios must be strictly positive")
    return values, weights


def _ess(weights):
    scale = np.max(weights)
    if scale <= 0.:
        return 0.
    w = weights / scale
    return fsum(map(float, w))**2 / fsum(float(x)*float(x) for x in w)


def _direct_tail(distribution, level, q, target):
    """Consume raw LR/N mass exactly, not self-normalized sample mass."""
    total = distribution.total * q.denominator
    if total <= target:
        raise ValueError("direct LR survival estimate cannot identify a finite tail crossing")
    cumulative = 0
    for loss, mass in zip(reversed(distribution.losses), reversed(distribution.masses), strict=True):
        cumulative += mass * q.denominator
        if cumulative > target:
            var = loss
            break

    # The exact discrete tail accounts for fractional masses and ties.
    remaining = target
    numerator, denominator = 0, 1
    for loss, mass in zip(reversed(distribution.losses), reversed(distribution.masses), strict=True):
        amount = min(remaining, mass * q.denominator)
        loss_num, loss_den = loss.as_integer_ratio()
        if loss_den > denominator:
            numerator *= loss_den // denominator
            denominator = loss_den
        numerator += amount * loss_num * (denominator // loss_den)
        remaining -= amount
        if not remaining:
            cutoff = loss
            break
    es = float(Fraction(numerator, target * denominator))
    return TailRisk(level, var, es), cutoff


def _tail_at_level(values, scaled, dist, raw_total, level, method,
                   denominator, survival_weights, mean_weight, weight_ess):
    q = Fraction(str(level))
    target = (q.denominator - q.numerator) * raw_total
    if method == "self_normalized":
        empirical = dist.tail(level)
        risk = TailRisk(level, empirical.var, empirical.expected_shortfall)
        cutoff = empirical.tail_cutoff
    else:
        risk, cutoff = _direct_tail(dist, level, q, target)

    strict = values > cutoff
    boundary = values == cutoff
    # Fractional consumption of tied boundary rows is proportional to their
    # weights, so the tail ESS does not depend on input/shuffle order.
    consumed = np.zeros_like(scaled)
    consumed[strict] = scaled[strict]
    strict_mass = sum(mass for loss, mass in zip(dist.losses, dist.masses, strict=True)
                      if loss > cutoff) * q.denominator
    boundary_mass = sum(mass for loss, mass in zip(dist.losses, dist.masses, strict=True)
                        if loss == cutoff) * q.denominator
    exact_fraction = Fraction(target - strict_mass, boundary_mass)
    if not 0 < exact_fraction <= 1:
        raise ArithmeticError("invalid likelihood-ratio tail boundary fraction")
    consumed[boundary] = float(exact_fraction) * scaled[boundary]

    def survival(mask):
        return fsum(float(x) / denominator for x in survival_weights[mask])

    return ImportanceTailEstimate(
        method, risk, mean_weight, weight_ess, _ess(consumed),
        int(np.count_nonzero(strict | boundary)), cutoff,
        survival(values > risk.var), survival(values >= risk.var),
    )


def estimate_likelihood_ratio_tails(losses, likelihood_ratios, confidence_levels, *,
                                    method="self_normalized"):
    """Estimate P VaR and ES from IID proposal draws and genuine raw p/q.

    Self-normalized uses the existing exact weighted empirical reducer.
    Direct inverts the unnormalized strict survival estimate sum(w*I)/N,
    then estimates ES from the same raw tail mass (VaR + weighted excess / alpha).
    No plug-in quantile is unbiased at finite N. For a *fixed* threshold, the
    raw survival and excess means are unbiased when likelihood ratios are valid.
    Multiple levels reuse a single exact sorted, weighted loss distribution.
    """
    if contains_masked_array(confidence_levels):
        raise ValueError("confidence levels must not contain masked arrays")
    levels = tuple(validate_confidence(level) for level in confidence_levels)
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("confidence levels must be nonempty and unique")
    values, weights = _inputs(losses, likelihood_ratios)
    dist = EmpiricalWeights.from_weights(len(weights), weights).ordered(values)
    scaled = weights / float(np.max(weights))
    if method == "self_normalized":
        raw_total = dist.total
        denominator = fsum(map(float, scaled))
        survival_weights = scaled
    elif method == "direct":
        common = max(float(w).as_integer_ratio()[1] for w in weights)
        raw_total = len(weights) * common
        denominator = float(len(weights))
        survival_weights = weights
    else:
        raise ValueError("importance tail method must be self_normalized or direct")

    mean_weight = fsum(float(w) / len(weights) for w in weights)
    weight_ess = _ess(weights)
    return tuple(
        _tail_at_level(values, scaled, dist, raw_total, level, method,
                       denominator, survival_weights, mean_weight, weight_ess)
        for level in levels
    )


def estimate_likelihood_ratio_tail(losses, likelihood_ratios, confidence: float, *,
                                   method="self_normalized"):
    """Single-confidence convenience for estimate_likelihood_ratio_tails."""
    return estimate_likelihood_ratio_tails(
        losses, likelihood_ratios, (confidence,), method=method,
    )[0]


def direct_likelihood_ratio_survival(losses, likelihood_ratios, threshold: float):
    """Unnormalized strict survival estimate (not clamped to [0,1])."""
    values, weights = _inputs(losses, likelihood_ratios)
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real) or not isfinite(threshold):
        raise ValueError("survival threshold must be finite real")
    return fsum(float(w) / len(weights) for w in weights[values > threshold])


__all__ = ["ImportanceTailEstimate", "estimate_likelihood_ratio_tail",
           "estimate_likelihood_ratio_tails", "direct_likelihood_ratio_survival"]
