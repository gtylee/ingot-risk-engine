"""Optional exact-subsample, proxy-stratified potential future exposure.

This is a design-based estimator of a finite equal-mass path population. The
proxy specifies only sampling strata. Every reported exposure comes from an
exact netting-set callback; no approximate mark enters the empirical CDF.
The ordinary full-path ORE-compatible nearest-rank PFE remains unchanged.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from math import isfinite, lcm, sqrt
from numbers import Real

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.exposure.proxy_stratification import (
    ExposurePoint, PathId, ProxyStratification, _digest_metadata, _finite_array,
    _probability,
)


@dataclass(frozen=True, slots=True)
class ProxyStratifiedPfeRequest:
    """One frozen equal-mass population, sample budget, draw seed and level."""
    stratification: ProxyStratification
    exact_budget: int
    seed: int
    confidence: float = .99

    def __post_init__(self) -> None:
        if type(self.stratification) is not ProxyStratification:
            raise ValueError("request requires a ProxyStratification")
        if (type(self.exact_budget) is not int
                or not len(self.stratification.strata) <= self.exact_budget
                <= self.stratification.population_size):
            raise ValueError("exact budget must cover every nonempty stratum and not exceed the population")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("sampling seed must be a nonnegative integer")
        object.__setattr__(self, "confidence", _probability(self.confidence, label="PFE confidence"))


@dataclass(frozen=True, slots=True)
class StratumSelection:
    """One independent within-stratum draw and its exact probability weights."""
    label: str
    population_count: int
    path_ids: tuple[PathId, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("stratum selection requires a nonempty label")
        if isinstance(self.path_ids, (str, bytes)) or np.ma.isMaskedArray(self.path_ids):
            raise ValueError("stratum selection requires ordered path IDs")
        ids = tuple(self.path_ids)
        if (type(self.population_count) is not int
                or not 0 < len(ids) <= self.population_count
                or any(type(i) not in {int, str} or i == "" for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("stratum selection requires unique typed IDs and valid counts")
        object.__setattr__(self, "path_ids", ids)

    @property
    def sample_count(self) -> int:
        return len(self.path_ids)


def _allocate_counts(stratum_sizes: tuple[int, ...], budget: int) -> tuple[int, ...]:
    """Near-equal exact counts, capped by bucket capacity; redistribute excess."""
    # Find the largest common integer water level whose capped total
    # fits the budget. Allocate residual single observations in declared
    # order only after establishing that level; early remainder allocation
    # can otherwise leave an unsaturated stratum two levels above another.
    low, high = 0, max(stratum_sizes)
    while low < high:
        middle = (low + high + 1) // 2
        if sum(min(size, middle) for size in stratum_sizes) <= budget:
            low = middle
        else:
            high = middle - 1
    counts = [min(size, low) for size in stratum_sizes]
    remaining = budget - sum(counts)
    for i, size in enumerate(stratum_sizes):
        if remaining and counts[i] < size:
            counts[i] += 1
            remaining -= 1
    if remaining:
        raise ArithmeticError("capped stratum allocation did not exhaust its budget")
    return tuple(counts)


def select_proxy_strata(request: ProxyStratifiedPfeRequest) -> tuple[StratumSelection, ...]:
    """Draw without replacement using independent PCG64 child streams.

    Sample sizes depend only on the frozen partition and budget. Each child
    stream samples uniformly from its own stratum. Return source-order IDs
    within a stratum, and concatenate strata in declared order.
    """
    if type(request) is not ProxyStratifiedPfeRequest:
        raise ValueError("a typed proxy-stratified PFE request is required")
    plan = request.stratification
    counts = _allocate_counts(tuple(item.size for item in plan.strata), request.exact_budget)
    child_seeds = np.random.SeedSequence(request.seed).spawn(len(plan.strata))
    source_ids = plan.point.identity.path_ids
    selections = []
    for item, count, child in zip(plan.strata, counts, child_seeds, strict=True):
        if count == item.size:
            positions = item.positions
        else:
            rng = np.random.Generator(np.random.PCG64(child))
            chosen = np.sort(rng.choice(item.size, size=count, replace=False))
            positions = tuple(item.positions[i] for i in chosen)
        selections.append(StratumSelection(
            label=item.label,
            population_count=item.size,
            path_ids=tuple(source_ids[i] for i in positions),
        ))
    return tuple(selections)


@dataclass(frozen=True, slots=True)
class ExactPfeSample:
    """Callback output: signed *net* marks after the declared exposure policy.

    For a closeout event these must be the complete closeout marks, not
    independent snapshots lacking history, fees, settlement or collateral.
    The value basis is already resolved by the callback; this estimator only
    applies the nonnegative part. Path IDs must be returned in requested order.
    """
    point: ExposurePoint
    path_ids: tuple[PathId, ...] = field(repr=False)
    signed_marks: Float64Array

    def __post_init__(self) -> None:
        if type(self.point) is not ExposurePoint:
            raise ValueError("exact sample requires the requested exposure point")
        if isinstance(self.path_ids, (str, bytes)) or np.ma.isMaskedArray(self.path_ids):
            raise ValueError("exact sample requires ordered path IDs")
        ids = tuple(self.path_ids)
        if (not ids or any(type(i) not in {int, str} or i == "" for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("exact sample path IDs must be nonempty and unique")
        marks = _finite_array(self.signed_marks, label="exact signed net marks")
        marks = Float64Array.from_values(marks, (len(ids),), name="exact signed net marks")
        object.__setattr__(self, "path_ids", ids)
        object.__setattr__(self, "signed_marks", marks)


ExactPfeEvaluator = Callable[[ExposurePoint, tuple[PathId, ...]], ExactPfeSample]


def _left_quantile(
    exposures: np.ndarray, selections: tuple[StratumSelection, ...],
    size: int, confidence: float,
) -> float:
    """Left CDF inverse with exact rational design weights N_h/(N*n_h).

    A common integer denominator avoids a float cumulative sum moving the
    selected atom at an exact probability boundary.
    """
    denominator = lcm(*(item.sample_count for item in selections))
    masses = tuple(
        item.population_count * (denominator // item.sample_count)
        for item in selections for _ in item.path_ids
    )
    q = Fraction(str(confidence))
    threshold = size * denominator * q.numerator
    cumulative = 0
    for i in np.argsort(exposures, kind="stable"):
        cumulative += masses[i] * q.denominator
        if cumulative >= threshold:
            return float(exposures[i])
    raise ArithmeticError("stratified empirical CDF did not reach confidence")


@dataclass(frozen=True, slots=True)
class StratifiedCdfEstimate:
    """Fixed-threshold design-based CDF uncertainty, conditional on the pool.

    standard_error is unavailable if a nonsampled remainder exists in a bucket
    that provided only one exact observation. Zero estimated variance does not
    prove zero true variance when a sampled indicator is constant.
    """
    threshold: float
    estimate: float
    standard_error: float | None


@dataclass(frozen=True, slots=True)
class ProxyStratifiedPfeReceipt:
    """Auditable finite-population estimate, never a certified quantile bound."""
    request: ProxyStratifiedPfeRequest
    selections: tuple[StratumSelection, ...]
    exact_sample: ExactPfeSample
    pfe: float = field(init=False)
    digest: str = field(init=False)
    numpy_version: str = field(init=False, default=np.__version__)
    quantile_convention: str = field(init=False, default="weighted_left_empirical_cdf")
    sampling_design: str = field(init=False, default="equal_mass_stratified_srswor_pcg64_v1")

    def __post_init__(self) -> None:
        if type(self.request) is not ProxyStratifiedPfeRequest:
            raise ValueError("receipt requires a typed request")
        selections = tuple(self.selections)
        # Bind both the seeded sample and all actual counts, not just a
        # total budget or a subset of IDs with the right length.
        if selections != select_proxy_strata(self.request):
            raise ValueError("receipt selections do not match the declared seeded sampling design")
        ids = tuple(path_id for item in selections for path_id in item.path_ids)
        plan = self.request.stratification
        if (type(self.exact_sample) is not ExactPfeSample
                or self.exact_sample.point != plan.point
                or self.exact_sample.path_ids != ids):
            raise ValueError("exact exposure sample identity, scope and ordered IDs must match the draw")
        object.__setattr__(self, "selections", selections)
        object.__setattr__(self, "pfe", _left_quantile(
            self.exposures, selections, plan.population_size, self.request.confidence,
        ))
        object.__setattr__(self, "digest", _digest_metadata((
            "proxy-stratified-pfe-receipt-v1", plan.digest, self.request.seed,
            self.request.exact_budget, self.request.confidence, self.numpy_version,
            self.quantile_convention, self.sampling_design, ids,
            sha256(self.exact_sample.signed_marks.array.astype("<f8", copy=False).tobytes()).hexdigest(),
        )))

    @property
    def selected_ids(self) -> tuple[PathId, ...]:
        return self.exact_sample.path_ids

    @property
    def exact_count(self) -> int:
        return len(self.selected_ids)

    @property
    def population_size(self) -> int:
        return self.request.stratification.population_size

    @property
    def exposures(self) -> np.ndarray:
        """Fresh nonnegative exact exposures; immutable signed source retained."""
        return np.maximum(self.exact_sample.signed_marks.array, 0.0)

    @property
    def probability_weights(self) -> tuple[Fraction, ...]:
        """Exact per-selected-ID design masses; sum is identically one."""
        return tuple(
            Fraction(item.population_count, self.population_size * item.sample_count)
            for item in self.selections for _ in item.path_ids
        )

    @property
    def is_census(self) -> bool:
        """Every nominal path priced; no subsampling error for this pool."""
        return self.exact_count == self.population_size

    def cdf_at(self, threshold: float) -> StratifiedCdfEstimate:
        """Estimate P(exposure <= threshold) and sampling SE at a fixed x.

        Uses the usual stratified simple-random-sample finite-population
        correction. It excludes uncertainty from how the simulation pool was
        generated and does not yield a quantile confidence interval. In
        particular, calling it at the estimated PFE is a diagnostic at a
        data-dependent threshold, not a pointwise confidence statement.
        """
        if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
                or not isfinite(threshold) or not isfinite(float(threshold))):
            raise ValueError("CDF threshold must be finite and real")
        x = float(threshold)
        if x < 0:
            return StratifiedCdfEstimate(x, 0.0, 0.0)
        indicators = self.exposures <= x
        offset = 0
        estimate = Fraction(0)
        variance = 0.0
        available = True
        for item in self.selections:
            n, population = item.sample_count, item.population_count
            successes = int(np.count_nonzero(indicators[offset:offset+n]))
            offset += n
            estimate += Fraction(population * successes, self.population_size * n)
            if n == population:
                continue
            if n == 1:
                available = False
                continue
            p = successes / n
            mass = population / self.population_size
            # s_h²/n = p(1-p)/(n-1), where s_h² is the unbiased sample
            # variance of the indicator. Census strata contribute zero.
            variance += mass**2 * (1.0 - n / population) * p * (1.0 - p) / (n - 1)
        return StratifiedCdfEstimate(x, float(estimate), sqrt(variance) if available else None)


def estimate_proxy_stratified_pfe(
    request: ProxyStratifiedPfeRequest, *, evaluate_exact: ExactPfeEvaluator,
) -> ProxyStratifiedPfeReceipt:
    """Price the sampled IDs only; return a weighted empirical PFE receipt.

    Callback is called once, with the typed point and every selected path ID
    in declared order. It must select/reconstruct those *same* full scenario
    trajectories, not generate replacement paths. It is responsible for all
    valuation, netting, collateral, gap cashflows, lifecycle and closeout
    policy. A proxy score is never substituted for a missing mark.
    """
    if not callable(evaluate_exact):
        raise TypeError("an exact exposure callback is required")
    selections = select_proxy_strata(request)
    ids = tuple(path_id for item in selections for path_id in item.path_ids)
    sample = evaluate_exact(request.stratification.point, ids)
    return ProxyStratifiedPfeReceipt(request, selections, sample)


__all__ = [
    "ExactPfeEvaluator", "ExactPfeSample", "ProxyStratifiedPfeReceipt",
    "ProxyStratifiedPfeRequest", "StratifiedCdfEstimate", "StratumSelection",
    "estimate_proxy_stratified_pfe", "select_proxy_strata",
]
