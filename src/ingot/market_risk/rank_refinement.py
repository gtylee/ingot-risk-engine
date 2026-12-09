"""Weighted empirical VaR/ES refinement: positive loss is downside.

Bounds require caller-guaranteed loss intervals. Statistical estimates
need full positive-weight exact repricing or remain uncertified.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Callable, Literal, Mapping, Sequence

import numpy as np

from ingot.market_risk.empirical_tail import EmpiricalWeights, finite_vector, validate_confidence


Assurance = Literal["guaranteed", "statistical"]
Certification = Literal[
    "caller_guaranteed_intervals",
    "full_exact_weighted_reference",
    "statistical_estimate_only",
]
StopReason = Literal[
    "tolerances_met", "budget_exhausted", "full_exact_reference",
]


@dataclass(frozen=True, slots=True)
class TailRiskBounds:
    """Endpoint risks and fractional-tail boundary atoms (distinct from VaR)."""

    confidence: float
    var_lower: float
    var_upper: float
    expected_shortfall_lower: float
    expected_shortfall_upper: float
    tail_cutoff_lower: float
    tail_cutoff_upper: float

    def __post_init__(self) -> None:
        if (not 0.0 < self.confidence < 1.0
                or not all(map(isfinite, (
                    self.var_lower, self.var_upper,
                    self.expected_shortfall_lower, self.expected_shortfall_upper,
                    self.tail_cutoff_lower, self.tail_cutoff_upper,
                )))
                or self.var_lower > self.var_upper
                or self.expected_shortfall_lower > self.expected_shortfall_upper
                or self.tail_cutoff_lower > self.tail_cutoff_upper
                or not self.var_lower <= self.tail_cutoff_lower <= self.expected_shortfall_lower
                or not self.var_upper <= self.tail_cutoff_upper <= self.expected_shortfall_upper):
            raise ValueError("invalid empirical tail-risk bounds")

    @property
    def var_width(self) -> float:
        return self.var_upper - self.var_lower

    @property
    def es_width(self) -> float:
        return self.expected_shortfall_upper - self.expected_shortfall_lower


@dataclass(frozen=True, slots=True)
class RefinementStep:
    """One atomic callback batch and its resulting risk envelope."""

    mode: Literal["initial", "rank_tail", "statistical_full_reference"]
    repriced_ids: tuple[str, ...]
    contradicted_ids: tuple[str, ...]
    bounds: TailRiskBounds


@dataclass(frozen=True, slots=True)
class TailRefinementResult:
    """Risk receipt, with exact reference requiring actual support losses."""

    scenario_ids: tuple[str, ...]
    assurance: Assurance
    certification: Certification
    stop_reason: StopReason
    bounds: TailRiskBounds
    trace: tuple[RefinementStep, ...]
    repriced_ids: tuple[str, ...]
    exact_losses: tuple[tuple[str, float], ...]
    contradicted_ids: tuple[str, ...]
    final_lower: tuple[float, ...]
    final_upper: tuple[float, ...]
    positive_weight_count: int
    max_reprices: int
    tolerances_met: bool

    @property
    def reprice_count(self) -> int:
        return len(self.repriced_ids)

    @property
    def is_certified(self) -> bool:
        """True for genuine caller-guaranteed or fully exact weighted support."""
        return self.certification != "statistical_estimate_only"

    @property
    def full_exact_reference(self) -> bool:
        return self.certification == "full_exact_weighted_reference"


class LossIntervalContradiction(ValueError):
    """An exact loss contradicts the asserted hard interval."""

    def __init__(self, scenario_id: str, lower: float, upper: float, exact: float):
        self.scenario_id = scenario_id
        self.lower = lower
        self.upper = upper
        self.exact = exact
        super().__init__(
            f"exact loss {exact!r} for {scenario_id!r} contradicts the "
            f"guaranteed interval [{lower!r}, {upper!r}]"
        )


class ExactRepriceError(RuntimeError):
    """The callback failed or produced an invalid aligned batch."""

    def __init__(self, scenario_ids: tuple[str, ...], detail: str):
        self.scenario_ids = scenario_ids
        super().__init__(f"exact repricing failed for {len(scenario_ids)} scenarios: {detail}")


def _intervals(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    lo = finite_vector(lower, "lower loss bounds")
    hi = finite_vector(upper, "upper loss bounds", size=len(lo))
    if np.any(lo > hi):
        raise ValueError("each lower loss bound must not exceed its upper bound")
    return lo, hi


def _bounds(mass: EmpiricalWeights, confidence: float,
            lower: np.ndarray, upper: np.ndarray) -> TailRiskBounds:
    lo = mass.ordered(lower).tail(confidence)
    hi = lo if np.array_equal(lower, upper) else mass.ordered(upper).tail(confidence)
    return TailRiskBounds(
        confidence, lo.var, hi.var, lo.expected_shortfall, hi.expected_shortfall,
        lo.tail_cutoff, hi.tail_cutoff,
    )


def loss_risk_bounds(lower, upper, *, confidence: float, weights=None) -> TailRiskBounds:
    """Evaluate endpoints; no claim true losses belong to the intervals."""
    lo, hi = _intervals(lower, upper)
    level = validate_confidence(confidence)
    mass = EmpiricalWeights.from_weights(len(lo), weights)
    return _bounds(mass, level, lo, hi)


def _tolerance(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be nonnegative and finite")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be nonnegative and finite") from exc
    if not isfinite(result) or result < 0:
        raise ValueError(f"{name} must be nonnegative and finite")
    return result


def _tight(bounds: TailRiskBounds, var_tolerance: float, es_tolerance: float) -> bool:
    return bounds.var_width <= var_tolerance and bounds.es_width <= es_tolerance


def _eligible_rows(
    lower: np.ndarray, upper: np.ndarray, bounds: TailRiskBounds,
    mass: EmpiricalWeights, var_tolerance: float, es_tolerance: float,
) -> np.ndarray:
    """Rank candidates cross the VaR band; ES candidates can exceed
    the lower fractional-tail cutoff (not necessarily left VaR).
    """
    uncertain = lower < upper
    active = np.zeros(len(lower), dtype=bool)
    active[np.asarray(mass.support, dtype=np.intp)] = True
    rank = ((upper > bounds.var_lower) & (lower < bounds.var_upper)
            if bounds.var_width > var_tolerance else np.zeros(len(lower), dtype=bool))
    tail = (upper > bounds.tail_cutoff_lower if bounds.es_width > es_tolerance
            else np.zeros(len(lower), dtype=bool))
    return np.flatnonzero(uncertain & active & (rank | tail))


def _priority(
    candidates: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    bounds: TailRiskBounds, tail_influence: np.ndarray,
    var_tolerance: float, es_tolerance: float,
) -> np.ndarray:
    """Deterministic impact heuristic."""

    magnitude = max(1.0, float(np.max(np.abs(lower[candidates]))),
                    float(np.max(np.abs(upper[candidates]))),
                    abs(bounds.var_lower), abs(bounds.var_upper), abs(bounds.tail_cutoff_lower))
    lo, hi = lower[candidates] / magnitude, upper[candidates] / magnitude
    qlo, qhi = bounds.var_lower / magnitude, bounds.var_upper / magnitude
    score = np.zeros(len(candidates), dtype=np.float64)
    if bounds.var_width > var_tolerance:
        score += np.maximum(0.0, np.minimum(hi, qhi) - np.maximum(lo, qlo))
    if bounds.es_width > es_tolerance:
        score += tail_influence[candidates] * np.maximum(
            0.0, hi - np.maximum(lo, bounds.tail_cutoff_lower / magnitude))
    # Stable source order breaks ties.
    order = np.argsort(-score, kind="stable")
    return candidates[order]


def _nested(previous: TailRiskBounds, current: TailRiskBounds) -> TailRiskBounds:
    """Intersect valid endpoint envelopes."""
    return TailRiskBounds(
        previous.confidence,
        max(previous.var_lower, current.var_lower),
        min(previous.var_upper, current.var_upper),
        max(previous.expected_shortfall_lower, current.expected_shortfall_lower),
        min(previous.expected_shortfall_upper, current.expected_shortfall_upper),
        max(previous.tail_cutoff_lower, current.tail_cutoff_lower),
        min(previous.tail_cutoff_upper, current.tail_cutoff_upper),
    )


def _scenario_ids(scenario_ids: Sequence[str], size: int) -> tuple[str, ...]:
    if isinstance(scenario_ids, (str, bytes)):
        raise ValueError("scenario IDs must be a unique aligned sequence of nonempty strings")
    try:
        ids = tuple(scenario_ids)
    except TypeError as exc:
        raise ValueError("scenario IDs must be a unique aligned sequence of nonempty strings") from exc
    if (len(ids) != size or any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in ids)
            or len(set(ids)) != size):
        raise ValueError("scenario IDs must be a unique aligned sequence of nonempty strings")
    return ids


def _actual_exact_losses(
    ids: tuple[str, ...], lower: np.ndarray, upper: np.ndarray,
    exact_losses: Mapping[str, float] | None, assurance: Assurance,
) -> tuple[dict[int, float], list[str]]:
    if exact_losses is None:
        return {}, []
    if not isinstance(exact_losses, Mapping):
        raise ValueError("exact_losses must be a mapping from known scenario IDs to actual losses")
    positions = {scenario_id: i for i, scenario_id in enumerate(ids)}
    known: dict[int, float] = {}
    contradictions: list[str] = []
    for scenario_id, exact in exact_losses.items():
        if scenario_id not in positions:
            raise ValueError(f"unknown exact-loss scenario ID {scenario_id!r}")
        value = finite_vector([exact], "exact loss")[0]
        i = positions[scenario_id]
        if not lower[i] <= value <= upper[i]:
            if assurance == "guaranteed":
                raise LossIntervalContradiction(scenario_id, lower[i], upper[i], value)
            contradictions.append(scenario_id)
        known[i] = float(value)
    for i, value in known.items():
        lower[i] = upper[i] = value
    return known, contradictions


def _callback_values(exact_reprice, batch_ids: tuple[str, ...]) -> np.ndarray:
    try:
        returned = exact_reprice(batch_ids)
    except Exception as exc:
        raise ExactRepriceError(batch_ids, "callback raised an exception") from exc
    try:
        return finite_vector(returned, "exact repriced losses", size=len(batch_ids))
    except ValueError as exc:
        raise ExactRepriceError(batch_ids, str(exc)) from exc


def refine_tail_risk(
    scenario_ids: Sequence[str],
    lower,
    upper,
    exact_reprice: Callable[[tuple[str, ...]], Sequence[float]],
    *,
    confidence: float = 0.99,
    weights=None,
    assurance: Assurance,
    var_tolerance: float = 0.0,
    es_tolerance: float = 0.0,
    max_reprices: int | None = None,
    batch_size: int = 32,
    statistical_fallback: bool = True,
    exact_losses: Mapping[str, float] | None = None,
) -> TailRefinementResult:
    """Refine empirical VaR/ES with exact repricing.

    Explicit `guaranteed` asserts genuine intervals; contradictions raise.
    `statistical` contradictions are recorded and remaining proxy bounds
    never certify. Default fallback prices all unresolved positive-weight
    rows, unless repricing budget runs out. Callback outputs must match the
    ordered unique IDs, and whole batches are validated before committing.
    The budget counts new scenarios; input arrays are not modified.
    Tolerances are absolute loss-currency widths, not valuation errors.
    """
    lo, hi = _intervals(lower, upper)
    ids = _scenario_ids(scenario_ids, len(lo))
    if not isinstance(assurance, str) or assurance not in {"guaranteed", "statistical"}:
        raise ValueError("assurance must explicitly be guaranteed or statistical")
    if not callable(exact_reprice):
        raise TypeError("exact_reprice must be callable")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(statistical_fallback) is not bool:
        raise ValueError("statistical_fallback must be boolean")
    if max_reprices is not None and (type(max_reprices) is not int or max_reprices < 0):
        raise ValueError("max_reprices must be a nonnegative integer or None")
    level = validate_confidence(confidence)
    mass = EmpiricalWeights.from_weights(len(lo), weights)
    tail_influence = mass.tail_influence(level)
    budget = len(mass.support) if max_reprices is None else max_reprices
    var_tol = _tolerance(var_tolerance, "var_tolerance")
    es_tol = _tolerance(es_tolerance, "es_tolerance")

    known, contradictions = _actual_exact_losses(ids, lo, hi, exact_losses, assurance)
    active = set(mass.support)
    bounds = _bounds(mass, level, lo, hi)
    trace = [RefinementStep("initial", (), tuple(contradictions), bounds)]
    repriced: list[str] = []

    while True:
        fully_exact = active.issubset(known)
        tight = _tight(bounds, var_tol, es_tol)
        if fully_exact:
            reason: StopReason = "full_exact_reference"
            break
        fallback = assurance == "statistical" and statistical_fallback
        if tight and not fallback:
            reason = "tolerances_met"
            break
        remaining = budget - len(repriced)
        if remaining <= 0:
            reason = "budget_exhausted"
            break

        candidates = _eligible_rows(lo, hi, bounds, mass, var_tol, es_tol)
        if len(candidates):
            mode = "rank_tail"
            ordered = _priority(candidates, lo, hi, bounds, tail_influence, var_tol, es_tol)
        elif fallback:
            mode = "statistical_full_reference"
            # Even apparently exact or low-risk proxy rows are untrusted.
            ordered = np.asarray([i for i in mass.support if i not in known], dtype=np.intp)
        else:
            raise ArithmeticError("non-tight risk bounds have no influencing interval")

        batch = tuple(int(i) for i in ordered[:min(batch_size, remaining)])
        if not batch or any(i in known for i in batch):
            raise ArithmeticError("rank refinement selected no new scenarios")
        batch_ids = tuple(ids[i] for i in batch)
        values = _callback_values(exact_reprice, batch_ids)
        batch_contradictions = []
        for i, value in zip(batch, values, strict=True):
            if not lo[i] <= value <= hi[i]:
                if assurance == "guaranteed":
                    raise LossIntervalContradiction(ids[i], lo[i], hi[i], value)
                batch_contradictions.append(ids[i])
        # Apply only a validated batch.
        for i, value in zip(batch, values, strict=True):
            known[i] = float(value)
            lo[i] = hi[i] = value
        current = _bounds(mass, level, lo, hi)
        if not batch_contradictions:
            bounds = _nested(bounds, current)
        else:
            # A contradiction invalidates prior indicative bounds.
            bounds = current
        repriced.extend(batch_ids)
        contradictions.extend(batch_contradictions)
        trace.append(RefinementStep(mode, batch_ids, tuple(batch_contradictions), bounds))

    fully_exact = active.issubset(known)
    if fully_exact:
        certification: Certification = "full_exact_weighted_reference"
    elif assurance == "guaranteed":
        certification = "caller_guaranteed_intervals"
    else:
        certification = "statistical_estimate_only"
    return TailRefinementResult(
        ids, assurance, certification, reason, bounds, tuple(trace),
        tuple(repriced), tuple((ids[i], known[i]) for i in sorted(known)),
        tuple(contradictions), tuple(map(float, lo)), tuple(map(float, hi)),
        len(active), budget, _tight(bounds, var_tol, es_tol),
    )
