"""Exact candidate-set stress selection, separate from candidate generation."""
from __future__ import annotations

from dataclasses import InitVar, dataclass
from functools import partial
from math import isfinite
from typing import Callable, Literal, Mapping, Sequence

from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation

from .constraints import numeric_array
from .domain import StressDomain
from .limits import finite_number, text


_SEARCH_TOKEN = object()


@dataclass(frozen=True, slots=True)
class StressCandidate:
    candidate_id: str
    coordinates: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "candidate_id", text(self.candidate_id, "stress candidate ID"))
        if isinstance(self.coordinates, (str, bytes, Mapping)):
            raise TypeError("candidate requires an ordered movement vector")
        vector = numeric_array(self.coordinates, shape=(None,), label="candidate coordinates")
        if not len(vector):
            raise ValueError("candidate needs a nonempty movement vector")
        object.__setattr__(self, "coordinates", tuple(float(value) for value in vector))


@dataclass(frozen=True, slots=True)
class StressObjective:
    kind: Literal["max_loss", "reverse_min_severity"] = "max_loss"
    loss_target: float | None = None

    def __post_init__(self):
        if self.kind == "max_loss":
            if self.loss_target is not None:
                raise ValueError("max-loss stress does not use a reverse loss target")
        elif self.kind == "reverse_min_severity":
            target = finite_number(self.loss_target, "reverse stress loss target")
            if target < 0.0:
                raise ValueError("reverse stress target must be nonnegative")
            object.__setattr__(self, "loss_target", target)
        else:
            raise ValueError("unsupported stress objective")


@dataclass(frozen=True, slots=True)
class StressEvaluation:
    candidate_id: str
    coordinates: tuple[float, ...]
    physical_values: Mapping[RiskFactorKey, float]
    valuation: ScenarioValuation
    loss: float
    severity: float


@dataclass(frozen=True, slots=True)
class StressResult:
    """Exact valuations of supplied feasible candidates, not a global optimum.

    Loss is base NPV minus stressed NPV in the reporting currency. Reverse
    stress picks the least-severe evaluated candidate reaching the loss target;
    None means the evaluated set did not establish a qualifying candidate.
    """
    domain_identity: str
    market_identity: str
    reporting_currency: str
    severity_kind: str
    objective: StressObjective
    base: ScenarioValuation
    evaluations: tuple[StressEvaluation, ...]
    selected_candidate_id: str | None
    evaluation_mode: str
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _SEARCH_TOKEN:
            raise TypeError("StressResult is produced by exact candidate selection")

    @property
    def selected(self) -> StressEvaluation | None:
        return next((item for item in self.evaluations if item.candidate_id == self.selected_candidate_id), None)

    @property
    def scope(self) -> str:
        return "supplied_feasible_candidates_only"

    @property
    def global_optimum_proven(self) -> bool:
        return False

    @property
    def exact_valuation_count(self) -> int:
        return 1 + len(self.evaluations)

    @property
    def target_reached(self) -> bool | None:
        return None if self.objective.kind == "max_loss" else self.selected is not None


def _valuation(evaluate, values) -> ScenarioValuation:
    value = evaluate(values)
    if type(value) is not ScenarioValuation:
        raise TypeError("exact stress repricer must return a typed ScenarioValuation")
    return value


def _search_candidates(
    domain: StressDomain, *, candidates: Sequence[StressCandidate],
    objective: StressObjective, evaluate: Callable,
    max_candidates: int, evaluation_mode: str,
) -> StressResult:
    if type(domain) is not StressDomain or type(objective) is not StressObjective:
        raise TypeError("typed stress domain and objective required")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("positive integer exact candidate budget required")
    if not isinstance(candidates, Sequence) or not 0 < len(candidates) <= max_candidates:
        raise ValueError("supply a nonempty finite candidate sequence within the explicit budget")
    candidates = tuple(candidates)
    if any(type(item) is not StressCandidate for item in candidates):
        raise TypeError("stress candidates must be typed StressCandidate values")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("stress candidate IDs must be unique")
    # Validate every coordinate and constraint before issuing any pricing work.
    # This is a bounded exact baseline, not an optimizer that silently clips
    # or substitutes candidates.
    coordinates = tuple(domain.validate_coordinates(item.coordinates) for item in candidates)
    base = _valuation(evaluate, domain.base_values)
    evaluations = []
    for item, vector in zip(candidates, coordinates, strict=True):
        physical = domain.scenario_values(vector)
        value = _valuation(evaluate, physical)
        loss = float(base.npv - value.npv)
        severity = domain.severity(vector)
        if not isfinite(loss) or not isfinite(severity):
            raise ValueError("nonfinite exact stress loss or severity")
        evaluations.append(StressEvaluation(
            candidate_id=item.candidate_id, coordinates=vector, physical_values=physical,
            valuation=value, loss=loss, severity=severity,
        ))
    if objective.kind == "max_loss":
        chosen = max(evaluations, key=lambda item: item.loss)
    else:
        qualifying = tuple(item for item in evaluations if item.loss >= objective.loss_target)
        # Deterministic tie policy: greater loss at the same severity, then
        # original candidate order. No claim over unevaluated coordinates.
        chosen = min(qualifying, key=lambda item: (item.severity, -item.loss)) if qualifying else None
    return StressResult(
        domain_identity=domain.identity, market_identity=domain.market.identity,
        reporting_currency=domain.market.reporting_currency, severity_kind=domain.severity_kind,
        objective=objective, base=base, evaluations=tuple(evaluations),
        selected_candidate_id=None if chosen is None else chosen.candidate_id,
        evaluation_mode=evaluation_mode, _token=_SEARCH_TOKEN,
    )


def search_stress_candidates(
    domain: StressDomain, *, candidates: Sequence[StressCandidate],
    objective: StressObjective = StressObjective(),
    evaluate: Callable[[Mapping[RiskFactorKey, float]], ScenarioValuation],
    max_candidates: int = 10_000,
) -> StressResult:
    """Exact caller-declared repricing of a bounded candidate sequence.

    The callback owns full valuation, calibration and unchanged market
    dependencies. To use the authenticated native batched plan, use its
    typed stress bridge instead of passing a low-level bound method.
    """
    if type(domain) is not StressDomain:
        raise TypeError("typed stress domain required")
    function = evaluate
    while isinstance(function, partial):
        function = function.func
    if (domain.market.pricing_plan_identity is not None
            or getattr(function, "_ingot_requires_typed_market_risk_bridge", False)):
        raise ValueError("compiled native stress market requires its authenticated exact plan bridge")
    if not callable(evaluate):
        raise TypeError("exact caller-declared stress repricer must be callable")
    return _search_candidates(
        domain, candidates=candidates, objective=objective, evaluate=evaluate,
        max_candidates=max_candidates, evaluation_mode="caller_declared_exact_repricing",
    )


__all__ = ["StressCandidate", "StressObjective", "StressEvaluation", "StressResult",
           "search_stress_candidates"]
