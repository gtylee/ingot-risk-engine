"""Immutable search policy configuration and exact-work receipts."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Literal

from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation

from .limits import currency, text
from .search import StressEvaluation, StressObjective

_RESULT_TOKEN = object()

@dataclass(frozen=True, slots=True)
class StressSearchPolicy:
    strategy: Literal["balanced_proxy", "direct_exact"] = "balanced_proxy"
    max_exact_valuations: int | None = None
    training_count: int | None = None
    holdout_count: int | None = None
    verify_count: int | None = None
    adaptive_count: int | None = None
    proposal_count: int = 2048
    seed: int = 74511

    def __post_init__(self):
        if self.strategy not in {"balanced_proxy","direct_exact"}:
            raise ValueError("unsupported stress search strategy")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("explicit nonnegative 64-bit integer search seed required")
        if type(self.proposal_count) is not int or not 32 <= self.proposal_count <= 8192:
            raise ValueError("bounded proposal count must be 32–8192")
        proxy=self.strategy=="balanced_proxy"
        defaults=(32,8,8,8) if proxy else (0,0,0,0)
        for name,default in zip(("training_count","holdout_count","verify_count","adaptive_count"),
                                defaults,strict=True):
            value=getattr(self,name)
            value=default if value is None else value
            if type(value) is not int or not 0 <= value <= 512:
                raise ValueError(f"invalid bounded {name}")
            if not proxy and value:
                raise ValueError("direct exact policy does not purchase proxy labels")
            if proxy and name!="adaptive_count" and value<1:
                raise ValueError("proxy requires training, independent holdout and exact checks")
            object.__setattr__(self,name,value)
        required=1+self.training_count+self.holdout_count+self.verify_count+self.adaptive_count
        budget=(required if proxy else 57) if self.max_exact_valuations is None else self.max_exact_valuations
        if type(budget) is not int or not required <= budget <= 4096:
            raise ValueError("exact cap must include base and all declared stages; maximum 4096")
        object.__setattr__(self,"max_exact_valuations",budget)

    @property
    def planned_exact_valuations(self):
        return (1+self.training_count+self.holdout_count+self.verify_count+self.adaptive_count
                if self.strategy=="balanced_proxy" else self.max_exact_valuations)


@dataclass(frozen=True, slots=True)
class StressPolicySource:
    """Identity of the actual repricer, not just a matching axis or trade IDs."""
    market_identity: str
    pricing_identity: str
    fidelity_id: str
    reporting_currency: str

    def __post_init__(self):
        for name in ("market_identity","pricing_identity","fidelity_id"):
            object.__setattr__(self,name,text(getattr(self,name),name))
        object.__setattr__(self,"reporting_currency",currency(self.reporting_currency))


@dataclass(frozen=True, slots=True)
class StressPolicyRequest:
    """Exact requested physical levels and their complete pricing identity."""
    source: StressPolicySource
    domain_identity: str
    ordinal: int
    stage: Literal["base","training","holdout","verification","adaptive","direct"]
    coordinates: tuple[float,...]
    physical_values: Mapping[RiskFactorKey,float]
    proposed_by: str | None
    identity: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self,"coordinates",tuple(self.coordinates))
        object.__setattr__(self,"physical_values",MappingProxyType(dict(self.physical_values)))
        object.__setattr__(self,"identity",stable_digest((
            "stress-policy-exact-request-v1",self.source,self.domain_identity,self.ordinal,
            self.stage,self.coordinates,self.physical_values,self.proposed_by)))


@dataclass(frozen=True, slots=True)
class StressPolicyValuation:
    """Evaluator's binding to one request; external exactness is caller-attested."""
    request_identity: str
    source: StressPolicySource
    valuation: ScenarioValuation

    @classmethod
    def for_request(cls, request: StressPolicyRequest, valuation: ScenarioValuation):
        return cls(request.identity,request.source,valuation)


@dataclass(frozen=True, slots=True)
class StressPolicyAttempt:
    request: StressPolicyRequest
    receipt: StressPolicyValuation | None
    evaluation: StressEvaluation | None
    elapsed_seconds: float
    error: str | None


@dataclass(frozen=True, slots=True)
class StressProxyDiagnostic:
    name: str
    heldout_max_absolute_error: float
    heldout_rmse: float


@dataclass(frozen=True, slots=True)
class StressPolicyResult:
    domain_identity: str
    source: StressPolicySource
    objective: StressObjective
    policy: StressSearchPolicy
    severity_kind: str
    status: Literal["complete","incomplete"]
    failure_reason: str | None
    evaluation_mode: str
    attempts: tuple[StressPolicyAttempt,...]
    selected: StressEvaluation | None
    effective_dimension: int
    proposal_anchor: tuple[float,...]
    proxy_diagnostics: tuple[StressProxyDiagnostic,...]
    selected_proxy: str | None
    wall_seconds: float
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _RESULT_TOKEN:
            raise TypeError("StressPolicyResult is produced only by exact stress search")

    @property
    def base(self):
        return (self.attempts[0].receipt.valuation
                if self.attempts and self.attempts[0].receipt is not None else None)

    @property
    def evaluations(self):
        return tuple(row.evaluation for row in self.attempts if row.evaluation is not None)

    @property
    def exact_valuation_count(self):
        """Actual callback invocations, including base and failed attempts."""
        return len(self.attempts)

    @property
    def successful_exact_valuation_count(self):
        return sum(row.receipt is not None for row in self.attempts)

    @property
    def exact_counts_by_stage(self):
        return MappingProxyType({stage:sum(row.request.stage==stage for row in self.attempts)
            for stage in ("base","training","holdout","verification","adaptive","direct")})

    @property
    def global_optimum_proven(self):
        return False

    @property
    def scope(self):
        return "evaluated_feasible_points_only"

    @property
    def target_reached(self):
        if self.objective.kind=="max_loss":
            return None
        return True if self.selected is not None else (False if self.status=="complete" else None)
