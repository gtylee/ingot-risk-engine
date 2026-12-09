"""Compile readable scoped limits into an auditable physical stress domain."""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.domain.analytics_request import Portfolio
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorDefinition, RiskFactorKey

from .constraints import (
    CompiledJointStressConstraint, HistoricalDependence, JointStressConstraint, numeric_array,
)
from .limits import (
    CoordinateUnit, Family, StressLimit, StressLimits, StressMove,
    factor_attributes, matches, physical_level,
)
from .market import StressMarket


_DOMAIN_TOKEN = object()


@dataclass(frozen=True, slots=True)
class EffectiveStressLimit:
    """Per-factor compiler evidence, in authored and absolute market units."""
    definition: RiskFactorDefinition
    family: Family
    attributes: tuple[tuple[str, str], ...]
    move: StressMove
    base_level: float
    minimum_level: float
    maximum_level: float
    matched_rule_indices: tuple[int, ...]
    winning_rule_indices: tuple[int, ...]

    @property
    def key(self) -> RiskFactorKey:
        return self.definition.key

    @property
    def coordinate_unit(self) -> CoordinateUnit:
        return self.move.coordinate_unit

    @property
    def lower(self) -> float:
        return self.move.lower

    @property
    def upper(self) -> float:
        return self.move.upper

    def value(self, coordinate: float) -> float:
        return physical_level(self.move, self.base_level, coordinate,
                              family=self.family, key=self.key)


def _effective_limits(market: StressMarket, rules: StressLimits) -> tuple[EffectiveStressLimit, ...]:
    result = []
    matched_any = set()
    for definition in market.risk_axis.definitions:
        key = definition.key
        family, attributes = factor_attributes(definition, market.metadata[key])
        matching = tuple(index for index, rule in enumerate(rules.rules)
                         if matches(rule, family=family, attributes=attributes, key=key))
        if not matching:
            raise ValueError(f"no effective stress limit for active risk factor {key!r}")
        matched_any.update(matching)
        # Proper set inclusion defines scope specificity. Merely counting
        # selectors would arbitrarily make intersecting, incomparable
        # sector/currency restrictions override one another.
        selectors = {index: frozenset(rules.rules[index].selectors) for index in matching}
        maximal = tuple(index for index in matching if not any(
            selectors[index] < selectors[other] for other in matching if other != index))
        move = rules.rules[maximal[0]].move
        if any(rules.rules[index].move != move for index in maximal):
            raise ValueError(
                f"conflicting equally-specific or incomparable stress rules {maximal!r} for {key!r}")
        base = market.base_values[key]
        # A base is an actual physical valuation input, even when a caller
        # deliberately defines a feasible stress region excluding zero.
        physical_level(move, base, 0.0, family=family, key=key)
        low = physical_level(move, base, move.lower, family=family, key=key)
        high = physical_level(move, base, move.upper, family=family, key=key)
        result.append(EffectiveStressLimit(
            definition=definition, family=family, attributes=tuple(sorted(attributes.items())),
            move=move, base_level=base, minimum_level=low, maximum_level=high,
            matched_rule_indices=matching, winning_rule_indices=maximal,
        ))
    unmatched = set(range(len(rules.rules))) - matched_any
    if unmatched:
        raise ValueError(f"stress rules match no active factors: {tuple(sorted(unmatched))!r}")
    return tuple(result)


def _coordinates(values, keys: tuple[RiskFactorKey, ...]) -> tuple[float, ...]:
    if isinstance(values, Mapping):
        if set(values) != set(keys) or any(type(key) is not RiskFactorKey for key in values):
            raise ValueError("movement mapping must cover the exact active risk-factor axis")
        values = tuple(values[key] for key in keys)
    return tuple(float(value) for value in numeric_array(
        values, shape=(len(keys),), label="stress coordinates"))


@dataclass(frozen=True, slots=True)
class StressDomain:
    """Immutable feasible region in explicit bp/percent/log-percent coordinates.

    Selector compilation, bound transformations, covariance geometry and
    joint constraints are independent of the choice of optimizer or pricing
    backend. Each supplied candidate is checked against the same domain.
    A verified feasible anchor (zero by default) proves the intersection is
    nonempty without silently repairing contradictory constraints.
    """
    market: StressMarket
    limits: StressLimits
    effective_limits: tuple[EffectiveStressLimit, ...]
    joint_constraints: tuple[CompiledJointStressConstraint, ...]
    dependence: HistoricalDependence | None
    feasible_anchor: tuple[float, ...]
    _token: InitVar[object] = None
    identity: str = field(init=False)

    def __post_init__(self, _token):
        if _token is not _DOMAIN_TOKEN:
            raise TypeError("use StressDomain.from_portfolio to compile a verified domain")
        if not self.contains(self.feasible_anchor):
            raise ValueError("contradictory or unproven joint stress region: supply a feasible anchor")
        object.__setattr__(self, "identity", stable_digest((
            "stress-domain-v1", self.market.identity, self.limits,
            self.effective_limits, self.joint_constraints,
            self.dependence.identity if self.dependence is not None else None,
            self.feasible_anchor,
        )))

    @classmethod
    def from_portfolio(
        cls, *, portfolio: Portfolio, market: StressMarket,
        limits: StressLimits | Sequence[StressLimit],
        dependence: HistoricalDependence | None = None,
        joint_constraints: Sequence[JointStressConstraint] = (),
        feasible_anchor: Sequence[float] | Mapping[RiskFactorKey, float] | None = None,
    ) -> StressDomain:
        if type(market) is not StressMarket:
            raise TypeError("stress domain requires an explicitly selected StressMarket")
        market.assert_portfolio(portfolio)
        rules = limits if type(limits) is StressLimits else StressLimits(tuple(limits))
        effective = _effective_limits(market, rules)
        keys = market.risk_axis.keys
        units = tuple(row.coordinate_unit for row in effective)
        if dependence is not None:
            if type(dependence) is not HistoricalDependence:
                raise TypeError("dependence must be a typed HistoricalDependence")
            dependence.assert_axis(market.risk_axis, units)
        joint = tuple(joint_constraints)
        if any(type(item) is not JointStressConstraint for item in joint):
            raise TypeError("joint stress constraints require typed JointStressConstraint values")
        if len({item.name for item in joint}) != len(joint):
            raise ValueError("joint constraint names must be unique")
        compiled = tuple(item.compile(keys, units) for item in joint)
        anchor = ((0.0,) * len(keys) if feasible_anchor is None else _coordinates(feasible_anchor, keys))
        return cls(market=market, limits=rules, effective_limits=effective,
                   joint_constraints=compiled, dependence=dependence, feasible_anchor=anchor,
                   _token=_DOMAIN_TOKEN)

    @property
    def factor_keys(self) -> tuple[RiskFactorKey, ...]:
        return self.market.risk_axis.keys

    @property
    def coordinate_units(self) -> tuple[CoordinateUnit, ...]:
        return tuple(row.coordinate_unit for row in self.effective_limits)

    @property
    def lower(self) -> tuple[float, ...]:
        return tuple(row.lower for row in self.effective_limits)

    @property
    def upper(self) -> tuple[float, ...]:
        return tuple(row.upper for row in self.effective_limits)

    @property
    def base_values(self) -> Mapping[RiskFactorKey, float]:
        return self.market.base_values

    def coordinates(self, values) -> tuple[float, ...]:
        """Normalize a caller's exact ordered vector or labelled mapping."""
        return _coordinates(values, self.factor_keys)

    def contains(self, values) -> bool:
        """Check finite, labelled dimensions, box, joint and covariance range."""
        coordinates = self.coordinates(values)
        return (all(row.lower <= value <= row.upper
                    for row, value in zip(self.effective_limits, coordinates, strict=True))
                and all(item.contains(coordinates) for item in self.joint_constraints)
                and (self.dependence is None or self.dependence.contains(coordinates)))

    def validate_coordinates(self, values) -> tuple[float, ...]:
        coordinates = self.coordinates(values)
        if not self.contains(coordinates):
            raise ValueError("candidate is outside the compiled stress domain")
        return coordinates

    def scenario_values(self, values) -> Mapping[RiskFactorKey, float]:
        """Exact absolute physical factor levels, not an approximate P&L."""
        coordinates = self.validate_coordinates(values)
        return MappingProxyType({
            row.key: row.value(value)
            for row, value in zip(self.effective_limits, coordinates, strict=True)
        })

    def severity(self, values) -> float:
        """Historical Mahalanobis distance, or declared asymmetric box gauge.

        Without historical dependence the maximum fraction of an allowed
        side's magnitude is a transparent scale, not an assumed correlation.
        The optimizer still has to check the full domain.
        """
        coordinates = self.coordinates(values)
        if self.dependence is not None:
            return self.dependence.severity(coordinates)
        ratios = []
        for row, value in zip(self.effective_limits, coordinates, strict=True):
            if value == 0.0:
                ratios.append(0.0)
                continue
            scale = row.upper if value > 0.0 else -row.lower
            if scale <= 0.0:
                return float("inf")
            ratios.append(abs(value) / scale)
        value = max(ratios)
        return value if isfinite(value) else float("inf")

    @property
    def severity_kind(self) -> str:
        return "historical_mahalanobis" if self.dependence is not None else "declared_box_gauge"


__all__ = ["StressDomain", "EffectiveStressLimit"]
