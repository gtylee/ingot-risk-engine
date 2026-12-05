"""Immutable, source-bound market observations for pathwise valuation.

This module never writes QuantLib's global evaluation date or fixing history.
It is an additive adapter, not a replacement for lifecycle replay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from math import exp, isfinite, log
from types import MappingProxyType
from typing import Mapping

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.lifecycle.fixings import initial_fixings, lock_fixing
from ingot.lifecycle.types import FixingKey, FixingRecord, LifecyclePlan, MissingFixingError
from ingot.scenario_identity import ScenarioIdentity


CurveView = ContinuousCurveView | ModelClockCurveView


def _date(value: date, label: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{label} must be a calendar date")


class CloseoutMode(str, Enum):
    DEFAULT = "default"
    STICKY = "sticky"


@dataclass(frozen=True, slots=True)
class SimulationMarketGrid:
    """Exact observation dates and absolute discount pillars on source curves."""

    identity: ScenarioIdentity
    observation_dates: tuple[date, ...]
    pillar_dates: tuple[date, ...]
    curves: Mapping[str, CurveView]
    source_nodes: Mapping[str, tuple[float, ...]] = field(init=False)
    source_identities: Mapping[str, str] = field(init=False)
    pillar_times: Mapping[str, tuple[float, ...]] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("grid identity must be ScenarioIdentity")
        observations, pillars = tuple(self.observation_dates), tuple(self.pillar_dates)
        asof = self.identity.clock_reference_date
        for label, dates in (("observation", observations), ("pillar", pillars)):
            if not dates or any(not isinstance(d, date) or isinstance(d, datetime) for d in dates):
                raise ValueError(f"{label} dates must be nonempty calendar dates")
            if any(b <= a for a, b in zip(dates, dates[1:])):
                raise ValueError(f"{label} dates must strictly increase")
        if observations[0] != asof or pillars[0] != asof:
            raise ValueError("observation and pillar dates must start at the model reference date")
        if observations[-1] > pillars[-1]:
            raise ValueError("simulation observations exceed the sampled pillar horizon")
        curves = dict(self.curves)
        if not curves:
            raise ValueError("simulation market requires source curves")
        nodes_by_currency = {}
        identities = {}
        times_by_currency = {}
        for currency, curve in curves.items():
            if (not isinstance(currency, str) or len(currency) != 3 or
                    currency != currency.upper() or not currency.isascii() or not currency.isalpha()):
                raise ValueError("curve currency must be an uppercase three-letter code")
            if not isinstance(curve, (ContinuousCurveView, ModelClockCurveView)):
                raise ValueError("simulation market requires a source-bound curve view")
            if curve.reference_date != asof or curve.day_counter != self.identity.day_counter:
                raise ValueError("source curve reference date or model clock differs from ScenarioIdentity")
            if curve.day_counter not in {"ACT/360", "ACT/365F"}:
                raise ValueError("immutable scenario date clock supports ACT/360 or ACT/365F")
            for d in set(observations + pillars):
                curve.discount_date(d)  # fail on the source horizon or unmapped date
                if abs(curve.time_from_date(d) - self._calendar_time(d, asof, curve.day_counter)) > 1e-12:
                    raise ValueError("source curve date clock differs from immutable calendar clock")
            times = tuple(self._calendar_time(d, asof, curve.day_counter) for d in pillars)
            values = tuple(curve.discount_date(d) for d in pillars)
            payload = (curve.provenance, curve.interpolation, curve.horizon,
                       curve.interpolation_knots, pillars, times, values)
            identities[currency] = sha256(repr(payload).encode("utf-8")).hexdigest()
            nodes_by_currency[currency] = values
            times_by_currency[currency] = times
        object.__setattr__(self, "observation_dates", observations)
        object.__setattr__(self, "pillar_dates", pillars)
        object.__setattr__(self, "curves", MappingProxyType(curves))
        object.__setattr__(self, "source_nodes", MappingProxyType(nodes_by_currency))
        object.__setattr__(self, "source_identities", MappingProxyType(identities))
        object.__setattr__(self, "pillar_times", MappingProxyType(times_by_currency))

    @staticmethod
    def _calendar_time(value_date: date, asof: date, day_counter: str) -> float:
        return (value_date - asof).days / (360.0 if day_counter == "ACT/360" else 365.0)

    def time_from_date(self, currency: str, value_date: date) -> float:
        _date(value_date, "market date")
        if currency not in self.curves:
            raise ValueError("missing scenario curve currency")
        return self._calendar_time(value_date, self.identity.clock_reference_date,
                                   self.curves[currency].day_counter)

    def initial_nodes(self) -> Mapping[str, tuple[float, ...]]:
        return self.source_nodes


@dataclass(frozen=True, slots=True)
class PathMarketState:
    grid: SimulationMarketGrid
    path_id: int | str
    observation_date: date
    evaluation_date: date
    mode: CloseoutMode
    curve_provenance: Mapping[str, str]
    discount_nodes: Mapping[str, tuple[float, ...]]
    fixings: Mapping[FixingKey, FixingRecord]
    plan_digest: str | None = None

    def __post_init__(self) -> None:
        _date(self.observation_date, "observation_date")
        _date(self.evaluation_date, "evaluation_date")
        if self.observation_date not in self.grid.observation_dates:
            raise ValueError("observation date is outside the simulation grid")
        if self.evaluation_date < self.observation_date:
            raise ValueError("evaluation date precedes market observation")
        mode = CloseoutMode(self.mode)
        if mode == CloseoutMode.DEFAULT and self.evaluation_date != self.observation_date:
            raise ValueError("default evaluation must use the observation date")
        if (isinstance(self.path_id, bool) or not any(
                type(self.path_id) is type(p) and self.path_id == p
                for p in self.grid.identity.path_ids)):
            raise ValueError("path ID does not belong to ScenarioIdentity")
        expected = dict(self.grid.source_identities)
        if dict(self.curve_provenance) != expected:
            raise ValueError("scenario curve identity changed")
        nodes = {ccy: tuple(values) for ccy, values in self.discount_nodes.items()}
        if set(nodes) != set(expected):
            raise ValueError("scenario nodes must cover exactly the source curves")
        for ccy, values in nodes.items():
            if len(values) != len(self.grid.pillar_dates):
                raise ValueError(f"{ccy} scenario nodes differ from pillar grid")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                   not isfinite(v) or v <= 0 for v in values):
                raise ValueError("scenario discount nodes must be finite and positive")
            if abs(values[0] - 1.0) > 1e-12:
                raise ValueError("scenario discount nodes must start at P(0)=1")
            nodes[ccy] = tuple(float(v) for v in values)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "curve_provenance", MappingProxyType(expected))
        object.__setattr__(self, "discount_nodes", MappingProxyType(nodes))
        object.__setattr__(self, "fixings", MappingProxyType(dict(self.fixings)))
        if self.plan_digest is not None and (not isinstance(self.plan_digest, str) or not self.plan_digest):
            raise ValueError("lifecycle plan digest must be nonempty")

    def discount(self, currency: str, target_date: date) -> float:
        """Log-linear absolute pillar interpolation, rebased to evaluation date."""
        _date(target_date, "target_date")
        if target_date < self.evaluation_date:
            raise ValueError("discount target precedes evaluation date")
        return self._absolute(currency, target_date) / self._absolute(currency, self.evaluation_date)

    def _absolute(self, currency: str, target_date: date) -> float:
        if currency not in self.discount_nodes:
            raise ValueError("missing scenario curve currency")
        values = self.discount_nodes[currency]
        t = self.grid.time_from_date(currency, target_date)
        times = self.grid.pillar_times[currency]
        if t < times[0] or t > times[-1]:
            raise ValueError("discount target exceeds the sampled pillar horizon")
        for i, node_time in enumerate(times):
            if abs(t - node_time) <= 1e-14:
                return values[i]
            if t < node_time:
                weight = (t - times[i - 1]) / (node_time - times[i - 1])
                return exp((1 - weight) * log(values[i - 1]) + weight * log(values[i]))
        raise ValueError("discount target exceeds the sampled pillar horizon")


def open_path(grid: SimulationMarketGrid, path_id: int | str,
              plan: LifecyclePlan | None = None) -> PathMarketState:
    """Reset a path to source nodes and explicit historical/as-of fixings."""
    if plan is not None and (not isinstance(plan, LifecyclePlan) or plan.asof != grid.identity.clock_reference_date):
        raise ValueError("lifecycle plan must share the market as-of date")
    asof = grid.identity.clock_reference_date
    return PathMarketState(grid, path_id, asof, asof, CloseoutMode.DEFAULT,
                           grid.source_identities,
                           grid.initial_nodes(), initial_fixings(plan) if plan is not None else {},
                           plan.semantic_digest if plan is not None else None)


def update_path(state: PathMarketState, observation_date: date,
                discount_nodes: Mapping[str, tuple[float, ...]], *,
                plan: LifecyclePlan | None = None,
                observed_fixings: Mapping[FixingKey, float] | None = None,
                evaluation_date: date | None = None,
                mode: CloseoutMode = CloseoutMode.DEFAULT) -> PathMarketState:
    """Advance one path; lock only scheduled fixings explicitly observed today."""
    _date(observation_date, "observation_date")
    if observation_date < state.observation_date:
        raise ValueError("path cannot move backward; open a fresh path to reset")
    evaluation_date = observation_date if evaluation_date is None else evaluation_date
    mode = CloseoutMode(mode)
    records = dict(state.fixings)
    observations = dict(observed_fixings or {})
    if plan is not None:
        if plan.asof != state.grid.identity.clock_reference_date or plan.semantic_digest != state.plan_digest:
            raise ValueError("lifecycle plan differs from path market state")
        required = {r.key for r in plan.fixing_requirements}
        for key, value in observations.items():
            if key not in required or key.fixing_date != observation_date:
                raise ValueError("fixing observation is unscheduled or dated incorrectly")
            if key in records and records[key].status.value in {"historical", "locked"}:
                raise ValueError("historical or locked fixing cannot be overwritten")
            records[key] = lock_fixing(value, observation_date)
        start = state.observation_date
        missing = {key for key in required
                   if (start < key.fixing_date <= observation_date or
                       start == observation_date == plan.asof == key.fixing_date)
                   and (key not in records or records[key].status.value == "projected")}
        if missing:
            raise MissingFixingError(f"missing explicit path fixing observations: {sorted(missing)}")
    elif observations or state.plan_digest is not None:
        raise ValueError("path fixing updates require the bound lifecycle plan")
    return PathMarketState(state.grid, state.path_id, observation_date, evaluation_date, mode,
                           state.curve_provenance, discount_nodes, records, state.plan_digest)
