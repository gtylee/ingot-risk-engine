"""Immutable numerical receipt of exact source moving-curve geometry."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.scenario_pricing.curve_grid_validation import validate_conditional_curve_views
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_moving_curve import MovingLgmCurveGrid


@dataclass(frozen=True, slots=True)
class FrozenRoleGeometry:
    """All scalar coefficients used by a resolved conditional source role.

    Arrays are immutable tuples; no live term-structure or mutable cache
    is stored. The clock name is restricted to existing civil day counters
    which can be recreated without shared mutable calendar state.
    """

    clock_name: str
    times: tuple[float, ...]
    allow_extrapolation: bool
    recipes: tuple[tuple[tuple[float, float, float], ...], ...]

    @property
    def day_counter(self):
        return _exact_clock(self.clock_name)


def _exact_clock(name):
    # QuantLib's display names for the two existing Thirty360 conventions.
    aliases = {"30/360 (US)": "30/360", "30E/360 (Eurobond Basis)": "30E/360"}
    try:
        clock = day_counter(aliases.get(name, name))
    except ValueError as exc:
        raise ValueError(f"frozen source geometry requires an independent civil clock: {name}") from exc
    if clock.name() != name:
        raise ValueError(f"frozen source geometry cannot reproduce exact clock: {name}")
    return clock


def _check_live_grid_values(curve, times, asof):
    """Guard the source receipt at the actual simulation event coordinates."""
    source = curve.term_structure
    extrapolate = bool(source.allowsExtrapolation())
    if source.referenceDate() != ql.Date.from_date(asof):
        raise ValueError("frozen source curve reference changed after scenario generation")
    if (getattr(curve, "interpolation", None) != f"{type(source).__name__}:{source.dayCounter().name()}"
            or f"source-extrapolation-{'enabled' if extrapolate else 'disabled'}"
            not in curve.extrapolation_policy):
        raise ValueError("frozen source curve geometry changed after scenario generation")
    for time in times:
        if float(source.discount(time, extrapolate)) != curve.discount(time):
            raise ValueError("frozen source curve values changed after scenario generation")


@dataclass(frozen=True, slots=True)
class OreFrozenShiftGeometry:
    """Source-specific recipe snapshot, built once and reused by all slabs."""

    roles: Mapping[tuple[bool, str, str], FrozenRoleGeometry]
    spans: Mapping[tuple[int, bool], tuple[float, ...]]
    identity: str

    def __post_init__(self):
        object.__setattr__(self, "roles", MappingProxyType(dict(self.roles)))
        object.__setattr__(self, "spans", MappingProxyType(dict(self.spans)))

    @classmethod
    def from_market(cls, market: LgmScenarioMarket):
        paths, spec = market.paths, market.spec
        grid = market.conditional_curve_grid
        asof = paths.identity.clock_reference_date
        dates, times = paths.grid.calendar_dates, paths.grid.model_times

        # The term structures themselves are mutable QL handles. Verify
        # calibrated event discounts and the sampled conditional roles
        # against their original receipt before obtaining fresh recipes.
        sources = dict(spec.rate_curves)
        checked = {id(curve): curve for curve in sources.values()}
        for binding in (*market.discount_curves.values(), *market.projection_curves.values()):
            checked[id(binding.curve)] = binding.curve
        for curve in checked.values():
            _check_live_grid_values(curve, times, asof)
        validate_conditional_curve_views(
            paths, market.discount_curves, market.projection_curves,
            market.conditional_discount_curves, market.conditional_projection_curves, grid,
        )

        generator = _exact_clock(sources[spec.domestic_currency].term_structure.dayCounter().name())
        q_asof = ql.Date.from_date(asof)
        spans = {}
        for row, (day, time) in enumerate(zip(dates, times)):
            q_day = ql.Date.from_date(day)
            tenors = grid.node_dates(day)[1:]
            for projection in (False, True):
                curve_time = float(generator.yearFraction(q_asof, q_day)) if projection else time
                spans[row, projection] = tuple(
                    (curve_time + generator.yearFraction(q_day, ql.Date.from_date(tenor))) - curve_time
                    for tenor in tenors
                )

        roles = {}
        # Independent local recipe builder also avoids any previously cached
        # tenor dates, not only the previous scalar node recipes.
        moving = MovingLgmCurveGrid(
            paths, spec, market.discount_curves, market.projection_curves,
            market.conditional_discount_curves, market.conditional_projection_curves, grid,
        )
        for projection, bindings in ((False, market.discount_curves), (True, market.projection_curves)):
            for binding in bindings.values():
                key = projection, binding.currency, binding.reference
                target = binding.curve.term_structure
                clock = _exact_clock(target.dayCounter().name())
                geometry = grid.moving_geometry(asof, clock)
                # Deliberately bypass the live mutable _recipes cache: the
                # receipt must represent fresh selected source economics.
                recipes = tuple(
                    moving._node_recipe(binding, row, day, time, projection)
                    for row, (day, time) in enumerate(zip(dates, times))
                )
                if (any(len(recipe) != len(grid.tenors) for recipe in recipes)
                        or any(not all(isfinite(v) for v in term)
                               for recipe in recipes for term in recipe)):
                    raise ValueError("frozen source moving-curve recipes must be finite and complete")
                frozen = FrozenRoleGeometry(clock.name(), tuple(map(float, geometry.times)),
                                            bool(target.allowsExtrapolation()), recipes)
                if roles.setdefault(key, frozen) != frozen:
                    raise ValueError("aliased source curve role has different frozen geometry")
        payload = (grid.digest, paths.grid_fingerprint, tuple(paths.curve_fingerprints.items()),
                   tuple(roles.items()), tuple(spans.items()))
        return cls(roles, spans, sha256(repr(payload).encode()).hexdigest())

    def role(self, binding, projection):
        return self.roles[projection, binding.currency, binding.reference]
