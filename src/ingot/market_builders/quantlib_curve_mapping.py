"""Immutable snapshots of selected QuantLib yield-curve forms."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from typing import Literal

import QuantLib as ql

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.scenario_identity import canonical_day_counter

CurveRole = Literal["discount", "projection"]


def _py_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _calendar_name(calendar: ql.Calendar) -> str:
    if calendar.empty():
        return "no-calendar"
    try:
        name = str(calendar.name())
    except RuntimeError as exc:
        raise ValueError("curve calendar metadata is not readable") from exc
    if not name:
        raise ValueError("curve calendar metadata is empty")
    return name


def _compounding_name(value: int) -> str:
    names = {
        ql.Simple: "Simple", ql.Compounded: "Compounded",
        ql.Continuous: "Continuous", ql.SimpleThenCompounded: "SimpleThenCompounded",
        ql.CompoundedThenSimple: "CompoundedThenSimple",
    }
    try:
        return names[value]
    except KeyError as exc:
        raise ValueError("flat-forward compounding is unsupported") from exc


def _frequency_name(value: int) -> str:
    names = {ql.NoFrequency: "NoFrequency", ql.Once: "Once", ql.Annual: "Annual",
             ql.Semiannual: "Semiannual", ql.EveryFourthMonth: "EveryFourthMonth",
             ql.Quarterly: "Quarterly", ql.Bimonthly: "Bimonthly", ql.Monthly: "Monthly",
             ql.EveryFourthWeek: "EveryFourthWeek", ql.Biweekly: "Biweekly", ql.Weekly: "Weekly",
             ql.Daily: "Daily"}
    try:
        return names[value]
    except KeyError as exc:
        raise ValueError("flat-forward frequency is unsupported") from exc


@dataclass(frozen=True, slots=True)
class QuantLibCurveSnapshot:
    """Frozen semantic inputs used to reconstruct a supported QL term structure."""

    role: CurveRole
    source_identity: str
    source_type: str
    reference_date: date
    source_day_counter: str
    interpolation: str
    value_representation: str
    dated_values: tuple[tuple[date, float], ...]
    jump_factors: tuple[tuple[date, float], ...]
    flat_rate: float | None
    compounding: str | None
    frequency: str | None
    calendar: str
    source_max_date: date
    through_date: date
    source_allows_extrapolation: bool
    effective_allows_extrapolation: bool
    provenance: str


@dataclass(frozen=True, slots=True)
class QuantLibCurveMapping:
    """A role-bound, immutable view plus the source signature it represents."""

    snapshot: QuantLibCurveSnapshot
    view: ModelClockCurveView
    _requested_extrapolation: bool | None
    model_day_counter: str

    @property
    def role(self) -> CurveRole:
        return self.snapshot.role

    def assert_source_unchanged(self, curve: ql.YieldTermStructure) -> None:
        """Reject a source whose current content differs from this frozen view."""
        try:
            current = _make_mapping(
                curve, role=self.role, through_date=self.snapshot.through_date,
                source_identity=self.snapshot.source_identity,
                model_day_counter=self.model_day_counter,
                allow_extrapolation=self._requested_extrapolation,
                jump_factors=self.snapshot.jump_factors,
            )
        except (ValueError, RuntimeError) as exc:
            raise ValueError("QuantLib source curve changed after its snapshot was mapped") from exc
        if current.snapshot.provenance != self.snapshot.provenance:
            raise ValueError("QuantLib source curve changed after its snapshot was mapped")


def _capture(curve: ql.YieldTermStructure, *, role: CurveRole, through_date: date,
             source_identity: str, allow_extrapolation: bool | None,
             jump_factors: tuple[tuple[date, float], ...] | None):
    if not isinstance(curve, ql.YieldTermStructure):
        raise TypeError("a QuantLib yield term structure is required")
    if role not in ("discount", "projection"):
        raise ValueError("curve role must be discount or projection")
    if (isinstance(through_date, datetime) or not isinstance(through_date, date)
            or not isinstance(source_identity, str) or not source_identity.strip()):
        raise ValueError("a source identity and calendar-date horizon are required")
    if allow_extrapolation is not None and type(allow_extrapolation) is not bool:
        raise ValueError("allow_extrapolation must be true, false, or omitted")

    source_type = type(curve)
    node_curve = source_type in (ql.DiscountCurve, ql.PiecewiseLogLinearDiscount,
                                 ql.ZeroCurve, ql.PiecewiseLinearZero)
    if node_curve and jump_factors is None:
        raise ValueError("node-based curves require explicit source jump metadata")
    if not node_curve and jump_factors not in (None, ()):
        raise ValueError("jump factors are unsupported for this source curve form")
    day_counter = curve.dayCounter()
    source_clock = canonical_day_counter(day_counter.name())
    if source_clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError("curve mapping supports ACT/360 and ACT/365F source clocks")
    reference_date = curve.referenceDate()
    reference = _py_date(reference_date)
    maximum = _py_date(curve.maxDate())
    if through_date <= reference:
        raise ValueError("curve mapping horizon must follow its reference date")
    source_allows = bool(curve.allowsExtrapolation())
    effective_allows = source_allows if allow_extrapolation is None else allow_extrapolation
    if through_date > maximum and not effective_allows:
        raise ValueError("requested horizon exceeds the source curve without explicit extrapolation")

    calendar = None
    calendar_name = "not-applicable"
    try:
        calendar = curve.calendar()
        calendar_name = _calendar_name(calendar)
    except (AttributeError, RuntimeError):
        if source_type is not ql.FlatForward:
            raise ValueError("source curve calendar cannot be captured")

    dated_values: tuple[tuple[date, float], ...] = ()
    flat_rate = None
    compounding = frequency = None
    try:
        normalized_jumps = tuple((day, float(value)) for day, value in (jump_factors or ()))
    except (TypeError, ValueError) as exc:
        raise ValueError("source jump metadata must contain date and numeric factor pairs") from exc
    if (any(isinstance(day, datetime) or not isinstance(day, date)
            or not isfinite(float(value)) or float(value) <= 0
            for day, value in normalized_jumps)
            or any(day <= reference for day, _ in normalized_jumps)
            or any(b[0] <= a[0] for a, b in zip(normalized_jumps, normalized_jumps[1:]))):
        raise ValueError("source jump metadata must be positive, ordered future date factors")
    jump_handles = [ql.QuoteHandle(ql.SimpleQuote(float(value)))
                    for _, value in normalized_jumps]
    jump_dates = [_ql_date(day) for day, _ in normalized_jumps]

    if source_type in (ql.DiscountCurve, ql.PiecewiseLogLinearDiscount):
        try:
            nodes = tuple(curve.nodes())
        except (AttributeError, RuntimeError) as exc:
            raise ValueError("discount curve nodes cannot be captured") from exc
        dated_values = tuple((_py_date(node_date), float(value)) for node_date, value in nodes)
        interpolation = "LogLinearDiscount"
        representation = "discount_factor_nodes"
        if (len(dated_values) < 2 or dated_values[0][0] != reference
                or abs(dated_values[0][1] - 1.0) > 1e-12
                or any(not isfinite(value) or value <= 0 for _, value in dated_values)
                or any(b[0] <= a[0] for a, b in zip(dated_values, dated_values[1:]))):
            raise ValueError("discount nodes must be ordered, positive, and anchored at P(0)=1")
        clone = ql.DiscountCurve([_ql_date(day) for day, _ in dated_values],
                                 [value for _, value in dated_values], day_counter,
                                 calendar, jump_handles, jump_dates, ql.LogLinear())
    elif source_type in (ql.ZeroCurve, ql.PiecewiseLinearZero):
        try:
            nodes = tuple(curve.nodes())
        except (AttributeError, RuntimeError) as exc:
            raise ValueError("zero-rate curve nodes cannot be captured") from exc
        dated_values = tuple((_py_date(node_date), float(value)) for node_date, value in nodes)
        interpolation = "LinearZeroRate"
        representation = "zero_rate_nodes"
        if (len(dated_values) < 2 or dated_values[0][0] != reference
                or any(not isfinite(value) for _, value in dated_values)
                or any(b[0] <= a[0] for a, b in zip(dated_values, dated_values[1:]))):
            raise ValueError("zero-rate nodes must be finite, ordered, and start at the reference date")
        # The values are continuous zero rates, never discount factors.
        clone = ql.ZeroCurve([_ql_date(day) for day, _ in dated_values],
                             [value for _, value in dated_values], day_counter,
                             calendar, jump_handles, jump_dates, ql.Linear(),
                             ql.Continuous, ql.Annual)
    elif source_type is ql.FlatForward:
        compounding_value = int(curve.compounding())
        frequency_value = int(curve.compoundingFrequency())
        compounding = _compounding_name(compounding_value)
        frequency = _frequency_name(frequency_value)
        flat_rate = float(curve.zeroRate(1.0, compounding_value, frequency_value, True).rate())
        if not isfinite(flat_rate):
            raise ValueError("flat-forward rate must be finite")
        interpolation = f"FlatForward:{compounding}:{frequency}"
        representation = "flat_forward_rate"
        clone = ql.FlatForward(reference_date, flat_rate, day_counter,
                               compounding_value, frequency_value)
    else:
        raise ValueError(f"unsupported or composite QuantLib curve type: {source_type.__name__}")

    # Check that the reconstructed fixed-form curve matches the live source
    # across nodes, interval interiors and the requested horizon. This detects
    # hidden spreads, jumps and non-matching piecewise traits before binding.
    horizon_time = float(day_counter.yearFraction(reference_date, _ql_date(through_date)))
    probes = {0.0, horizon_time}
    if dated_values:
        node_times = tuple(float(day_counter.yearFraction(reference_date, _ql_date(day)))
                           for day, _ in dated_values)
        probes.update(node_times)
        probes.update((left + right) / 2 for left, right in zip(node_times, node_times[1:]))
    else:
        probes.update(horizon_time * part / 12 for part in range(1, 12))
    probes.update(horizon_time * part / 37 for part in range(1, 37))
    for time in sorted(probes):
        source_value = float(curve.discount(time, effective_allows))
        clone_value = float(clone.discount(time, effective_allows))
        if (not isfinite(source_value) or source_value <= 0
                or abs(source_value - clone_value) > 2e-12 * max(1.0, abs(source_value))):
            raise ValueError("source curve includes unsupported jumps, spreads, or interpolation semantics")
    for jump_day, _ in normalized_jumps:
        for boundary_day in (jump_day.fromordinal(jump_day.toordinal() - 1),
                             jump_day, jump_day.fromordinal(jump_day.toordinal() + 1)):
            if reference <= boundary_day <= through_date:
                source_value = float(curve.discount(_ql_date(boundary_day), effective_allows))
                clone_value = float(clone.discount(_ql_date(boundary_day), effective_allows))
                if abs(source_value - clone_value) > 2e-12 * max(1.0, abs(source_value)):
                    raise ValueError("source jump metadata differs from effective QuantLib discounts")

    payload = (role, source_identity.strip(), source_type.__module__, source_type.__qualname__,
               reference, source_clock, interpolation, representation, dated_values,
               normalized_jumps, flat_rate,
               compounding, frequency, calendar_name, maximum, through_date,
               source_allows, effective_allows)
    provenance = "ql-snapshot:" + sha256(repr(payload).encode("utf-8")).hexdigest()
    policy = ("source-extrapolation-enabled" if effective_allows and source_allows
              else "explicit-extrapolation-enabled" if effective_allows
              else "source-bounded" if allow_extrapolation is None
              else "explicitly-bounded")
    snapshot = QuantLibCurveSnapshot(
        role, source_identity.strip(), source_type.__name__, reference, source_clock,
        interpolation, representation, dated_values, normalized_jumps, flat_rate, compounding,
        frequency, calendar_name, maximum, through_date, source_allows,
        effective_allows, provenance,
    )
    return snapshot, clone, policy


def _make_mapping(
    curve: ql.YieldTermStructure,
    *,
    role: CurveRole,
    through_date: date,
    source_identity: str,
    model_day_counter: str = "ACT/365F",
    allow_extrapolation: bool | None = None,
    jump_factors: tuple[tuple[date, float], ...] | None = None,
) -> QuantLibCurveMapping:
    """Freeze a supported QL curve and bind its exact interpolation to model time."""
    if canonical_day_counter(model_day_counter) != "ACT/365F":
        raise ValueError("shared model curve clock must be ACT/365F")
    snapshot, fixed_curve, policy = _capture(
        curve, role=role, through_date=through_date,
        source_identity=source_identity, allow_extrapolation=allow_extrapolation,
        jump_factors=jump_factors,
    )
    ref_ql = _ql_date(snapshot.reference_date)
    dc = fixed_curve.dayCounter()
    horizon = float(dc.yearFraction(ref_ql, _ql_date(through_date)))
    step = 360.0 if snapshot.source_day_counter == "ACT/360" else 365.0

    def time_from_date(value_date: date) -> float:
        if isinstance(value_date, datetime) or not isinstance(value_date, date):
            raise ValueError("curve dates must be calendar dates")
        return (value_date - snapshot.reference_date).days / step

    def discount_time(time: float) -> float:
        return float(fixed_curve.discount(float(time), snapshot.effective_allows_extrapolation))

    if snapshot.dated_values:
        dates = tuple(day for day, _ in snapshot.dated_values if day <= through_date)
    else:
        dates = (snapshot.reference_date,)
    knots = tuple((time_from_date(day),
                   1.0 if day == snapshot.reference_date
                   else float(fixed_curve.discount(_ql_date(day), snapshot.effective_allows_extrapolation)))
                  for day in dates)
    source = ContinuousCurveView(
        snapshot.reference_date, snapshot.source_day_counter, snapshot.interpolation,
        horizon, snapshot.provenance, time_from_date, discount_time, knots, policy,
        tuple(day for day, _ in snapshot.jump_factors if day <= through_date),
    )
    view = ModelClockCurveView(source, tuple((day, df) for day, (_, df) in zip(dates, knots)),
                               model_day_counter)
    return QuantLibCurveMapping(snapshot, view, allow_extrapolation, model_day_counter)


def map_quantlib_yield_curve(
    curve: ql.YieldTermStructure,
    *,
    role: CurveRole,
    through_date: date,
    source_identity: str,
    model_day_counter: str = "ACT/365F",
    allow_extrapolation: bool | None = None,
    jump_factors: tuple[tuple[date, float], ...] | None = None,
) -> QuantLibCurveMapping:
    """Map an explicitly role-bound discount or projection curve."""
    if role not in ("discount", "projection"):
        raise ValueError("curve role must be explicitly discount or projection")
    return _make_mapping(
        curve, role=role, through_date=through_date, source_identity=source_identity,
        model_day_counter=model_day_counter, allow_extrapolation=allow_extrapolation,
        jump_factors=jump_factors,
    )


__all__ = ["CurveRole", "QuantLibCurveMapping", "QuantLibCurveSnapshot",
           "map_quantlib_yield_curve"]
