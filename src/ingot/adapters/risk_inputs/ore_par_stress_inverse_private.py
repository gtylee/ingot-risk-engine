"""Private absolute-par inversion for one source-bound aliased rates curve.

This is a numerical component only. It does not bind a public analytic, write
reports, or claim support for relative, mixed-curve, credit, or volatility
conversion.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, log
from types import MappingProxyType
from typing import Mapping, Sequence

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_zero_to_par_private import (
    PrivateParQuoteEvaluation, SpreadedParCurveRole,
    evaluate_private_spreaded_par_quotes,
)
from ingot.market_types import BuiltMarket
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument


class PrivateParStressInversionError(ValueError):
    """A private absolute par target cannot be safely inverted."""


@dataclass(frozen=True, slots=True)
class PrivateParStressInversion:
    """Source-built targets, solved zero shifts, and final repriced quotes."""

    base_quotes: Mapping[RiskFactorKey, float]
    target_quotes: Mapping[RiskFactorKey, float]
    zero_shifts: Mapping[RiskFactorKey, float]
    recomputed_quotes: Mapping[RiskFactorKey, float]
    pillars: Mapping[RiskFactorKey, ql.Date]

    def __post_init__(self) -> None:
        keys = set(self.base_quotes)
        if (not keys or any(set(getattr(self, name)) != keys for name in
                            ("target_quotes", "zero_shifts", "recomputed_quotes", "pillars"))):
            raise PrivateParStressInversionError("private inverse result has inconsistent helper keys")
        for name in ("base_quotes", "target_quotes", "zero_shifts", "recomputed_quotes", "pillars"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def quote_residuals(self) -> Mapping[RiskFactorKey, float]:
        return MappingProxyType({key: self.recomputed_quotes[key] - self.target_quotes[key]
                                 for key in self.base_quotes})


def solve_bracketed_par_rate(quote_residual, key, *, low, high, guess, accuracy,
                             min_abs_slope=1e-12, max_evaluations=100) -> float:
    """Solve and validate one quoted rate residual in its caller's coordinate."""
    try:
        low_value, high_value = quote_residual(low), quote_residual(high)
        if low_value == 0.0:
            solved = low
        elif high_value == 0.0:
            solved = high
        elif (low_value < 0.0) == (high_value < 0.0):
            raise PrivateParStressInversionError(
                f"absolute par target is not bracketed for helper {key}")
        else:
            solver = ql.Brent()
            solver.setMaxEvaluations(max_evaluations)
            solved = float(solver.solve(
                lambda value: quote_residual(value) * 1e6,
                accuracy, guess, low, high))
    except PrivateParStressInversionError:
        raise
    except Exception as exc:
        raise PrivateParStressInversionError(
            f"absolute par root failed for helper {key}: {exc}") from exc

    step = max(1e-7, abs(solved) * 1e-7)
    left, right = max(low, solved - step), min(high, solved + step)
    slope = ((quote_residual(right) - quote_residual(left)) / (right - left)
             if right > left else 0.0)
    if not isfinite(slope) or abs(slope) <= min_abs_slope:
        raise PrivateParStressInversionError(
            f"absolute par target is ill-conditioned for helper {key}")
    return solved


def invert_private_absolute_par_shifts(
    instruments: Sequence[RateParInstrument],
    base_market: BuiltMarket,
    curve_roles: Sequence[SpreadedParCurveRole],
    ordered_keys: Sequence[RiskFactorKey],
    target_par_shifts: Mapping[RiskFactorKey, float],
    *,
    at_par: bool,
    shift_type: str = "Absolute",
    unit: str = "decimal",
    lower_bound: float = -0.25,
    upper_bound: float = 0.25,
    accuracy: float = 1e-9,
    min_abs_slope: float = 1e-12,
    max_evaluations: int = 100,
    solve_discount_ratios: bool = False,
) -> PrivateParStressInversion:
    """Invert one aligned aliased rates curve by ordered helper repricing.

    ``ordered_keys`` must name a prefix of the aligned curve helpers in
    increasing pillar order. Unspecified keys in that prefix receive a zero
    absolute par shock, matching the native conversion's sequential treatment
    of an explicitly zero bucket. Later curve knots remain at their source
    zero-shift state, so the result only proves the requested prefix. The
    stress analytic can solve in native discount-ratio coordinates, with
    bounds stated as absolute discount factors.
    """
    if shift_type != "Absolute" or unit != "decimal":
        raise PrivateParStressInversionError(
            "private par inversion accepts only absolute decimal-rate targets")
    if (type(at_par) is not bool or not isfinite(lower_bound) or not isfinite(upper_bound)
            or lower_bound >= upper_bound or not isfinite(accuracy) or accuracy <= 0
            or not isinstance(solve_discount_ratios, bool) or (solve_discount_ratios and lower_bound <= 0)
            or not isfinite(min_abs_slope) or min_abs_slope <= 0
            or type(max_evaluations) is not int or max_evaluations <= 0):
        raise PrivateParStressInversionError("private par inversion controls are invalid")
    roles = tuple(curve_roles)
    keys = tuple(ordered_keys)
    if len(keys) == 0 or len(keys) != len(set(keys)):
        raise PrivateParStressInversionError("private par inversion needs unique ordered helper keys")
    if (len(roles) != 2 or {role.role for role in roles} != {"discount", "forward"}
            or len({role.state.curve_id for role in roles}) != 1
            or any(role.state.shift_type != "Absolute" for role in roles)
            or any(any(value != 0.0 for value in role.state.shifts) for role in roles)):
        raise PrivateParStressInversionError(
            "private par inversion requires a zero-shift aliased discount/forward source curve")

    base = evaluate_private_spreaded_par_quotes(instruments, base_market, roles, at_par=at_par)
    if not set(keys) <= set(base.base_quotes):
        raise PrivateParStressInversionError("ordered keys contain an unsupported par helper")
    if set(target_par_shifts) - set(keys):
        raise PrivateParStressInversionError("par targets contain an out-of-scope helper key")
    if len(keys) > len(roles[0].state.shift_times):
        raise PrivateParStressInversionError("ordered helper keys exceed the spreaded curve knots")

    discount_role = next(role for role in roles if role.role == "discount")
    source = base_market.discount_curves.get(discount_role.name.upper())
    if source is None:
        raise PrivateParStressInversionError("selected discount source curve is unavailable")
    asof = ql.Date(base_market.asof.day, base_market.asof.month, base_market.asof.year)
    expected_times = tuple(float(source.dayCounter().yearFraction(asof, base.pillars[key])) for key in keys)
    if (any(base.pillars[right] <= base.pillars[left] for left, right in zip(keys, keys[1:]))
            or any(abs(a - b) > 1e-12 for a, b in
                   zip(expected_times, roles[0].state.shift_times[:len(keys)]))):
        raise PrivateParStressInversionError(
            "ordered helper keys must match the source-aligned maturity grid")
    if roles[1].state != roles[0].state:
        raise PrivateParStressInversionError("aliased discount/forward inputs differ")

    shifts_by_key: dict[RiskFactorKey, float] = {}
    targets: dict[RiskFactorKey, float] = {}
    current = list(roles[0].state.shifts)
    for index, key in enumerate(keys):
        bump = target_par_shifts.get(key, 0.0)
        if (isinstance(bump, bool) or not isinstance(bump, (int, float))
                or not isfinite(float(bump))):
            raise PrivateParStressInversionError("absolute par shifts must be finite decimal rates")
        target = base.base_quotes[key] + float(bump)
        if not isfinite(target):
            raise PrivateParStressInversionError("absolute par target is non-finite")
        targets[key] = target

        time = expected_times[index]
        low, high, guess = lower_bound, upper_bound, current[index]
        if solve_discount_ratios:
            base_discount = source.discount(base.pillars[key])
            low, high, guess = lower_bound / base_discount, upper_bound / base_discount, 1.0
            if not low < guess < high:
                raise PrivateParStressInversionError(f"par target starts outside the solver bracket for {key}")

        def quote_residual(value: float) -> float:
            trial = list(current)
            trial[index] = -log(value) / time if solve_discount_ratios else float(value)
            trial_roles = tuple(
                SpreadedParCurveRole(role.role, role.name,
                                     replace(role.state, shifts=tuple(trial)), role.query_dates)
                for role in roles
            )
            result = evaluate_private_spreaded_par_quotes(
                instruments, base_market, trial_roles, at_par=at_par)
            return result.shifted_quotes[key] - target

        solved = solve_bracketed_par_rate(
            quote_residual, key, low=low, high=high, guess=guess, accuracy=accuracy,
            min_abs_slope=min_abs_slope, max_evaluations=max_evaluations)
        zero_shift = -log(solved) / time if solve_discount_ratios else solved
        current[index] = zero_shift
        shifts_by_key[key] = zero_shift

    final_roles = tuple(
        SpreadedParCurveRole(role.role, role.name,
                             replace(role.state, shifts=tuple(current)), role.query_dates)
        for role in roles
    )
    final = evaluate_private_spreaded_par_quotes(instruments, base_market, final_roles, at_par=at_par)
    return PrivateParStressInversion(
        {key: base.base_quotes[key] for key in keys}, targets, shifts_by_key,
        {key: final.shifted_quotes[key] for key in keys},
        {key: base.pillars[key] for key in keys},
    )


__all__ = ["PrivateParStressInversion", "PrivateParStressInversionError",
           "invert_private_absolute_par_shifts"]
