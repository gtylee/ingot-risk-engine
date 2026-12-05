"""Discrete ORE-style funding adjustments on signed, synthetic path marks.

This module deliberately has no raw ORE adapter or CVA/DVA bridge. Currency
marks are deflated by the supplied normalized numeraires exactly once, before
the positive and negative parts are averaged across paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import expm1, isfinite
from typing import Sequence

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.scenario_identity import ScenarioIdentity


DatedCurveView = ContinuousCurveView | ModelClockCurveView


@dataclass(frozen=True, slots=True)
class FundingCurveRole:
    """Preserve a curve's source and model-clock identity under its funding role."""

    role: str
    representation: str
    source_identity: str
    model_identity: str
    source_day_counter: str
    model_day_counter: str


@dataclass(frozen=True, slots=True)
class FundingResult:
    """Signed base-currency amounts: FCA cost, FBA ORE-signed, FVA their sum."""

    dates: tuple[date, ...]
    epe_deflated: tuple[float, ...]
    ene_deflated: tuple[float, ...]
    fca_increments: tuple[float, ...]
    fba_increments: tuple[float, ...]
    fca: float
    fba: float
    fva: float
    survival_mode: str
    identity: ScenarioIdentity
    curve_roles: tuple[FundingCurveRole, FundingCurveRole, FundingCurveRole]


def _vector(values: Sequence[float], count: int, name: str) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if len(result) != count or any(not isfinite(v) for v in result):
        raise ValueError(f"{name} must have {count} finite entries")
    return result


def _curve(curve: DatedCurveView, dates: tuple[date, ...],
           identity: ScenarioIdentity, name: str) -> tuple[float, ...]:
    if not isinstance(curve, (ContinuousCurveView, ModelClockCurveView)):
        raise ValueError(f"{name} must be a supported dated curve view")
    if curve.reference_date != identity.clock_reference_date or curve.day_counter != identity.day_counter:
        raise ValueError(f"{name} reference date/clock must match scenario identity")
    values = tuple(curve.discount_date(d) for d in dates)
    if abs(values[0] - 1.0) > 1e-12:
        raise ValueError(f"{name} must begin at discount 1")
    return values


def _role(role: str, curve: DatedCurveView | None, ois_curve: DatedCurveView) -> FundingCurveRole:
    view = curve if curve is not None else ois_curve
    if isinstance(view, ModelClockCurveView):
        source_id, model_id = view.source_identity, view.model_identity
        source_clock = view.source_day_counter
    else:
        source_id = model_id = view.provenance
        source_clock = view.day_counter
    return FundingCurveRole(role, "dated_curve" if curve is not None else "spread_over_ois",
                            source_id, model_id, source_clock, view.day_counter)


def calculate_funding(
    *, identity: ScenarioIdentity, marks_identity: ScenarioIdentity,
    numeraire_identity: ScenarioIdentity, dates: Sequence[date], path_ids: Sequence[int | str],
    signed_marks: Sequence[Sequence[float]], numeraires: Sequence[Sequence[float]],
    ois_curve: DatedCurveView,
    borrow_curve: DatedCurveView | None = None,
    lend_curve: DatedCurveView | None = None,
    borrow_spreads: Sequence[float] | None = None,
    lend_spreads: Sequence[float] | None = None,
    counterparty_survival: Sequence[float], own_survival: Sequence[float],
    survival_mode: str = "joint",
) -> FundingResult:
    """Integrate funding differentials over ``(date[i-1], date[i]]``.

    ``signed_marks`` and ``numeraires`` are [path,date]; marks are raw currency
    amounts and numeraires are dimensionless with N(0)=1. Each side must have
    either a funding curve or per-interval continuous annual spreads over OIS.
    Spread intervals use the OIS curve's declared date clock.

    ``joint`` uses counterparty and own survival at the left date, matching
    ORE's FBA/FCA. ``counterparty`` matches exOwnSP; ``none`` matches exAllSP.
    FBA retains ORE's signed lending differential; it is often negative when
    the lending rate is below OIS. FVA = FCA + FBA, without CVA/DVA.
    """
    ds = tuple(dates)
    if len(ds) < 2 or any(isinstance(d, datetime) or not isinstance(d, date) for d in ds) or any(a >= b for a, b in zip(ds, ds[1:])):
        raise ValueError("dates must be at least two strictly increasing calendar dates")
    if marks_identity != identity or numeraire_identity != identity:
        raise ValueError("mark and numeraire identities must exactly match scenario identity")
    if ds[0] != identity.clock_reference_date:
        raise ValueError("dates must begin at scenario clock reference date")
    if tuple(path_ids) != identity.path_ids:
        raise ValueError("ordered path_ids must match scenario identity")
    if survival_mode not in {"joint", "counterparty", "none"}:
        raise ValueError("unsupported survival mode")
    if (borrow_curve is None) == (borrow_spreads is None) or (lend_curve is None) == (lend_spreads is None):
        raise ValueError("each funding side needs exactly one curve or spread series")
    n = len(ds)
    marks = tuple(_vector(row, n, "signed_marks row") for row in signed_marks)
    nums = tuple(_vector(row, n, "numeraires row") for row in numeraires)
    if len(marks) != len(identity.path_ids) or len(nums) != len(marks):
        raise ValueError("marks/numeraires must have one row per identity path")
    if any(v <= 0 for row in nums for v in row) or any(abs(row[0] - 1.0) > 1e-12 for row in nums):
        raise ValueError("numeraires must be positive and normalized to one at date zero")
    cpty = _vector(counterparty_survival, n, "counterparty_survival")
    own = _vector(own_survival, n, "own_survival")
    for name, survival in (("counterparty", cpty), ("own", own)):
        if abs(survival[0] - 1.0) > 1e-12 or any(v < 0 or v > 1 for v in survival) or any(a < b for a, b in zip(survival, survival[1:])):
            raise ValueError(f"{name} survival must start at one and be nonincreasing in [0,1]")
    ois = _curve(ois_curve, ds, identity, "ois_curve")
    dt = tuple(ois_curve.time_from_date(ds[i]) - ois_curve.time_from_date(ds[i - 1]) for i in range(1, n))
    if any(not isfinite(t) or t <= 0 for t in dt):
        raise ValueError("OIS date clock must increase strictly")

    def differential(curve: DatedCurveView | None, spreads: Sequence[float] | None, name: str):
        if curve is not None:
            dfs = _curve(curve, ds, identity, name)
            # Require the same date-to-time map, not merely the same clock name.
            if any(abs(curve.time_from_date(d) - ois_curve.time_from_date(d)) > 1e-12 for d in ds):
                raise ValueError(f"{name} date clock differs from OIS")
            return tuple(dfs[i - 1] / dfs[i] - ois[i - 1] / ois[i] for i in range(1, n))
        spread = _vector(spreads, n - 1, name + "_spreads")
        return tuple((ois[i - 1] / ois[i]) * expm1(s * dt[i - 1]) for i, s in enumerate(spread, 1))

    borrow_diff = differential(borrow_curve, borrow_spreads, "borrow_curve")
    lend_diff = differential(lend_curve, lend_spreads, "lend_curve")
    epe = tuple(sum(max(m[i] / num[i], 0.0) for m, num in zip(marks, nums)) / len(marks) for i in range(n))
    ene = tuple(sum(max(-m[i] / num[i], 0.0) for m, num in zip(marks, nums)) / len(marks) for i in range(n))
    weights = tuple((cpty[i - 1] if survival_mode != "none" else 1.0) *
                    (own[i - 1] if survival_mode == "joint" else 1.0) for i in range(1, n))
    fca_terms = tuple(w * x * delta for w, x, delta in zip(weights, epe[1:], borrow_diff))
    fba_terms = tuple(w * x * delta for w, x, delta in zip(weights, ene[1:], lend_diff))
    fca, fba = sum(fca_terms), sum(fba_terms)
    return FundingResult(ds, epe, ene, fca_terms, fba_terms, fca, fba, fca + fba,
                         survival_mode, identity,
                         (_role("ois", ois_curve, ois_curve),
                          _role("borrow", borrow_curve, ois_curve),
                          _role("lend", lend_curve, ois_curve)))
