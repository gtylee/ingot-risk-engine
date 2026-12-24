"""Typed inputs and isolated batch evaluation for historical QuantLib coupons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, field, asdict
from datetime import date, datetime
import logging
from math import isfinite
from pathlib import Path
import json
import os
import subprocess
import sys

from ingot.conventions.indices import IndexOverrideSpec
from ingot.conventions.calendar_adjustments import CalendarAdjustment


_LOG = logging.getLogger(__name__)


def _date(value: date, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a calendar date")
    return value


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True, slots=True)
class HistoricalIborCashflow:
    index_name: str
    accrual_start: date
    accrual_end: date
    payment_date: date
    nominal: float
    day_count: str
    gearing: float = 1.0
    spread: float = 0.0
    reference_period_start: date | None = None
    reference_period_end: date | None = None
    ex_coupon_date: date | None = None
    fixing_days: int | None = None
    index_override: IndexOverrideSpec | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        from ingot.conventions.indices import resolve_index
        try:
            convention = resolve_index(self.index_name, override=self.index_override)
        except ValueError as exc:
            raise ValueError("unsupported named IBOR index") from exc
        if convention.overnight:
            raise ValueError("overnight index is not an IBOR cashflow")
        for name in ("accrual_start", "accrual_end", "payment_date"):
            _date(getattr(self, name), name)
        if not self.accrual_start < self.accrual_end <= self.payment_date:
            raise ValueError("invalid accrual/payment dates")
        for name in ("nominal", "gearing", "spread"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.nominal < 0:
            raise ValueError("nominal must be nonnegative")
        if self.day_count not in ("Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"):
            raise ValueError("unsupported explicit coupon day count")
        if self.fixing_days is not None and (
                isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int)
                or self.fixing_days < 0):
            raise ValueError("fixing_days must be a non-negative integer or None")
        if (self.reference_period_start is None) != (self.reference_period_end is None):
            raise ValueError("reference period dates must be supplied together")
        if self.reference_period_start is not None:
            _date(self.reference_period_start, "reference_period_start")
            _date(self.reference_period_end, "reference_period_end")
            if self.reference_period_end <= self.reference_period_start:
                raise ValueError("invalid reference period")
        if self.ex_coupon_date is not None:
            _date(self.ex_coupon_date, "ex_coupon_date")
            if self.ex_coupon_date > self.payment_date:
                raise ValueError("ex coupon date follows payment")


@dataclass(frozen=True, slots=True)
class QLCashflowValue:
    fixing_date: date
    fixing: float  # coupon.indexFixing(): rate actually used by the coupon
    index_fixing: float  # index.fixing(): index-tenor forecast or history
    coupon_rate: float  # gearing * fixing + spread
    amount: float
    accrued_amount: float
    npv: float
    swap_engine_npv: float
    accrual_fraction: float
    discount_factor: float | None


@dataclass(frozen=True, slots=True)
class HistoricalOvernightCashflow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    nominal: float
    spread: float = 0.0
    day_count: str = "Actual/360"
    index_name: str = "EUR-EONIA"
    fixing_days: int | None = None
    index_override: IndexOverrideSpec | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name in ("accrual_start", "accrual_end", "payment_date"):
            _date(getattr(self, name), name)
        if not self.accrual_start < self.accrual_end <= self.payment_date:
            raise ValueError("invalid overnight accrual/payment dates")
        if _finite(self.nominal, "nominal") < 0:
            raise ValueError("nominal must be nonnegative")
        _finite(self.spread, "spread")
        if self.day_count not in ("Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"):
            raise ValueError("unsupported overnight coupon day count")
        from ingot.conventions.indices import resolve_index
        try:
            convention = resolve_index(self.index_name, override=self.index_override)
        except ValueError as exc:
            raise ValueError("unsupported named overnight index") from exc
        if not convention.overnight:
            raise ValueError("term index is not an overnight cashflow")
        if self.fixing_days is not None and (
                isinstance(self.fixing_days, bool) or not isinstance(self.fixing_days, int)
                or self.fixing_days < 0):
            raise ValueError("fixing_days must be a non-negative integer or None")


@dataclass(frozen=True, slots=True)
class QLOvernightValue:
    amount: float
    accrued_amount: float
    quantlib_accrued_amount: float
    npv: float
    fixing_dates: tuple[date, ...]
    index_fixings: tuple[float, ...]
    fixing_date: date
    fixing_value: float
    coupon_rate: float
    accrual_fraction: float
    discount_factor: float | None


@dataclass(frozen=True, slots=True)
class DatedDiscountCurveInput:
    """Serializable QL log-linear discount view, bound to source identity."""

    reference_date: date
    source_id: str
    source_identity: str
    day_count: str
    knots: tuple[tuple[date, float], ...]
    interpolation: str = "LogLinear"
    extrapolation: bool = False

    def __post_init__(self) -> None:
        _date(self.reference_date, "curve reference date")
        if not self.source_id or not self.source_identity:
            raise ValueError("curve source ID and identity are required")
        if self.day_count not in ("A365F", "A365", "Actual/365 (Fixed)", "A360", "Actual/360"):
            raise ValueError("unsupported dated curve day count")
        if self.interpolation != "LogLinear" or not isinstance(self.extrapolation, bool):
            raise ValueError("only explicit LogLinear interpolation is supported")
        knots = tuple((_date(day, "curve knot date"), _finite(df, "discount factor"))
                      for day, df in self.knots)
        if (len(knots) < 2 or knots[0][0] != self.reference_date or
                abs(knots[0][1] - 1) > 1e-12 or any(df <= 0 for _, df in knots) or
                any(a[0] >= b[0] for a, b in zip(knots, knots[1:]))):
            raise ValueError("dated discount knots must start at unit DF and increase")
        object.__setattr__(self, "knots", knots)


def _curve_payload(curve: DatedDiscountCurveInput) -> dict:
    if not isinstance(curve, DatedDiscountCurveInput):
        raise ValueError("dated QuantLib curve input required")
    return {"reference_date": curve.reference_date.isoformat(),
            "source_id": curve.source_id, "source_identity": curve.source_identity,
            "day_count": curve.day_count, "interpolation": curve.interpolation,
            "extrapolation": curve.extrapolation,
            "knots": [(day.isoformat(), df) for day, df in curve.knots]}



@dataclass(frozen=True, slots=True)
class QuantLibCouponContext:
    """Complete immutable market and convention identity for compatible coupons."""

    asof: date
    historical_fixings: Mapping[date, float] | tuple[tuple[date, float], ...]
    forward_flat_rate: float | None
    discount_flat_rate: float | None
    today_fixing: str
    include_settled_payment: bool
    forward_curve: DatedDiscountCurveInput | None
    discount_curve: DatedDiscountCurveInput | None
    use_at_par_coupons_curves: bool
    use_at_par_coupons_trades: bool
    calendar_identity: tuple[str, ...]
    calendar_adjustments: tuple[CalendarAdjustment, ...] = ()

    def __post_init__(self) -> None:
        _date(self.asof, "asof")
        if self.today_fixing not in ("historical", "projected"):
            raise ValueError("today_fixing must be historical or projected")
        if (self.forward_flat_rate is None) == (self.forward_curve is None) or \
           (self.discount_flat_rate is None) == (self.discount_curve is None):
            raise ValueError("exactly one flat rate or dated view is required for each curve")
        for name in ("forward_flat_rate", "discount_flat_rate"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, name))
        for curve in (self.forward_curve, self.discount_curve):
            if curve is not None and curve.reference_date != self.asof:
                raise ValueError("dated curve reference date must equal valuation date")
        for name in ("include_settled_payment", "use_at_par_coupons_curves",
                     "use_at_par_coupons_trades"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")
        source = self.historical_fixings
        rows = tuple(source.items()) if isinstance(source, Mapping) else tuple(source)
        normalized = tuple(sorted((_date(day, "fixing date"), _finite(rate, "historical fixing"))
                                  for day, rate in rows))
        if len({day for day, _ in normalized}) != len(normalized):
            raise ValueError("historical fixing dates must be unique")
        calendar = tuple(self.calendar_identity)
        if not calendar or any(not isinstance(part, str) for part in calendar):
            raise ValueError("configured calendar identity is required")
        object.__setattr__(self, "historical_fixings", normalized)
        object.__setattr__(self, "calendar_identity", calendar)


@dataclass(frozen=True, slots=True)
class HistoricalIborEvaluationRequest:
    cashflow: HistoricalIborCashflow
    context: QuantLibCouponContext

    def __post_init__(self) -> None:
        if not isinstance(self.cashflow, HistoricalIborCashflow):
            raise TypeError("HistoricalIborCashflow required")
        if not isinstance(self.context, QuantLibCouponContext):
            raise TypeError("QuantLibCouponContext required")


@dataclass(frozen=True, slots=True)
class HistoricalOvernightEvaluationRequest:
    cashflow: HistoricalOvernightCashflow
    context: QuantLibCouponContext

    def __post_init__(self) -> None:
        if not isinstance(self.cashflow, HistoricalOvernightCashflow):
            raise TypeError("HistoricalOvernightCashflow required")
        if not isinstance(self.context, QuantLibCouponContext):
            raise TypeError("QuantLibCouponContext required")


def _context_payload(context: QuantLibCouponContext) -> dict:
    return {
        "asof": context.asof.isoformat(),
        "history": {day.isoformat(): rate for day, rate in context.historical_fixings},
        "forward_rate": context.forward_flat_rate,
        "discount_rate": context.discount_flat_rate,
        "forward_curve": _curve_payload(context.forward_curve) if context.forward_curve else None,
        "discount_curve": _curve_payload(context.discount_curve) if context.discount_curve else None,
        "today_fixing": context.today_fixing,
        "include_settled": context.include_settled_payment,
        "use_at_par_coupons_curves": context.use_at_par_coupons_curves,
        "use_at_par_coupons_trades": context.use_at_par_coupons_trades,
        "calendar_identity": list(context.calendar_identity),
        "calendar_adjustments": [[name, list(holidays), list(business)]
                                 for name, holidays, business in context.calendar_adjustments],
    }


def _cashflow_payload(cashflow) -> dict:
    return {field.name: value.isoformat() if isinstance(value := getattr(cashflow, field.name), date)
            else asdict(value) if isinstance(value, IndexOverrideSpec) else value
            for field in fields(cashflow)}


def _isolated_worker(mode: str, payload: dict, label: str, expected: int) -> tuple[dict, ...]:
    env = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    try:
        process = subprocess.run(
            [sys.executable, "-m", "ingot.cashflows.ql_evaluation_worker", mode],
            input=json.dumps(payload), text=True, capture_output=True,
            env=env, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"QuantLib {label} worker could not complete") from exc
    if process.returncode:
        raise ValueError(process.stderr.strip() or f"QuantLib {label} evaluation failed")
    try:
        response = json.loads(process.stdout)
        values = response["values"]
        warnings = response.get("warnings", ())
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"QuantLib {label} worker returned an invalid response") from exc
    if not isinstance(values, list) or len(values) != expected or any(not isinstance(row, dict) for row in values):
        raise ValueError(f"QuantLib {label} worker returned an incomplete batch")
    if not isinstance(warnings, (list, tuple)) or any(not isinstance(row, str) for row in warnings):
        raise ValueError(f"QuantLib {label} worker returned invalid diagnostics")
    for warning in warnings:
        _LOG.warning("QuantLib %s worker: %s", label, warning)
    return tuple(values)


def _groups(requests: Sequence, key):
    groups: dict[object, list[tuple[int, object]]] = {}
    for position, request in enumerate(requests):
        groups.setdefault(key(request), []).append((position, request))
    return groups


def _ibor_value(row: dict) -> QLCashflowValue:
    return QLCashflowValue(
        date.fromisoformat(row["fixing_date"]), row["fixing"], row["index_fixing"],
        row["coupon_rate"], row["amount"], row["accrued_amount"], row["npv"],
        row["swap_engine_npv"], row["accrual_fraction"], row["discount_factor"],
    )


def _overnight_value(row: dict) -> QLOvernightValue:
    return QLOvernightValue(
        row["amount"], row["accrued_amount"], row["quantlib_accrued_amount"], row["npv"],
        tuple(date.fromisoformat(day) for day in row["fixing_dates"]),
        tuple(row["index_fixings"]), date.fromisoformat(row["fixing_date"]),
        row["fixing_value"], row["coupon_rate"], row["accrual_fraction"],
        row["discount_factor"],
    )


def evaluate_historical_ibor_batch(
    requests: Sequence[HistoricalIborEvaluationRequest],
) -> tuple[QLCashflowValue, ...]:
    """Value compatible IBOR coupons together, returning values in input order."""
    rows = tuple(requests)
    if any(not isinstance(row, HistoricalIborEvaluationRequest) for row in rows):
        raise TypeError("historical IBOR evaluation requests are required")
    output: list[QLCashflowValue | None] = [None] * len(rows)
    groups = _groups(rows, lambda row: (row.cashflow.index_name, row.cashflow.index_override, row.context))
    for entries in groups.values():
        context = entries[0][1].context
        payload = _context_payload(context)
        payload["cashflows"] = [_cashflow_payload(row.cashflow) for _, row in entries]
        values = _isolated_worker("--worker", payload, "IBOR", len(entries))
        for (position, _), value in zip(entries, values):
            output[position] = _ibor_value(value)
    if any(value is None for value in output):
        raise ValueError("QuantLib IBOR batch did not resolve every input position")
    return tuple(output)  # type: ignore[arg-type]


def evaluate_historical_overnight_batch(
    requests: Sequence[HistoricalOvernightEvaluationRequest],
) -> tuple[QLOvernightValue, ...]:
    """Value compatible overnight coupons together, preserving input order."""
    rows = tuple(requests)
    if any(not isinstance(row, HistoricalOvernightEvaluationRequest) for row in rows):
        raise TypeError("historical overnight evaluation requests are required")
    output: list[QLOvernightValue | None] = [None] * len(rows)
    for entries in _groups(rows, lambda row: (
            row.context, row.cashflow.index_name, row.cashflow.fixing_days, row.cashflow.index_override)).values():
        context = entries[0][1].context
        payload = _context_payload(context)
        payload["cashflows"] = [_cashflow_payload(row.cashflow) for _, row in entries]
        values = _isolated_worker("--overnight-worker", payload, "overnight", len(entries))
        for (position, _), value in zip(entries, values):
            output[position] = _overnight_value(value)
    if any(value is None for value in output):
        raise ValueError("QuantLib overnight batch did not resolve every input position")
    return tuple(output)  # type: ignore[arg-type]


def _context(
    *, asof: date, historical_fixings, forward_flat_rate: float | None,
    discount_flat_rate: float | None, today_fixing: str,
    include_settled_payment: bool, forward_curve: DatedDiscountCurveInput | None,
    discount_curve: DatedDiscountCurveInput | None,
    use_at_par_coupons_curves: bool, use_at_par_coupons_trades: bool,
    calendar_identity: tuple[str, ...],
) -> QuantLibCouponContext:
    return QuantLibCouponContext(
        asof, historical_fixings, forward_flat_rate, discount_flat_rate,
        today_fixing, include_settled_payment, forward_curve, discount_curve,
        use_at_par_coupons_curves, use_at_par_coupons_trades, calendar_identity,
    )


def evaluate_historical_ibor(
    cashflow: HistoricalIborCashflow, *, asof: date,
    historical_fixings: Mapping[date, float],
    forward_flat_rate: float | None, discount_flat_rate: float | None,
    today_fixing: str, include_settled_payment: bool = False,
    forward_curve: DatedDiscountCurveInput | None = None,
    discount_curve: DatedDiscountCurveInput | None = None,
    use_at_par_coupons_curves: bool,
    use_at_par_coupons_trades: bool,
    calendar_identity: tuple[str, ...],
) -> QLCashflowValue:
    context = _context(
        asof=asof, historical_fixings=historical_fixings,
        forward_flat_rate=forward_flat_rate, discount_flat_rate=discount_flat_rate,
        today_fixing=today_fixing, include_settled_payment=include_settled_payment,
        forward_curve=forward_curve, discount_curve=discount_curve,
        use_at_par_coupons_curves=use_at_par_coupons_curves,
        use_at_par_coupons_trades=use_at_par_coupons_trades,
        calendar_identity=calendar_identity,
    )
    return evaluate_historical_ibor_batch((HistoricalIborEvaluationRequest(cashflow, context),))[0]


def evaluate_historical_overnight(
    cashflow: HistoricalOvernightCashflow, *, asof: date,
    historical_fixings: Mapping[date, float], forward_flat_rate: float | None,
    discount_flat_rate: float | None, today_fixing: str,
    include_settled_payment: bool = False,
    forward_curve: DatedDiscountCurveInput | None = None,
    discount_curve: DatedDiscountCurveInput | None = None,
    use_at_par_coupons_curves: bool,
    use_at_par_coupons_trades: bool,
    calendar_identity: tuple[str, ...],
) -> QLOvernightValue:
    context = _context(
        asof=asof, historical_fixings=historical_fixings,
        forward_flat_rate=forward_flat_rate, discount_flat_rate=discount_flat_rate,
        today_fixing=today_fixing, include_settled_payment=include_settled_payment,
        forward_curve=forward_curve, discount_curve=discount_curve,
        use_at_par_coupons_curves=use_at_par_coupons_curves,
        use_at_par_coupons_trades=use_at_par_coupons_trades,
        calendar_identity=calendar_identity,
    )
    return evaluate_historical_overnight_batch((HistoricalOvernightEvaluationRequest(cashflow, context),))[0]
