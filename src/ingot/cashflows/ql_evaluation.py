"""Isolated QuantLib evaluation of one standard historical IBOR cashflow."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime
from math import isfinite
from pathlib import Path
import json
import os
import subprocess
import sys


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

    def __post_init__(self) -> None:
        if self.index_name not in ("EUR-EURIBOR-3M", "EUR-EURIBOR-6M",
                                   "GBP-LIBOR-3M", "USD-LIBOR-3M"):
            raise ValueError("unsupported named IBOR index")
        for name in ("accrual_start", "accrual_end", "payment_date"):
            _date(getattr(self, name), name)
        if not self.accrual_start < self.accrual_end <= self.payment_date:
            raise ValueError("invalid accrual/payment dates")
        for name in ("nominal", "gearing", "spread"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.nominal < 0:
            raise ValueError("nominal must be nonnegative")
        if self.day_count not in ("Actual/360", "Actual/365 (Fixed)"):
            raise ValueError("unsupported explicit coupon day count")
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

    def __post_init__(self) -> None:
        for name in ("accrual_start", "accrual_end", "payment_date"):
            _date(getattr(self, name), name)
        if not self.accrual_start < self.accrual_end <= self.payment_date:
            raise ValueError("invalid overnight accrual/payment dates")
        if _finite(self.nominal, "nominal") < 0:
            raise ValueError("nominal must be nonnegative")
        _finite(self.spread, "spread")
        if self.day_count not in ("Actual/360", "Actual/365 (Fixed)"):
            raise ValueError("unsupported overnight coupon day count")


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


def _worker_curve(spec: dict):
    import QuantLib as ql
    def qd(value):
        day = date.fromisoformat(value)
        return ql.Date(day.day, day.month, day.year)
    dc = ql.Actual360() if spec["day_count"] in ("A360", "Actual/360") else ql.Actual365Fixed()
    curve = ql.DiscountCurve([qd(day) for day, _ in spec["knots"]],
                             [df for _, df in spec["knots"]], dc,
                             ql.NullCalendar(), ql.LogLinear())
    if spec["extrapolation"]:
        curve.enableExtrapolation()
    return ql.YieldTermStructureHandle(curve)


def evaluate_historical_eonia(
    cashflow: HistoricalOvernightCashflow, *, asof: date,
    historical_fixings: dict[date, float], forward_flat_rate: float | None,
    discount_flat_rate: float | None, today_fixing: str,
    include_settled_payment: bool = False,
    forward_curve: DatedDiscountCurveInput | None = None,
    discount_curve: DatedDiscountCurveInput | None = None,
) -> QLOvernightValue:
    """Price a compounded EONIA coupon in an isolated QuantLib process."""
    if not isinstance(cashflow, HistoricalOvernightCashflow):
        raise ValueError("HistoricalOvernightCashflow required")
    _date(asof, "asof")
    if today_fixing not in ("historical", "projected"):
        raise ValueError("today_fixing must be historical or projected")
    if (forward_flat_rate is None) == (forward_curve is None) or \
       (discount_flat_rate is None) == (discount_curve is None):
        raise ValueError("exactly one flat rate or dated view is required for each curve")
    for curve in (forward_curve, discount_curve):
        if curve is not None and curve.reference_date != asof:
            raise ValueError("dated curve reference date must equal valuation date")
    history = {_date(day, "fixing date").isoformat(): _finite(rate, "fixing")
               for day, rate in historical_fixings.items()}
    payload = {"cashflow": {field.name: value.isoformat() if isinstance(value := getattr(cashflow, field.name), date)
                            else value for field in fields(cashflow)},
               "asof": asof.isoformat(), "history": history,
               "forward_rate": None if forward_flat_rate is None else _finite(forward_flat_rate, "forward rate"),
               "discount_rate": None if discount_flat_rate is None else _finite(discount_flat_rate, "discount rate"),
               "forward_curve": _curve_payload(forward_curve) if forward_curve else None,
               "discount_curve": _curve_payload(discount_curve) if discount_curve else None,
               "today_fixing": today_fixing, "include_settled": include_settled_payment}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.run([sys.executable, "-m", "ingot.cashflows.ql_evaluation", "--overnight-worker"],
                             input=json.dumps(payload), text=True, capture_output=True,
                             env=env, timeout=30, check=False)
    if process.returncode:
        raise ValueError(process.stderr.strip() or "QuantLib overnight evaluation failed")
    result = json.loads(process.stdout)
    return QLOvernightValue(result["amount"], result["accrued_amount"],
                            result["quantlib_accrued_amount"], result["npv"],
                            tuple(date.fromisoformat(day) for day in result["fixing_dates"]),
                            tuple(result["index_fixings"]),
                            date.fromisoformat(result["fixing_date"]), result["fixing_value"],
                            result["coupon_rate"],
                            result["accrual_fraction"], result["discount_factor"])


def evaluate_historical_ibor(
    cashflow: HistoricalIborCashflow, *, asof: date,
    historical_fixings: dict[date, float],
    forward_flat_rate: float | None, discount_flat_rate: float | None,
    today_fixing: str, include_settled_payment: bool = False,
    forward_curve: DatedDiscountCurveInput | None = None,
    discount_curve: DatedDiscountCurveInput | None = None,
) -> QLCashflowValue:
    """Price in a new process; QuantLib global state never enters the caller."""
    if not isinstance(cashflow, HistoricalIborCashflow):
        raise ValueError("HistoricalIborCashflow required")
    _date(asof, "asof")
    if today_fixing not in ("historical", "projected"):
        raise ValueError("today_fixing must be historical or projected")
    if (forward_flat_rate is None) == (forward_curve is None) or \
       (discount_flat_rate is None) == (discount_curve is None):
        raise ValueError("exactly one flat rate or dated view is required for each curve")
    for curve in (forward_curve, discount_curve):
        if curve is not None and curve.reference_date != asof:
            raise ValueError("dated curve reference date must equal valuation date")
    if not isinstance(include_settled_payment, bool):
        raise ValueError("include_settled_payment must be bool")
    history = {}
    for day, rate in historical_fixings.items():
        history[_date(day, "fixing date").isoformat()] = _finite(rate, "historical fixing")
    payload = {
        "cashflow": {field.name: value.isoformat() if isinstance(value := getattr(cashflow, field.name), date)
                     else value for field in fields(cashflow)},
        "asof": asof.isoformat(), "history": history,
        "forward_rate": None if forward_flat_rate is None else _finite(forward_flat_rate, "forward rate"),
        "discount_rate": None if discount_flat_rate is None else _finite(discount_flat_rate, "discount rate"),
        "forward_curve": _curve_payload(forward_curve) if forward_curve else None,
        "discount_curve": _curve_payload(discount_curve) if discount_curve else None,
        "today_fixing": today_fixing, "include_settled": include_settled_payment,
    }
    env = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", "ingot.cashflows.ql_evaluation", "--worker"],
                            input=json.dumps(payload), text=True, capture_output=True,
                            env=env, timeout=30, check=False)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "QuantLib cashflow evaluation failed")
    value = json.loads(result.stdout)
    return QLCashflowValue(date.fromisoformat(value["fixing_date"]), value["fixing"],
                           value["index_fixing"], value["coupon_rate"],
                           value["amount"], value["accrued_amount"],
                           value["npv"], value["swap_engine_npv"],
                           value["accrual_fraction"], value["discount_factor"])


def _worker() -> None:
    import QuantLib as ql

    data = json.load(sys.stdin)
    spec = data["cashflow"]
    def qd(value):
        day = date.fromisoformat(value)
        return ql.Date(day.day, day.month, day.year)
    asof = qd(data["asof"])
    ql.Settings.instance().evaluationDate = asof
    dc = {"Actual/360": ql.Actual360, "Actual/365 (Fixed)": ql.Actual365Fixed}[spec["day_count"]]()
    forward = (_worker_curve(data["forward_curve"]) if data["forward_curve"] else
               ql.YieldTermStructureHandle(ql.FlatForward(asof, data["forward_rate"], ql.Actual365Fixed())))
    discount = (_worker_curve(data["discount_curve"]) if data["discount_curve"] else
                ql.YieldTermStructureHandle(ql.FlatForward(asof, data["discount_rate"], ql.Actual365Fixed())))
    index = {
        "EUR-EURIBOR-3M": lambda: ql.Euribor3M(forward),
        "EUR-EURIBOR-6M": lambda: ql.Euribor6M(forward),
        "GBP-LIBOR-3M": lambda: ql.GBPLibor(ql.Period(3, ql.Months), forward),
        "USD-LIBOR-3M": lambda: ql.USDLibor(ql.Period(3, ql.Months), forward),
    }[spec["index_name"]]()
    start, end, payment = (qd(spec[key]) for key in
                           ("accrual_start", "accrual_end", "payment_date"))
    fixing = index.fixingDate(start)
    fixing_iso = fixing.ISO()
    require_history = fixing < asof or (fixing == asof and data["today_fixing"] == "historical")
    if require_history and fixing_iso not in data["history"]:
        raise ValueError(f"missing required historical fixing {spec['index_name']} {fixing_iso}")
    if not require_history and fixing_iso in data["history"]:
        raise ValueError("projected fixing date also supplied in history")
    for day, rate in data["history"].items():
        if qd(day) > asof or (qd(day) == asof and data["today_fixing"] == "projected"):
            raise ValueError("historical fixing is beyond published fixing boundary")
        index.addFixing(qd(day), rate)
    ref_start = qd(spec["reference_period_start"]) if spec["reference_period_start"] else ql.Date()
    ref_end = qd(spec["reference_period_end"]) if spec["reference_period_end"] else ql.Date()
    ex_coupon = qd(spec["ex_coupon_date"]) if spec["ex_coupon_date"] else ql.Date()
    coupon = ql.IborCoupon(payment, spec["nominal"], start, end, index.fixingDays(),
                          index, spec["gearing"], spec["spread"], ref_start, ref_end,
                          dc, False, ex_coupon)
    ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
    amount = float(coupon.amount())
    accrued = float(coupon.accruedAmount(asof))
    leg = ql.Leg([coupon])
    npv = float(ql.CashFlows.npv(leg, discount, data["include_settled"], asof, asof))
    swap = ql.Swap(ql.Leg(), leg)
    swap.setPricingEngine(ql.DiscountingSwapEngine(discount, data["include_settled"], asof, asof))
    engine_npv = float(swap.NPV())
    output = {"fixing_date": fixing_iso, "fixing": float(coupon.indexFixing()),
              "index_fixing": float(index.fixing(fixing)),
              "coupon_rate": float(coupon.rate()),
              "amount": amount, "accrued_amount": accrued,
              "npv": npv, "swap_engine_npv": engine_npv,
              "accrual_fraction": float(coupon.accrualPeriod()),
              "discount_factor": (float(discount.discount(payment)) if payment >= asof and
                                  (payment > asof or data["include_settled"]) else None)}
    print(json.dumps(output))


def _overnight_worker() -> None:
    import QuantLib as ql

    data = json.load(sys.stdin)
    spec = data["cashflow"]
    def qd(value):
        day = date.fromisoformat(value)
        return ql.Date(day.day, day.month, day.year)
    asof = qd(data["asof"])
    ql.Settings.instance().evaluationDate = asof
    forwarding = (_worker_curve(data["forward_curve"]) if data["forward_curve"] else
                  ql.YieldTermStructureHandle(ql.FlatForward(asof, data["forward_rate"], ql.Actual360())))
    discount = (_worker_curve(data["discount_curve"]) if data["discount_curve"] else
                ql.YieldTermStructureHandle(ql.FlatForward(asof, data["discount_rate"], ql.Actual365Fixed())))
    index = ql.Eonia(forwarding)
    start, end, payment = (qd(spec[key]) for key in
                           ("accrual_start", "accrual_end", "payment_date"))
    coupon_dc = (ql.Actual360() if spec["day_count"] == "Actual/360" else ql.Actual365Fixed())
    coupon = ql.OvernightIndexedCoupon(payment, spec["nominal"], start, end,
                                        index, 1.0, spec["spread"], dayCounter=coupon_dc)
    dates = tuple(coupon.fixingDates())
    required = {day.ISO() for day in dates if day < asof or
                (day == asof and data["today_fixing"] == "historical")}
    missing = required - data["history"].keys()
    if missing:
        raise ValueError(f"missing required historical EONIA fixing {min(missing)}")
    for day, rate in data["history"].items():
        if qd(day) > asof or (qd(day) == asof and data["today_fixing"] == "projected"):
            raise ValueError("historical EONIA fixing is beyond published boundary")
        index.addFixing(qd(day), rate)
    amount = float(coupon.amount())
    ql_accrued = float(coupon.accruedAmount(asof))
    # Pinned ORE QuantExt::OvernightIndexedCoupon inherits FloatingRateCoupon
    # accruedAmount, which applies the full coupon rate to elapsed accrual.
    # QL's native overnight coupon instead compounds the observed subperiod.
    accrued = (float(coupon.nominal() * coupon.rate() *
                     coupon_dc.yearFraction(start, min(asof, end)))
               if start < asof <= payment else 0.0)
    npv = float(ql.CashFlows.npv(ql.Leg([coupon]), discount, data["include_settled"], asof, asof))
    print(json.dumps({"amount": amount, "accrued_amount": accrued,
                      "quantlib_accrued_amount": ql_accrued, "npv": npv,
                      "fixing_dates": [day.ISO() for day in dates],
                      "index_fixings": list(map(float, coupon.indexFixings())),
                      "fixing_date": coupon.fixingDate().ISO(),
                      "fixing_value": float(coupon.rate() - spec["spread"]),
                      "coupon_rate": float(coupon.rate()),
                      "accrual_fraction": float(coupon.accrualPeriod()),
                      "discount_factor": (float(discount.discount(payment)) if payment >= asof and
                                          (payment > asof or data["include_settled"]) else None)}))


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
elif __name__ == "__main__" and sys.argv[1:] == ["--overnight-worker"]:
    _overnight_worker()
