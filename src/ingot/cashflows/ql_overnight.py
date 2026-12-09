"""Isolated QuantLib 1.44 overnight coupon valuation for explicit forecasts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping


@dataclass(frozen=True)
class QlOvernightCouponSpec:
    index: str
    accrual_start: date
    accrual_end: date
    valuation_date: date
    notional: float
    forecast_zero_rate: float
    method: str = "compounded"
    gearing: float = 1.0
    spread: float = 0.0
    payer_sign: int = 1
    lookback_days: int = 0
    observation_shift: bool = False
    lockout_days: int = 0
    compound_spread_daily: bool = False
    payment_lag_business_days: int = 0
    today_fixing: str = "projected"
    rate_cutoff_days: int = 0
    telescopic_value_dates: bool = False
    # When supplied, these exact same-asof discount knots replace the flat
    # forecast. The index's native clock defines log-linear interpolation.
    forecast_discount_factors: tuple[tuple[date,float], ...] = ()

    def __post_init__(self):
        if self.index not in ("USD-SOFR", "GBP-SONIA", "EUR-ESTR"):
            raise ValueError("unsupported overnight index")
        if any(type(d) is not date for d in (self.accrual_start, self.accrual_end, self.valuation_date)):
            raise ValueError("coupon dates must be exact calendar dates")
        if self.accrual_end <= self.accrual_start:
            raise ValueError("accrual end must follow start")
        if self.method not in ("compounded", "averaged") or self.today_fixing not in ("historical", "projected"):
            raise ValueError("unsupported averaging or today-fixing policy")
        if (type(self.lookback_days) is not int or self.lookback_days < 0
                or type(self.lockout_days) is not int or self.lockout_days < 0
                or type(self.payment_lag_business_days) is not int or self.payment_lag_business_days < 0):
            raise ValueError("lookback, lockout and payment lag must be nonnegative integer days")
        if type(self.observation_shift) is not bool or type(self.compound_spread_daily) is not bool:
            raise ValueError("observation shift and spread compounding must be bool")
        if self.rate_cutoff_days or self.telescopic_value_dates:
            raise ValueError("ORE-specific cutoff and telescopic value dates are unsupported")
        if self.method == "averaged" and self.compound_spread_daily:
            raise ValueError("compounded spread is unsupported for averaged coupons")
        if (self.compound_spread_daily and self.spread != 0
                and self.accrual_start < self.valuation_date < self.accrual_end):
            raise ValueError("partial compounded-spread accrual is unsupported")
        if self.payer_sign not in (-1, 1):
            raise ValueError("payer sign must be +1 or -1")
        for name in ("notional", "forecast_zero_rate", "gearing", "spread"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.notional < 0:
            raise ValueError("notional must be nonnegative")
        knots=tuple(self.forecast_discount_factors)
        object.__setattr__(self,"forecast_discount_factors",knots)
        if knots and (len(knots)<2 or any(not isinstance(k,tuple) or len(k)!=2 for k in knots)
                or any(type(d) is not date or isinstance(df,bool) or not isinstance(df,(int,float))
                       or not isfinite(df) or df<=0 for d,df in knots)
                or knots[0]!=(self.valuation_date,1.)
                or any(a[0]>=b[0] for a,b in zip(knots,knots[1:]))):
            raise ValueError("forecast discount knots must be positive, ordered and anchored at as-of")


@dataclass(frozen=True)
class QlOvernightCouponValue:
    amount: float
    accrued_amount: float
    rate: float
    accrual_fraction: float
    payment_date: date
    fixing_dates: tuple[date, ...]
    value_dates: tuple[date, ...]
    index_fixings: tuple[float, ...]
    observed_fixings: tuple[date, ...]
    projected_fixings: tuple[date, ...]
    interest_dates: tuple[date, ...]
    accrual_weights: tuple[float, ...]


def value_ql_overnight_coupon(spec: QlOvernightCouponSpec,
                              historical_fixings: Mapping[date, float]) -> QlOvernightCouponValue:
    """Run the actual QuantLib coupon in a fresh process to isolate global state."""
    if not isinstance(spec, QlOvernightCouponSpec) or not isinstance(historical_fixings, Mapping):
        raise TypeError("typed coupon spec and historical fixing mapping are required")
    fixings = {}
    for d, rate in historical_fixings.items():
        if type(d) is not date or isinstance(rate, bool) or not isinstance(rate, (int, float)) or not isfinite(rate):
            raise ValueError("historical fixings must have exact dates and finite rates")
        fixings[d.isoformat()] = float(rate)
    payload = {key: (getattr(spec, key).isoformat() if key in ("accrual_start", "accrual_end", "valuation_date")
                     else getattr(spec, key)) for key in spec.__dataclass_fields__}
    payload["contractual_forecast_knots"]=[(day.isoformat(),df) for day,df in spec.forecast_discount_factors]
    del payload["forecast_discount_factors"]
    payload["historical_fixings"] = fixings
    module_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = module_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    completed = subprocess.run([sys.executable, "-m", "ingot.cashflows.ql_overnight", "--worker"],
                               input=json.dumps(payload), text=True, capture_output=True,
                               env=env, timeout=30, check=False)
    if completed.returncode:
        raise ValueError(f"QuantLib overnight valuation failed: {completed.stderr.strip()}")
    data = json.loads(completed.stdout)
    for key in ("payment_date",):
        data[key] = date.fromisoformat(data[key])
    for key in ("fixing_dates", "value_dates", "observed_fixings", "projected_fixings", "interest_dates"):
        data[key] = tuple(date.fromisoformat(d) for d in data[key])
    data["index_fixings"] = tuple(data["index_fixings"])
    data["accrual_weights"] = tuple(data["accrual_weights"])
    return QlOvernightCouponValue(**data)


def _worker(payload):
    import QuantLib as ql

    def qdate(value):
        d = date.fromisoformat(value)
        return ql.Date(d.day, d.month, d.year)

    def pdate(value):
        return date(value.year(), value.month(), value.dayOfMonth()).isoformat()

    asof = qdate(payload["valuation_date"])
    ql.Settings.instance().evaluationDate = asof
    index_type, basis = {"USD-SOFR": (ql.Sofr, ql.Actual360()),
                         "GBP-SONIA": (ql.Sonia, ql.Actual365Fixed()),
                         "EUR-ESTR": (ql.Estr, ql.Actual360())}[payload["index"]]
    knots=payload["contractual_forecast_knots"]
    forecast=(ql.DiscountCurve([qdate(d) for d,_ in knots],[df for _,df in knots],basis)
              if knots else ql.FlatForward(asof,payload["forecast_zero_rate"],basis))
    curve=ql.YieldTermStructureHandle(forecast)
    index = index_type(curve)
    schedule = ql.Schedule([qdate(payload["accrual_start"]), qdate(payload["accrual_end"])],
                           index.fixingCalendar(), ql.Unadjusted)
    leg = ql.OvernightLeg(
        [payload["notional"]], schedule, index, basis, ql.Following,
        gearings=[payload["gearing"]], spreads=[payload["spread"]],
        telescopicValueDates=False,
        averagingMethod=ql.RateAveraging.Compound if payload["method"] == "compounded" else ql.RateAveraging.Simple,
        paymentCalendar=index.fixingCalendar(), paymentLag=payload["payment_lag_business_days"],
        lookbackDays=payload["lookback_days"], lockoutDays=payload["lockout_days"],
        applyObservationShift=payload["observation_shift"],
        compoundSpreadDaily=payload["compound_spread_daily"],
    )
    coupon = ql.as_overnight_indexed_coupon(leg[0])
    fixing_dates = tuple(coupon.fixingDates())
    required = {pdate(d) for d in fixing_dates if d < asof or (
        d == asof and payload["today_fixing"] == "historical")}
    provided = payload["historical_fixings"]
    missing = required - provided.keys()
    if missing:
        raise ValueError(f"missing historical fixing on {sorted(missing)[0]}")
    for fixing in sorted(required):
        index.addFixing(qdate(fixing), provided[fixing])
    rates = tuple(coupon.indexFixings())
    observed = tuple(pdate(d) for d in fixing_dates if pdate(d) in required)
    projected = tuple(pdate(d) for d in fixing_dates if pdate(d) not in required)
    sign = payload["payer_sign"]
    amount, accrued, rate = coupon.amount(), coupon.accruedAmount(asof), coupon.rate()
    if payload["compound_spread_daily"] and payload["spread"]:
        # QL 1.44's coupon binding drops a nonzero spread in this mode. Keep
        # QL's resolved observation dates/rates and apply the declared product.
        factor = 1.0
        for fixing, tau in zip(rates, coupon.dt()):
            factor *= 1 + (fixing + payload["spread"]) * tau
        amount = payload["notional"] * payload["gearing"] * (factor - 1)
        # QL includes accrued interest on the payment date, then clears it on
        # later valuations. The payment date may move for lag or Following.
        accrued = amount if qdate(payload["accrual_end"]) <= asof <= coupon.date() else 0.0
        rate = amount / payload["notional"] / coupon.accrualPeriod() if payload["notional"] else 0.0
    return dict(amount=sign * amount, accrued_amount=sign * accrued,
                rate=rate, accrual_fraction=coupon.accrualPeriod(),
                payment_date=pdate(coupon.date()),
                fixing_dates=tuple(pdate(d) for d in fixing_dates),
                value_dates=tuple(pdate(d) for d in coupon.valueDates()),
                interest_dates=tuple(pdate(d) for d in coupon.interestDates()),
                accrual_weights=tuple(coupon.dt()),
                index_fixings=rates, observed_fixings=observed, projected_fixings=projected)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    try:
        print(json.dumps(_worker(json.load(sys.stdin))))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
