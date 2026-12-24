"""Isolated QuantLib workers for compatible historical coupon batches."""
from __future__ import annotations

from datetime import date
import json
import sys


def _date(value: str):
    day = date.fromisoformat(value)
    import QuantLib as ql
    return ql.Date(day.day, day.month, day.year)


def _worker_curve(spec: dict):
    import QuantLib as ql
    dc = ql.Actual360() if spec["day_count"] in ("A360", "Actual/360") else ql.Actual365Fixed()
    curve = ql.DiscountCurve([_date(day) for day, _ in spec["knots"]],
                             [df for _, df in spec["knots"]], dc,
                             ql.NullCalendar(), ql.LogLinear())
    if spec["extrapolation"]:
        curve.enableExtrapolation()
    return ql.YieldTermStructureHandle(curve)


def _curves(data: dict, asof):
    import QuantLib as ql
    forward = (_worker_curve(data["forward_curve"]) if data["forward_curve"] else
               ql.YieldTermStructureHandle(ql.FlatForward(
                   asof, data["forward_rate"], ql.Actual365Fixed())))
    discount = (_worker_curve(data["discount_curve"]) if data["discount_curve"] else
                ql.YieldTermStructureHandle(ql.FlatForward(
                    asof, data["discount_rate"], ql.Actual365Fixed())))
    return forward, discount


def _validated_context(data: dict):
    import QuantLib as ql
    asof = _date(data["asof"])
    ql.Settings.instance().evaluationDate = asof
    if type(data["use_at_par_coupons_curves"]) is not bool:
        raise ValueError("curve coupon mode must be an explicit boolean")
    if type(data["use_at_par_coupons_trades"]) is not bool:
        raise ValueError("trade coupon mode must be an explicit boolean")
    if not isinstance(data["calendar_identity"], list) or not data["calendar_identity"]:
        raise ValueError("calendar identity is required")
    if data["use_at_par_coupons_trades"]:
        ql.IborCoupon.createAtParCoupons()
    else:
        ql.IborCoupon.createIndexedCoupons()
    forward, discount = _curves(data, asof)
    return asof, forward, discount


def _ibor_index(name: str, forwarding, declaration):
    from ingot.conventions.indices import IndexOverrideSpec, make_index, resolve_index
    override = IndexOverrideSpec(**declaration) if declaration is not None else None
    if resolve_index(name, override=override).overnight:
        raise ValueError(f"{name} is not a term IBOR index")
    return make_index(name, forwarding_curve=forwarding, override=override)


def _coupon_day_counter(name: str):
    import QuantLib as ql
    if name == "Actual/360":
        return ql.Actual360()
    if name == "Actual/365 (Fixed)":
        return ql.Actual365Fixed()
    if name == "Actual/Actual (ISDA)":
        return ql.ActualActual(ql.ActualActual.ISDA)
    raise ValueError(f"unsupported coupon day counter {name!r}")


def _overnight_index(name: str, forwarding, fixing_days: int | None, declaration):
    import QuantLib as ql
    from ingot.conventions.indices import IndexOverrideSpec, make_overnight_index
    override = IndexOverrideSpec(**declaration) if declaration is not None else None
    index = make_overnight_index(name, forwarding_curve=forwarding, override=override)
    if fixing_days is None or fixing_days == index.fixingDays():
        return index
    # ORE applies a leg's FixingDays to its coupon schedule. The QuantLib
    # OvernightIndexedCoupon obtains that lag from the index itself.
    return ql.OvernightIndex(
        (f"{index.familyName()}/coupon-lag-{fixing_days}" if override is not None else name),
        fixing_days, index.currency(), index.fixingCalendar(),
        index.dayCounter(), forwarding,
    )


def _ibor_worker() -> None:
    data = json.load(sys.stdin)
    from ingot.conventions.calendar_adjustments import applied_calendar_adjustments
    adjustments = tuple((name, tuple(holidays), tuple(business))
                        for name, holidays, business in data.get("calendar_adjustments", []))
    with applied_calendar_adjustments(adjustments):
        _ibor_worker_data(data)


def _ibor_worker_data(data: dict) -> None:
    import QuantLib as ql
    asof, forwarding, discount = _validated_context(data)
    specs = data["cashflows"]
    if not specs or any((row["index_name"], row.get("index_override")) !=
                        (specs[0]["index_name"], specs[0].get("index_override")) for row in specs):
        raise ValueError("an IBOR batch must contain one named index")
    index = _ibor_index(specs[0]["index_name"], forwarding, specs[0].get("index_override"))
    source_history = data["history"]
    history = {}
    skipped_invalid = []
    for day, rate in source_history.items():
        fixing = _date(day)
        if fixing > asof or (fixing == asof and data["today_fixing"] == "projected"):
            raise ValueError("historical fixing is beyond published fixing boundary")
        if not index.isValidFixingDate(fixing):
            skipped_invalid.append(
                f"Skipping calendar-invalid selected fixing for {index.name()} on {fixing.ISO()}")
            continue
        index.addFixing(fixing, rate)
        history[day] = rate

    values = []
    for spec in specs:
        start, end, payment = (_date(spec[key]) for key in
                               ("accrual_start", "accrual_end", "payment_date"))
        fixing_days = (index.fixingDays() if spec["fixing_days"] is None
                       else spec["fixing_days"])
        fixing = (index.fixingDate(start) if fixing_days == index.fixingDays()
                  else index.fixingCalendar().advance(start, -fixing_days, ql.Days))
        fixing_iso = fixing.ISO()
        require_history = fixing < asof or (
            fixing == asof and data["today_fixing"] == "historical")
        if require_history and fixing_iso not in history:
            raise ValueError(f"missing required historical fixing {spec['index_name']} {fixing_iso}")
        day_count = _coupon_day_counter(spec["day_count"])
        ref_start = _date(spec["reference_period_start"]) if spec["reference_period_start"] else ql.Date()
        ref_end = _date(spec["reference_period_end"]) if spec["reference_period_end"] else ql.Date()
        ex_coupon = _date(spec["ex_coupon_date"]) if spec["ex_coupon_date"] else ql.Date()
        coupon = ql.IborCoupon(payment, spec["nominal"], start, end, fixing_days,
                              index, spec["gearing"], spec["spread"], ref_start,
                              ref_end, day_count, False, ex_coupon)
        if coupon.fixingDate() != fixing:
            raise ValueError("source fixing-day resolution disagrees with QuantLib coupon")
        leg = ql.Leg([coupon])
        ql.setCouponPricer(leg, ql.BlackIborCouponPricer())
        amount = float(coupon.amount())
        accrued = float(coupon.accruedAmount(asof))
        npv = float(ql.CashFlows.npv(
            leg, discount, data["include_settled"], asof, asof))
        swap = ql.Swap(ql.Leg(), leg)
        swap.setPricingEngine(ql.DiscountingSwapEngine(
            discount, data["include_settled"], asof, asof))
        values.append({
            "fixing_date": fixing_iso,
            "fixing": float(coupon.indexFixing()),
            "index_fixing": float(index.fixing(fixing)),
            "coupon_rate": float(coupon.rate()),
            "amount": amount,
            "accrued_amount": accrued,
            "npv": npv,
            "swap_engine_npv": float(swap.NPV()),
            "accrual_fraction": float(coupon.accrualPeriod()),
            "discount_factor": (float(discount.discount(payment))
                                if payment >= asof and
                                (payment > asof or data["include_settled"]) else None),
        })
    print(json.dumps({"values": values, "warnings": skipped_invalid}))


def _overnight_worker() -> None:
    data = json.load(sys.stdin)
    from ingot.conventions.calendar_adjustments import applied_calendar_adjustments
    adjustments = tuple((name, tuple(holidays), tuple(business))
                        for name, holidays, business in data.get("calendar_adjustments", []))
    with applied_calendar_adjustments(adjustments):
        _overnight_worker_data(data)


def _overnight_worker_data(data: dict) -> None:
    import QuantLib as ql
    asof, forwarding, discount = _validated_context(data)
    specs = data["cashflows"]
    if not specs:
        raise ValueError("an overnight batch must contain at least one coupon")
    if any((row["index_name"], row.get("index_override")) !=
           (specs[0]["index_name"], specs[0].get("index_override")) for row in specs):
        raise ValueError("an overnight batch must contain one configured index")
    rows = []
    indexes = {}
    required: set[str] = set()
    for spec in specs:
        key = (spec["index_name"], spec["fixing_days"])
        if key not in indexes:
            indexes[key] = _overnight_index(spec["index_name"], forwarding, spec["fixing_days"], spec.get("index_override"))
        index = indexes[key]
        start, end, payment = (_date(spec[key]) for key in
                               ("accrual_start", "accrual_end", "payment_date"))
        day_count = _coupon_day_counter(spec["day_count"])
        coupon = ql.OvernightIndexedCoupon(
            payment, spec["nominal"], start, end, index, 1.0, spec["spread"],
            dayCounter=day_count)
        dates = tuple(coupon.fixingDates())
        required.update(day.ISO() for day in dates if day < asof or (
            day == asof and data["today_fixing"] == "historical"))
        rows.append((spec, day_count, coupon, dates, index))

    history = data["history"]
    missing = required - history.keys()
    if missing:
        raise ValueError(f"missing required historical overnight fixing {min(missing)}")
    for day, rate in history.items():
        fixing = _date(day)
        if fixing > asof or (fixing == asof and data["today_fixing"] == "projected"):
            raise ValueError("historical overnight fixing is beyond published boundary")
        for index in indexes.values():
            index.addFixing(fixing, rate)

    values = []
    for spec, day_count, coupon, dates, index in rows:
        start = _date(spec["accrual_start"])
        payment = _date(spec["payment_date"])
        amount = float(coupon.amount())
        ql_accrued = float(coupon.accruedAmount(asof))
        # Pinned ORE QuantExt::OvernightIndexedCoupon inherits FloatingRateCoupon
        # accruedAmount, which applies the full coupon rate to elapsed accrual.
        accrued = (float(coupon.nominal() * coupon.rate() *
                         day_count.yearFraction(start, min(asof, _date(spec["accrual_end"]))))
                   if start < asof <= payment else 0.0)
        npv = float(ql.CashFlows.npv(
            ql.Leg([coupon]), discount, data["include_settled"], asof, asof))
        values.append({
            "amount": amount,
            "accrued_amount": accrued,
            "quantlib_accrued_amount": ql_accrued,
            "npv": npv,
            "fixing_dates": [day.ISO() for day in dates],
            "index_fixings": list(map(float, coupon.indexFixings())),
            "fixing_date": coupon.fixingDate().ISO(),
            "fixing_value": float(coupon.rate() - spec["spread"]),
            "coupon_rate": float(coupon.rate()),
            "accrual_fraction": float(coupon.accrualPeriod()),
            "discount_factor": (float(discount.discount(payment)) if payment >= asof and
                                (payment > asof or data["include_settled"]) else None),
        })
    print(json.dumps({"values": values}))


if __name__ == "__main__":
    from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

    workers = {("--worker",): _ibor_worker, ("--overnight-worker",): _overnight_worker}
    worker = workers.get(tuple(sys.argv[1:]))
    if worker is None:
        raise SystemExit("expected --worker or --overnight-worker")
    try:
        with _isolated_cli_calendar_worker():
            worker()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
