"""Scope the process-global QuantLib state for one explicit curve build."""
from contextlib import contextmanager
from datetime import date, datetime

import QuantLib as ql


@contextmanager
def source_curve_ql_state(asof: date, *, at_par_coupons: bool = True):
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("source curve as-of must be a calendar date")
    if type(at_par_coupons) is not bool:
        raise ValueError("source curve coupon policy must be an explicit boolean")
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_coupon_policy = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date.from_date(asof)
        (ql.IborCoupon.createAtParCoupons if at_par_coupons else ql.IborCoupon.createIndexedCoupons)()
        yield
    finally:
        try:
            (ql.IborCoupon.createAtParCoupons if previous_coupon_policy else ql.IborCoupon.createIndexedCoupons)()
        finally:
            settings.evaluationDate = previous_date
