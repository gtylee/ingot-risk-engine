"""Scoped QuantLib coupon construction policy for bounded repricing."""
from contextlib import contextmanager


@contextmanager
def coupon_mode(use_at_par: bool):
    if not isinstance(use_at_par, bool):
        raise ValueError("use_at_par must be an explicit boolean")
    import QuantLib as ql
    old = ql.IborCoupon.usingAtParCoupons()
    try:
        if use_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
        yield
    finally:
        if old:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
