"""Resolve bounded ORE exercise and coupon payment lags."""
from xml.etree import ElementTree as ET

import QuantLib as ql


def exercise_period_days(parent: ET.Element, name: str) -> int:
    raw = (parent.findtext(name) or "").strip()
    if not raw:
        return 0
    try:
        period = ql.Period(raw)
    except RuntimeError as exc:
        raise ValueError(f"unsupported ORE period {raw!r}") from exc
    if period.units() != ql.Days or period.length() < 0:
        raise ValueError(f"ORE {name} supports only nonnegative day periods")
    return period.length()


def payment_lag_days(leg: ET.Element) -> int:
    raw = (leg.findtext("PaymentLag") or "").strip().upper()
    if not raw:
        return 0
    if raw.isdecimal():
        return int(raw)
    try:
        period = ql.Period(raw)
    except RuntimeError as exc:
        raise ValueError(f"unsupported ORE payment lag {raw!r}") from exc
    if period.length() < 0:
        raise ValueError("ORE payment lag must be nonnegative")
    if period.units() == ql.Days:
        return period.length()
    if period.units() == ql.Weeks:
        return 7 * period.length()
    raise ValueError("ORE payment lag supports day and week periods")
