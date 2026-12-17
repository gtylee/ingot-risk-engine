"""QuantLib-compatible weekly BMA coupon report coordinates."""
from __future__ import annotations

from datetime import date
import QuantLib as ql


def bma_coupon_last_fixing(index: ql.BMAIndex, start: ql.Date, end: ql.Date) -> date:
    """Return the last fixing used by the weighted weekly BMA coupon.

    The last schedule date is the terminal price boundary, not a fixing used
    by this coupon. Some QuantLib bindings throw for the generic fixingDate.
    """
    fixing = index.fixingCalendar().advance(start, -index.fixingDays(), ql.Days, ql.Preceding)
    while not index.isValidFixingDate(fixing) or index.valueDate(fixing) > start:
        fixing -= 1
    dates = tuple(index.fixingSchedule(fixing, end))
    if len(dates) < 2:
        raise ValueError("BMA coupon has no source fixing schedule")
    return dates[-2].to_date()
