"""Shared source-compatible term-volatility helper instruments."""
from __future__ import annotations
import QuantLib as ql
from QuantLib.QuantLib import _MakeCapFloor


def _native_helper(index: ql.IborIndex, tenor: ql.Period, strike: float,
                   asof: ql.Date, calendar: ql.Calendar,
                   helper_type: int = ql.CapFloor.Cap) -> ql.CapFloor:
    """Build ORE CapFloorHelper's effective-date/first-caplet-excluded instrument."""
    maker = _MakeCapFloor(helper_type, tenor, index, strike)
    # MakeCapFloor's zero forward start is the index value date (spot), not
    # the valuation date. ORE excludes the first caplet from that spot date.
    maker.withEffectiveDate(index.valueDate(asof), True)
    maker.withCalendar(calendar)
    maker.withEndOfMonth(False)
    return maker.makeCapFloor()
