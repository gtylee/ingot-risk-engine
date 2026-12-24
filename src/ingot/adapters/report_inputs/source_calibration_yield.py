"""Sample verified raw-built yield curves using native calibration report conventions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _overnight_index, _term_index,
)
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.conventions.indices import make_index
from ingot.market_builders.helper_curve import HelperPillar
from ingot.reports.market_calibration import CalibrationHelper, YieldCalibration

_REPORT_PERIODS = tuple(ql.Period(token) for token in
                        ("1W", "2W", "3M", "6M", "9M", "1Y", "2Y", "3Y",
                         "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"))


@dataclass(frozen=True, slots=True)
class YieldReportSelection:
    """First native default-market mapping to a distinct yield object."""
    section: str
    market_key: str
    reference: str

    @property
    def currency(self) -> str:
        return self.reference.split("/")[1]

    @property
    def curve_id(self) -> str:
        return self.reference.split("/")[2]

    @property
    def index_name(self) -> str | None:
        return self.market_key if self.section == "IndexForwardingCurves" else None


def selected_yield_objects(
    role, *, required_references: frozenset[str] | None = None,
) -> tuple[YieldReportSelection, ...]:
    # MarketCalibrationReportBase loops default discount, yield and index maps
    # in key order and addYieldCurve deduplicates the underlying curve object.
    seen = set()
    selected = []
    for section in ("DiscountingCurves", "YieldCurves", "IndexForwardingCurves"):
        for key, reference in sorted(role.objects[section].values.items()):
            if required_references is not None and reference not in required_references:
                continue
            if reference in seen:
                continue
            parts = reference.split("/")
            if (len(parts) != 3 or parts[0] != "Yield" or len(parts[1]) != 3
                    or not parts[2]):
                raise ValueError(f"invalid calibration yield reference {reference!r}")
            seen.add(reference)
            selected.append(YieldReportSelection(section, key, reference))
    if not selected or len({s.curve_id for s in selected}) != len(selected):
        raise ValueError("default yield calibration identities are missing or ambiguous")
    return tuple(selected)


def _index(name: str, curve: ql.YieldTermStructure) -> ql.IborIndex:
    handle = ql.YieldTermStructureHandle(curve)
    try:
        return make_index(name, forwarding_curve=curve)
    except (ValueError, TypeError, RuntimeError):
        try:
            return _term_index(name, handle)
        except (ValueError, RuntimeError):
            return _overnight_index(name, handle)


def yield_calibration(
    selection: YieldReportSelection, curve: ql.YieldTermStructure,
    pillars: tuple[HelperPillar, ...], asof: date, *, no_helpers: bool,
) -> YieldCalibration:
    """ORE writes one row group for each actual helper pillar or its default tenors.

    Direct/composite curves must be explicitly confirmed helper-free. An
    unsuccessful bootstrap cannot be mistaken for a direct zero curve.
    """
    if not pillars and not no_helpers:
        raise ValueError("helper-bearing curve lacks calibrated quote evidence")
    if pillars and no_helpers:
        raise ValueError("helper-free curve cannot carry helper evidence")
    if curve.referenceDate() != ql.Date.from_date(asof):
        raise ValueError("curve report reference date differs from source as-of")
    ordered = tuple(sorted(pillars, key=lambda p: p.maturity))
    if any(not isfinite(p.quote) or not isfinite(p.implied_quote) or not isfinite(p.residual)
           or abs((p.implied_quote - p.quote) - p.residual) > 1e-10
           or abs(p.residual) > 1e-8 for p in ordered):
        raise ValueError("source helper quote residual is missing or invalid")
    if len({item.maturity for item in ordered}) != len(ordered):
        raise ValueError("calibration has ambiguous helper pillar dates")
    helpers = tuple(CalibrationHelper(
        p.quote_key, (p.maturity,), p.quote, p.quote - p.implied_quote,
    ) for p in ordered)
    qdates = (tuple(ql.Date.from_date(p.maturity) for p in ordered)
              if ordered else tuple(ql.Date.from_date(asof) + p for p in _REPORT_PERIODS))
    dates = tuple(d.to_date() for d in qdates)
    with source_curve_ql_state(asof, at_par_coupons=True):
        name = selection.index_name
        forwards = None
        if name:
            if name.upper().endswith("-SIFMA"):
                # QuantExt BMAIndexWrapper permits any business-day fixing,
                # forecasting from the following business day through the
                # underlying BMA maturity (at least one elapsed day).
                bma = ql.BMAIndex(ql.YieldTermStructureHandle(curve))
                if bma.currency().code() != selection.currency:
                    raise ValueError("source SIFMA index currency differs from QL BMA")
                calendar = bma.fixingCalendar()
                forward_values = []
                for pillar in qdates:
                    fixing = calendar.adjust(pillar, ql.Preceding)
                    start = calendar.advance(fixing, 1, ql.Days)
                    end = max(bma.maturityDate(start), start + 1)
                    forward_values.append(float(curve.forwardRate(
                        start, end, bma.dayCounter(), ql.Simple).rate()))
                forwards = tuple(forward_values)
            else:
                index = _index(name, curve)
                forwards = tuple(float(index.fixing(index.fixingCalendar().adjust(d, ql.Preceding)))
                                 for d in qdates)
        rates = tuple(float(curve.zeroRate(d, curve.dayCounter(), ql.Continuous).rate())
                      for d in qdates)
        discounts = tuple(float(curve.discount(d)) for d in qdates)
        times = tuple(float(curve.timeFromReference(d)) for d in qdates)
    return YieldCalibration(selection.curve_id, selection.currency, curve.dayCounter().name(),
                            dates, times, rates, discounts, helpers, forwards, name)


def match_built_curve(actual: ql.YieldTermStructure, rebuilt: ql.YieldTermStructure,
                      pillars: tuple[HelperPillar, ...]) -> None:
    """Bind repricing evidence to the same curve rather than a substitute recipe."""
    if (actual.referenceDate() != rebuilt.referenceDate()
            or actual.dayCounter().name() != rebuilt.dayCounter().name()):
        raise ValueError("calibration closure clock differs from built market")
    previous = actual.referenceDate()
    for pillar in sorted(pillars, key=lambda p: p.maturity):
        # Check both the pillar and adjacent midpoint to detect differences
        # in interpolation, even when all calibration values match at nodes.
        qdate = ql.Date.from_date(pillar.maturity)
        midpoint = previous + (qdate - previous) // 2
        previous = qdate
        for d in (qdate, midpoint):
            a, b = float(actual.discount(d)), float(rebuilt.discount(d))
            if not isfinite(a) or not isfinite(b) or abs(a - b) > 1e-10 * max(1., abs(a)):
                raise ValueError("calibration evidence differs from source-built discount curve")
