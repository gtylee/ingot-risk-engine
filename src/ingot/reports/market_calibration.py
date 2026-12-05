"""Bounded ORE today's-market yield calibration report from computed metadata."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.market_types import BuiltMarket

from ingot.reports.schema import csv_report, currency, day, name, number


MARKET_CALIBRATION_FILENAME = "todaysmarketcalibration.csv"
MARKET_CALIBRATION_COLUMNS = (
    "MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1",
    "ResultKey2", "ResultKey3", "ResultType", "ResultValue",
)


@dataclass(frozen=True, slots=True)
class CalibrationHelper:
    """One ORE rate-helper quote, including its actual repricing error."""

    label: str
    pillar_dates: tuple[date, ...]
    market_quote: float
    calibration_error: float
    implied_quote: float | None = None

    def __post_init__(self) -> None:
        name(self.label, "calibration quote label")
        dates = tuple(self.pillar_dates)
        if len(set(dates)) != len(dates) or any(day(d) != d for d in dates):
            raise ValueError("helper pillar dates must be unique calendar dates")
        number(self.market_quote, "market quote")
        number(self.calibration_error, "calibration error")
        if self.implied_quote is not None:
            number(self.implied_quote, "implied quote")
            if abs((self.implied_quote - self.market_quote) - self.calibration_error) > 1e-12:
                raise ValueError("calibration error must equal independently repriced quote minus market quote")
        object.__setattr__(self, "pillar_dates", dates)


@dataclass(frozen=True, slots=True)
class YieldCalibration:
    """Complete bounded YieldCurveCalibrationInfo scalar data for one curve."""

    curve_id: str
    currency: str
    day_counter: str
    pillar_dates: tuple[date, ...]
    times: tuple[float, ...]
    zero_rates: tuple[float, ...]
    discount_factors: tuple[float, ...]
    helpers: tuple[CalibrationHelper, ...]
    forward_rates: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        name(self.curve_id, "market curve ID")
        currency(self.currency)
        name(self.day_counter, "curve day counter")
        dates = tuple(self.pillar_dates)
        vectors = tuple(tuple(getattr(self, field)) for field in
                        ("times", "zero_rates", "discount_factors"))
        if not dates or any(day(d) != d for d in dates) or any(b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("calibration pillar dates must be increasing calendar dates")
        if any(len(vector) != len(dates) for vector in vectors):
            raise ValueError("calibration pillar vectors must match every date")
        for field, vector in zip(("time", "zero rate", "discount factor"), vectors):
            for value in vector:
                number(value, field)
        if any(t < 0 for t in vectors[0]) or any(df <= 0 for df in vectors[2]):
            raise ValueError("calibration times and discount factors must be valid")
        helpers = tuple(self.helpers)
        if any(not isinstance(h, CalibrationHelper) for h in helpers):
            raise ValueError("calibration helper metadata must be typed")
        if len({h.label for h in helpers}) != len(helpers):
            raise ValueError("calibration helper labels must be unique")
        seen = set()
        for helper in helpers:
            overlap = seen.intersection(helper.pillar_dates)
            if overlap:
                raise ValueError("ambiguous helper quote on a calibration pillar")
            seen.update(helper.pillar_dates)
        forwards = None if self.forward_rates is None else tuple(self.forward_rates)
        if forwards is not None:
            if len(forwards) != len(dates):
                raise ValueError("index forward rates must cover every pillar")
            for value in forwards:
                number(value, "index forward rate")
        object.__setattr__(self, "pillar_dates", dates)
        object.__setattr__(self, "times", vectors[0])
        object.__setattr__(self, "zero_rates", vectors[1])
        object.__setattr__(self, "discount_factors", vectors[2])
        object.__setattr__(self, "helpers", helpers)
        object.__setattr__(self, "forward_rates", forwards)


def discount_calibration_from_built_market(
    market: BuiltMarket, currency_code: str, helpers: tuple[CalibrationHelper, ...],
    *, selected_quotes: dict[str, float],
    report_pillar_dates: tuple[date, ...] | None = None,
) -> YieldCalibration:
    """Sample ORE report dates; bind helpers to source quotes and repricing."""
    if not isinstance(market, BuiltMarket):
        raise ValueError("calibration source must be a BuiltMarket")
    code = currency(currency_code)
    provenance = market.provenance.get(f"discount:{code}")
    curve = market.discount_curves.get(code)
    if curve is None or provenance is None or not provenance.get("curve_id"):
        raise ValueError("required built discount curve or source provenance is missing")
    helpers = tuple(helpers)
    expected_labels = tuple(provenance.get("quote_ids", ()))
    if not expected_labels or set(selected_quotes) != set(expected_labels):
        raise ValueError("selected source quote values must match all provenance quote IDs")
    for value in selected_quotes.values():
        number(value, "selected source quote")
    if provenance.get("recipe") in {"direct-zero", "source-direct-zero-simple-a360"}:
        if helpers:
            raise ValueError("direct-zero calibration has no rate-helper rows")
    elif ({helper.label for helper in helpers} != set(expected_labels) or
          any(helper.implied_quote is None or
              abs(helper.market_quote - selected_quotes[helper.label]) > 1e-14
              for helper in helpers)):
        raise ValueError("computed calibration helpers must match source quotes and repriced errors")
    asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    helper_dates = tuple(sorted({d for helper in helpers for d in helper.pillar_dates}))
    if report_pillar_dates is None and helper_dates:
        qdates = tuple(ql.Date(d.day, d.month, d.year) for d in helper_dates)
    elif report_pillar_dates is None:
        periods = (ql.Period(1, ql.Weeks), ql.Period(2, ql.Weeks),
                   ql.Period(3, ql.Months), ql.Period(6, ql.Months),
                   ql.Period(9, ql.Months), ql.Period(1, ql.Years),
                   ql.Period(2, ql.Years), ql.Period(3, ql.Years),
                   ql.Period(5, ql.Years), ql.Period(7, ql.Years),
                   ql.Period(10, ql.Years), ql.Period(15, ql.Years),
                   ql.Period(20, ql.Years), ql.Period(30, ql.Years))
        qdates = tuple(asof + period for period in periods)
    else:
        dates = tuple(report_pillar_dates)
        if not dates or any(day(d) <= market.asof for d in dates) or any(
                b <= a for a, b in zip(dates, dates[1:])):
            raise ValueError("configured ORE report pillar dates must increase after as-of")
        qdates = tuple(ql.Date(d.day, d.month, d.year) for d in dates)
    dates = tuple(date(qd.year(), int(qd.month()), qd.dayOfMonth()) for qd in qdates)
    times = tuple(float(curve.timeFromReference(qd)) for qd in qdates)
    zero_rates = tuple(float(curve.zeroRate(qd, curve.dayCounter(), ql.Continuous).rate())
                       for qd in qdates)
    return YieldCalibration(
        str(provenance["curve_id"]).rsplit("/", 1)[-1], code,
        curve.dayCounter().name(), dates, times, zero_rates,
        tuple(float(curve.discount(qd)) for qd in qdates), helpers,
    )


def render_yield_calibration_report(curves: tuple[YieldCalibration, ...], *,
                                    required_curve_ids: tuple[str, ...],
                                    precision: int = 8) -> str:
    """Render source writer order, requiring the full requested curve manifest."""
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 15:
        raise ValueError("calibration precision must be an integer from 0 to 15")
    ids = tuple(required_curve_ids)
    curves = tuple(curves)
    if (not ids or len(set(ids)) != len(ids) or
            any(not isinstance(c, YieldCalibration) for c in curves) or
            len({c.curve_id for c in curves}) != len(curves) or
            {c.curve_id for c in curves} != set(ids)):
        raise ValueError("complete required calibration curve manifest is missing or duplicated")
    rows: list[tuple[str, ...]] = []

    def add(curve_id: str, result_id: str, key1: str, key2: str,
            kind: str, value: str | float) -> None:
        rendered = (format(float(value), f".{precision}f") if kind == "double"
                    else str(value))
        rows.append(("yieldCurve", curve_id, result_id, key1, key2, "", kind, rendered))

    for curve in curves:
        add(curve.curve_id, "dayCounter", "", "", "string", curve.day_counter)
        add(curve.curve_id, "currency", "", "", "string", curve.currency)
        represented: set[str] = set()
        for i, pillar in enumerate(curve.pillar_dates):
            match = next((h for h in curve.helpers if pillar in h.pillar_dates), None)
            label = match.label if match else ""
            key = pillar.isoformat()
            add(curve.curve_id, "time", key, label, "double", curve.times[i])
            add(curve.curve_id, "zeroRate", key, label, "double", curve.zero_rates[i])
            add(curve.curve_id, "discountFactor", key, label, "double", curve.discount_factors[i])
            if match:
                represented.add(match.label)
                add(curve.curve_id, "mdQuote", key, label, "double", match.market_quote)
                add(curve.curve_id, "calibrationError", key, label, "double", match.calibration_error)
            if curve.forward_rates is not None:
                forward_label = curve.helpers[i].label if i < len(curve.helpers) else ""
                add(curve.curve_id, "forwardRate", key, forward_label,
                    "double", curve.forward_rates[i])
        for helper in curve.helpers:
            if helper.label not in represented:
                key = max(helper.pillar_dates).isoformat() if helper.pillar_dates else "no-pillar"
                add(curve.curve_id, "mdQuote", key, helper.label, "double", helper.market_quote)
                add(curve.curve_id, "calibrationError", key, helper.label,
                    "double", helper.calibration_error)
    return csv_report(MARKET_CALIBRATION_COLUMNS, rows)
