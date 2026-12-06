"""Build ORE tenor-based curves from resolved direct zero-rate quotes."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _calendar, _date, _day_counter, _period
from ingot.market_types import SelectedCurveSpec


def build_direct_zero_curve(
    asof: date, spec: SelectedCurveSpec, quote_values: Mapping[str, float],
) -> ql.YieldTermStructure:
    """Build one direct zero curve using its selected ORE tenor convention."""
    if spec.zero_convention is None:
        raise UnsupportedInputError("direct zero curve has no resolved zero convention")
    if any(item.segment_type.lower() != "zero" for item in spec.quote_specs):
        raise UnsupportedInputError("direct zero curve mixes unsupported segment types")
    if spec.helper_segments:
        raise UnsupportedInputError("direct zero curve unexpectedly includes helper segments")
    if (spec.interpolation_variable.strip().lower() != "discount"
            or spec.interpolation_method.strip().lower() != "loglinear"):
        raise UnsupportedInputError(
            f"curve {spec.curve_id} requires unsupported {spec.interpolation_variable}/"
            f"{spec.interpolation_method} interpolation")
    if spec.extrapolation_method != "ContinuousForward":
        raise UnsupportedInputError(
            f"direct zero extrapolation method {spec.extrapolation_method!r} is unsupported")

    convention = spec.zero_convention
    quote_counter = _day_counter(convention.day_counter)
    curve_counter = _day_counter(spec.day_counter)
    tenor_calendar = _calendar(convention.tenor_calendar)
    spot_calendar = (_calendar(convention.spot_calendar)
                     if convention.spot_calendar else ql.NullCalendar())
    roll = _bday(convention.roll_convention)
    compounding = {
        "simple": ql.Simple,
        "continuous": ql.Continuous,
        "compounded": ql.Compounded,
    }.get(convention.compounding.strip().lower())
    if compounding is None:
        raise UnsupportedInputError(
            f"unsupported zero compounding convention {convention.compounding!r}")
    frequencies = {
        "annual": ql.Annual,
        "semiannual": ql.Semiannual,
        "quarterly": ql.Quarterly,
        "monthly": ql.Monthly,
        "weekly": ql.Weekly,
        "daily": ql.Daily,
    }
    frequency = frequencies.get(convention.compounding_frequency.strip().lower())
    if frequency is None:
        raise UnsupportedInputError(
            f"unsupported zero compounding frequency {convention.compounding_frequency!r}")

    anchor = _date(asof)
    nodes: dict[ql.Date, float] = {}
    for item in spec.quote_specs:
        if item.quote_id not in quote_values:
            if item.optional:
                continue
            raise UnsupportedInputError(
                f"missing raw quote {item.quote_id!r} required by curve {spec.curve_id}")
        if not item.quote_day_counter:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} lacks a resolved quote day counter")
        quote_counter_for_id = _day_counter(item.quote_day_counter)
        if quote_counter_for_id.name() != quote_counter.name():
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} day counter differs from selected convention "
                f"{convention.identifier!r}")
        period = _period(item.tenor)
        spot = (spot_calendar.advance(anchor, convention.spot_lag, ql.Days)
                if convention.spot_lag else anchor)
        maturity = tenor_calendar.advance(spot, period, roll, convention.end_of_month)
        if maturity <= anchor:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} maturity does not follow as-of")
        year_fraction = quote_counter.yearFraction(anchor, maturity)
        if year_fraction <= 0:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} has nonpositive accrual")
        try:
            rate = float(quote_values[item.quote_id])
            discount = ql.InterestRate(
                rate, quote_counter, compounding, frequency).discountFactor(year_fraction)
        except RuntimeError as exc:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} cannot be compounded") from exc
        if not isfinite(discount) or discount <= 0:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} produced invalid discount factor")
        if maturity in nodes:
            raise UnsupportedInputError(
                f"selected zero quotes collide on maturity {maturity}")
        nodes[maturity] = discount

    if not nodes:
        raise UnsupportedInputError(
            f"curve {spec.curve_id} has no available direct zero quotes")
    dates = [anchor, *sorted(nodes)]
    discounts = [1.0, *(nodes[day] for day in sorted(nodes))]
    curve = ql.DiscountCurve(
        dates, discounts, curve_counter, ql.NullCalendar(), ql.LogLinear())
    if spec.extrapolate:
        curve.enableExtrapolation()
    return curve


__all__ = ["build_direct_zero_curve"]
