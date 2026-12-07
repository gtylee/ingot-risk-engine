"""Source-configured two-swap tenor-basis curve bootstrap."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_calendar, _curve_reference, _deposit_helper, _one, _term_index,
)
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _day_counter, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.cross_currency_basis import solve_monotone_discount_pillar
from ingot.market_builders.helper_curve import HelperPillar


def _required_curve(
    curves: Mapping[str, ql.YieldTermStructure], reference: str,
) -> ql.YieldTermStructure:
    curve = curves.get(reference)
    if curve is None:
        raise UnsupportedInputError(
            f"tenor-basis-two recipe requires selected curve {reference!r}")
    return curve


def _boolean(node: ET.Element, tag: str, *, default: bool) -> bool:
    value = _one(node, tag, optional=True)
    if value is None:
        return default
    if value.casefold() in {"true", "yes", "1", "y"}:
        return True
    if value.casefold() in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"{node.tag} has invalid {tag} value {value!r}")


def _frequency_period(name: str) -> ql.Period:
    frequencies = {
        "annual": ql.Period(1, ql.Years),
        "semiannual": ql.Period(6, ql.Months),
        "quarterly": ql.Period(3, ql.Months),
        "monthly": ql.Period(1, ql.Months),
    }
    try:
        return frequencies[name.strip().casefold()]
    except KeyError as exc:
        raise UnsupportedInputError(
            f"unsupported tenor-basis fixed frequency {name!r}") from exc


def _par_swap_rate(
    *, asof: ql.Date, tenor: ql.Period, calendar: ql.Calendar,
    index: ql.IborIndex, discount: ql.YieldTermStructure,
    fixed_frequency: ql.Period, fixed_convention: int,
    fixed_day_counter: ql.DayCounter,
) -> tuple[float, ql.Date]:
    ref_date = calendar.adjust(asof)
    fixing_date = index.fixingCalendar().adjust(ref_date, ql.Following)
    start_date = index.valueDate(fixing_date)
    end_date = start_date + tenor
    fixed_schedule = ql.Schedule(
        start_date, end_date, fixed_frequency, calendar,
        fixed_convention, fixed_convention, ql.DateGeneration.Backward, False,
    )
    float_convention = index.businessDayConvention()
    floating_schedule = ql.Schedule(
        start_date, end_date, index.tenor(), calendar,
        float_convention, float_convention, ql.DateGeneration.Backward,
        index.endOfMonth(),
    )
    swap = ql.VanillaSwap(
        ql.VanillaSwap.Payer, 1.0, fixed_schedule, 0.0, fixed_day_counter,
        floating_schedule, index, 0.0, index.dayCounter(), None, None,
    )
    swap.setPricingEngine(ql.DiscountingSwapEngine(
        ql.YieldTermStructureHandle(discount), False))
    rate = float(swap.fairRate())
    if not isfinite(rate):
        raise ArithmeticError("tenor-basis-two par swap rate is nonfinite")
    return rate, max(swap.maturityDate(), floating_schedule[-1])


def _swap_pillar_date(
    *, asof: ql.Date, tenor: ql.Period, calendar: ql.Calendar,
    index: ql.IborIndex, fixed_frequency: ql.Period, fixed_convention: int,
) -> ql.Date:
    ref_date = calendar.adjust(asof)
    fixing_date = index.fixingCalendar().adjust(ref_date, ql.Following)
    start_date = index.valueDate(fixing_date)
    end_date = start_date + tenor
    fixed_schedule = ql.Schedule(
        start_date, end_date, fixed_frequency, calendar,
        fixed_convention, fixed_convention, ql.DateGeneration.Backward, False,
    )
    floating_schedule = ql.Schedule(
        start_date, end_date, index.tenor(), calendar,
        index.businessDayConvention(), index.businessDayConvention(),
        ql.DateGeneration.Backward, index.endOfMonth(),
    )
    return max(fixed_schedule[-1], floating_schedule[-1])


def build_ccs_tenor_basis_two_curve(
    *, curve_node: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Build configured deposit nodes followed by long/short par-swap spread nodes."""
    segments = curve_node.findall("./Segments/*")
    if not segments or any(segment.tag not in {"Simple", "TenorBasis"} for segment in segments):
        raise UnsupportedInputError("tenor-basis-two curve has unsupported segment containers")
    deposit_segments = []
    basis_segments = []
    for segment in segments:
        kind = (_one(segment, "Type")).strip()
        if segment.tag == "Simple" and kind == "Deposit":
            deposit_segments.append(segment)
        elif segment.tag == "TenorBasis" and kind == "Tenor Basis Two Swaps":
            basis_segments.append(segment)
        else:
            raise UnsupportedInputError(
                f"selected tenor-basis-two curve segment {kind!r} is unsupported")
    if len(deposit_segments) != 1 or len(basis_segments) != 1:
        raise UnsupportedInputError(
            "tenor-basis-two recipe requires one deposit segment and one basis segment")

    deposit_segment, basis_segment = deposit_segments[0], basis_segments[0]
    forward_id = _one(deposit_segment, "ProjectionCurve")
    if forward_id != curve_id:
        raise UnsupportedInputError(
            "tenor-basis-two deposit projection must reference the curve being built")
    convention = _convention(
        conventions, "TenorBasisTwoSwap", _one(basis_segment, "Conventions"))
    long_name = _one(convention, "LongIndex")
    short_name = _one(convention, "ShortIndex")
    long_currency = long_name.split("-", 1)[0].upper()
    short_currency = short_name.split("-", 1)[0].upper()
    if (long_currency != currency or short_currency != currency
            or long_currency != short_currency):
        raise UnsupportedInputError("tenor-basis-two indices differ from the selected Yield currency")

    long_projection_id = _one(basis_segment, "ProjectionCurvePay", optional=True) or ""
    short_projection_id = _one(basis_segment, "ProjectionCurveReceive", optional=True) or ""
    long_given = bool(long_projection_id and long_projection_id != curve_id)
    short_given = bool(short_projection_id and short_projection_id != curve_id)
    if long_given == short_given:
        raise UnsupportedInputError(
            "tenor-basis-two recipe requires exactly one selected index curve to bootstrap")
    if long_given:
        long_projection = _required_curve(
            available_curves, _curve_reference(currency, long_projection_id))
    else:
        long_projection = None
    if short_given:
        short_projection = _required_curve(
            available_curves, _curve_reference(currency, short_projection_id))
    else:
        short_projection = None
    discount_id = (curve_node.findtext("./DiscountCurve") or "").strip()
    discount_curve = _required_curve(
        available_curves, _curve_reference(currency, discount_id))

    ql_asof = ql.Date.from_date(asof)
    forwarding = ql.RelinkableYieldTermStructureHandle()
    deposit_helpers = []
    deposit_quotes = []
    for quote_node in deposit_segment.findall("./Quotes/Quote"):
        quote_id = (quote_node.text or "").strip()
        if quote_id not in quote_values:
            raise UnsupportedInputError(f"missing selected deposit quote {quote_id!r}")
        quote = quote_values[quote_id]
        helper = _deposit_helper(
            deposit_segment, conventions, quote_id, quote, forwarding)
        deposit_helpers.append(helper)
        deposit_quotes.append((quote_id, quote))
    if not deposit_helpers:
        raise UnsupportedInputError("tenor-basis-two curve has no deposit seed quotes")

    curve = ql.PiecewiseLogLinearDiscount(ql_asof, deposit_helpers, day_counter)
    if extrapolate:
        curve.enableExtrapolation()
    curve.discount(curve.maxDate())
    forwarding.linkTo(curve)
    pillars = []
    for (quote_id, quote), helper in zip(deposit_quotes, deposit_helpers):
        implied = float(helper.impliedQuote())
        maturity = helper.latestDate()
        pillars.append(HelperPillar(
            quote_id, quote,
            date(maturity.year(), maturity.month(), maturity.dayOfMonth()),
            implied, implied - quote,
        ))
    if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
        raise ArithmeticError("selected tenor-basis-two deposit quotes failed repricing")
    nodes = DiscountCurveNodes.from_quantlib(
        tuple(curve.dates()), tuple(float(curve.discount(day)) for day in curve.dates()))
    curve = nodes.to_quantlib(day_counter, extrapolate=extrapolate)

    calendar = _curve_calendar(_one(convention, "Calendar"))
    if calendar is None:
        raise UnsupportedInputError("tenor-basis-two convention has no calendar")
    long_frequency = _frequency_period(_one(convention, "LongFixedFrequency"))
    short_frequency = _frequency_period(_one(convention, "ShortFixedFrequency"))
    long_bdc = _bday(_one(convention, "LongFixedConvention"))
    short_bdc = _bday(_one(convention, "ShortFixedConvention"))
    long_day_counter = _day_counter(_one(convention, "LongFixedDayCounter"))
    short_day_counter = _day_counter(_one(convention, "ShortFixedDayCounter"))
    long_minus_short = _boolean(convention, "LongMinusShort", default=True)

    curve_dates = list(curve.dates())
    curve_discounts = [float(curve.discount(day)) for day in curve_dates]
    for quote_node in basis_segment.findall("./Quotes/Quote"):
        quote_id = (quote_node.text or "").strip()
        fields = quote_id.split("/")
        if (len(fields) != 6 or fields[:2] != ["BASIS_SWAP", "BASIS_SPREAD"]
                or fields[4].upper() != currency):
            raise UnsupportedInputError(f"unsupported selected tenor-basis-two quote {quote_id!r}")
        if quote_id not in quote_values:
            raise UnsupportedInputError(f"missing selected tenor-basis-two quote {quote_id!r}")
        short_tenor, long_tenor, swap_tenor = (
            _period(fields[2]), _period(fields[3]), _period(fields[5]))
        long_template = _term_index(long_name, ql.YieldTermStructureHandle(
            long_projection if long_projection is not None else curve))
        short_template = _term_index(short_name, ql.YieldTermStructureHandle(
            short_projection if short_projection is not None else curve))
        if long_tenor != long_template.tenor() or short_tenor != short_template.tenor():
            raise UnsupportedInputError(
                f"tenor-basis-two quote index tenors differ from convention for {quote_id!r}")

        def spread_at(discount: float) -> float:
            candidate = ql.DiscountCurve(
                curve_dates + [pillar_date], curve_discounts + [discount], day_counter)
            if extrapolate:
                candidate.enableExtrapolation()
            long_curve = candidate if not long_given else long_projection
            short_curve = candidate if not short_given else short_projection
            long_index = _term_index(long_name, ql.YieldTermStructureHandle(long_curve))
            short_index = _term_index(short_name, ql.YieldTermStructureHandle(short_curve))
            long_rate, _ = _par_swap_rate(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=long_index, discount=discount_curve,
                fixed_frequency=long_frequency, fixed_convention=long_bdc,
                fixed_day_counter=long_day_counter,
            )
            short_rate, _ = _par_swap_rate(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=short_index, discount=discount_curve,
                fixed_frequency=short_frequency, fixed_convention=short_bdc,
                fixed_day_counter=short_day_counter,
            )
            return long_rate - short_rate if long_minus_short else short_rate - long_rate

        # BasisTwoSwapHelper uses the latest of both swap maturity dates.
        long_end = _swap_pillar_date(
            asof=ql_asof, tenor=swap_tenor, calendar=calendar,
            index=long_template, fixed_frequency=long_frequency,
            fixed_convention=long_bdc,
        )
        short_end = _swap_pillar_date(
            asof=ql_asof, tenor=swap_tenor, calendar=calendar,
            index=short_template, fixed_frequency=short_frequency,
            fixed_convention=short_bdc,
        )
        pillar_date = max(long_end, short_end)
        if pillar_date <= curve_dates[-1]:
            raise UnsupportedInputError(
                f"tenor-basis-two pillar dates must increase at {quote_id!r}")
        quote = quote_values[quote_id]
        anchor = float(curve.discount(pillar_date, extrapolate))
        root, implied, residual = solve_monotone_discount_pillar(
            anchor_discount=anchor, quote=quote, implied_quote=spread_at,
            quote_key=quote_id, product_name="tenor-basis-two",
        )
        curve_dates.append(pillar_date)
        curve_discounts.append(root)
        nodes = DiscountCurveNodes.from_quantlib(curve_dates, curve_discounts)
        curve = nodes.to_quantlib(day_counter, extrapolate=extrapolate)
        pillars.append(HelperPillar(
            quote_id, quote,
            date(pillar_date.year(), pillar_date.month(), pillar_date.dayOfMonth()),
            implied, residual,
        ))
    return curve, tuple(pillars)


__all__ = ["build_ccs_tenor_basis_two_curve"]
