"""Source-bound BMA basis curve recipe for the QuantLib-compatible defaults."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Iterator, Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_reference, _one, _term_index,
)
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.market_builders.calibrated_coupon_ledgers import coupon_helper_legs_cashflows


def _source_fixings(path: Path, index_name: str, asof: date) -> tuple[tuple[ql.Date, ...], tuple[float, ...]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise UnsupportedInputError("selected BMA curve fixing file is unavailable") from exc
    dates: dict[date, float] = {}
    for line in lines:
        fields = line.partition("#")[0].split()
        if len(fields) < 2 or fields[1].strip().upper() != index_name.upper():
            continue
        if len(fields) != 3:
            raise UnsupportedInputError(f"malformed source fixing for {index_name!r}")
        try:
            fixing_date = date.fromisoformat(fields[0])
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid source fixing for {index_name!r}") from exc
        if fixing_date > asof or not isfinite(value) or fixing_date in dates:
            raise UnsupportedInputError(f"source fixing history for {index_name!r} is invalid")
        dates[fixing_date] = value
    if not dates:
        raise UnsupportedInputError(f"source fixing history is missing {index_name!r}")
    ordered = sorted(dates.items())
    return (tuple(ql.Date.from_date(day) for day, _ in ordered),
            tuple(value for _, value in ordered))


@contextmanager
def _temporary_fixings(
    index, dates: tuple[ql.Date, ...], values: tuple[float, ...],
) -> Iterator[None]:
    """Install supplied history for a QL bootstrap and restore its prior series."""
    original_series = index.timeSeries()
    original = tuple(zip(original_series.dates(), original_series.values()))
    source = dict(zip(dates, values))
    original_dates = {day for day, _ in original}
    if any(day in source and value != source[day]
           for day, value in original):
        raise UnsupportedInputError("source BMA curve fixings conflict with existing QuantLib history")
    missing = [(day, value) for day, value in zip(dates, values)
               if day not in original_dates]
    try:
        if missing:
            index.addFixings([row[0] for row in missing], [row[1] for row in missing], False)
        yield
    finally:
        index.clearFixings()
        if original:
            index.addFixings([row[0] for row in original], [row[1] for row in original], False)


def build_ccs_bma_basis_curve(
    *, curve_node: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
    fixings_file: Path,
    cashflows: list[RateHelperCashflowGroup] | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Build BMA ratios when QL's source-default helper contract is sufficient."""
    segments = curve_node.findall("./Segments/*")
    if len(segments) != 1 or segments[0].tag != "Simple" \
            or _one(segments[0], "Type") != "BMA Basis Swap":
        raise UnsupportedInputError("BMA recipe requires one simple BMA Basis Swap segment")
    segment = segments[0]
    convention = _convention(conventions, "BMABasisSwap", _one(segment, "Conventions"))
    index_name = _one(convention, "Index")
    bma_name = _one(convention, "BMAIndex")
    if index_name.split("-", 1)[0].upper() != currency:
        raise UnsupportedInputError("BMA Ibor index differs from selected Yield currency")
    if (bma_name.split("-", 1)[0].upper() != currency
            or not bma_name.upper().endswith("-SIFMA")):
        raise UnsupportedInputError(f"unsupported selected BMA index {bma_name!r}")
    # The exposed QL helper has the pinned ORE default contract only. Reject
    # explicit convention overrides it cannot receive.
    if any(_one(convention, name, optional=True) is not None for name in (
            "BMAPaymentCalendar", "BMAPaymentConvention", "BMAPaymentLag",
            "IndexPaymentCalendar", "IndexPaymentConvention", "IndexPaymentLag",
            "IndexSettlementDays", "IndexPaymentPeriod", "IndexConvention",
            "OvernightLockoutDays", "OvernightLockouDays")):
        raise UnsupportedInputError("QuantLib BMA helper does not expose configured convention overrides")

    projection_id = _one(segment, "ProjectionCurve")
    discount_id = (curve_node.findtext("./DiscountCurve") or "").strip()
    if projection_id == curve_id or not discount_id:
        raise UnsupportedInputError("BMA basis requires selected external Ibor and discount curves")
    # Python QuantLib 1.44 exposes the helper overload without an external
    # discount handle. The ORE source uses USD3M for both selected roles here.
    if discount_id != projection_id:
        raise UnsupportedInputError(
            "QuantLib BMA helper requires the selected discount and Ibor projection curves to match")
    reference = _curve_reference(currency, projection_id)
    discount_curve = available_curves.get(reference)
    if discount_curve is None:
        raise UnsupportedInputError(f"BMA recipe requires selected curve {reference!r}")

    quote_rows = []
    for quote_node in segment.findall("./Quotes/Quote"):
        quote_id = (quote_node.text or "").strip()
        fields = quote_id.split("/")
        if (len(fields) != 5 or fields[:2] != ["BMA_SWAP", "RATIO"]
                or fields[2].upper() != currency):
            raise UnsupportedInputError(f"unsupported selected BMA quote {quote_id!r}")
        quote_term, maturity = _period(fields[3]), _period(fields[4])
        if quote_id not in quote_values:
            raise UnsupportedInputError(f"missing selected BMA quote {quote_id!r}")
        quote_rows.append((quote_id, quote_term, maturity, quote_values[quote_id]))
    if not quote_rows:
        raise UnsupportedInputError("selected BMA curve has no quotes")

    ql_asof = ql.Date.from_date(asof)
    index = _term_index(index_name, ql.YieldTermStructureHandle(discount_curve))
    if any(index.tenor() != quote_term for _, quote_term, _, _ in quote_rows):
        raise UnsupportedInputError(
            "BMA quote period differs from the selected Ibor index tenor")
    index_fixing_dates, index_fixing_values = _source_fixings(
        fixings_file, index_name, asof)
    forward = ql.RelinkableYieldTermStructureHandle()
    bma = ql.BMAIndex(forward)
    bma_fixing_dates, bma_fixing_values = _source_fixings(
        fixings_file, bma_name, asof)
    helpers = []
    quotes = []
    for quote_id, quote_term, maturity, quote in quote_rows:
        handle = ql.QuoteHandle(ql.SimpleQuote(quote))
        quotes.append(handle)
        helpers.append(ql.BMASwapRateHelper(
            handle, maturity, bma.fixingDays(), bma.fixingCalendar(), quote_term,
            ql.ModifiedFollowing, bma.dayCounter(), bma, index,
        ))
    if len({helper.latestDate() for helper in helpers}) != len(helpers):
        raise UnsupportedInputError("selected BMA quote maturities have duplicate helper pillars")

    with _temporary_fixings(index, index_fixing_dates, index_fixing_values), \
            _temporary_fixings(bma, bma_fixing_dates, bma_fixing_values):
        curve = ql.PiecewiseLogLinearDiscount(ql_asof, helpers, day_counter)
        if extrapolate:
            curve.enableExtrapolation()
        curve.discount(curve.maxDate())
        forward.linkTo(curve)
        pillars = []
        for (quote_id, _, _, quote), helper in zip(quote_rows, helpers):
            implied = float(helper.impliedQuote())
            maturity = helper.latestDate()
            pillars.append(HelperPillar(
                quote_id, quote,
                date(maturity.year(), maturity.month(), maturity.dayOfMonth()),
                implied, implied - quote,
            ))
            if cashflows is not None:
                swap = helper.swap()
                cashflows.append(coupon_helper_legs_cashflows(
                    curve_id, "SIFMA Swap", quote_id, maturity.to_date(),
                    asof=ql_asof, currency=currency, discount=discount_curve,
                    signed_legs=((1., swap.liborLeg()), (-1., swap.bmaLeg())),
                    bma_leg=(1, bma), gearing_override=(0, quote)))
        if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
            raise ArithmeticError("selected BMA curve failed quote repricing")
        nodes = DiscountCurveNodes.from_quantlib(
            tuple(curve.dates()), tuple(float(curve.discount(day)) for day in curve.dates()))
    return nodes.to_quantlib(day_counter, extrapolate=extrapolate), tuple(pillars)


__all__ = ["build_ccs_bma_basis_curve"]
