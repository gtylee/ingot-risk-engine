"""Source-configured two-swap tenor-basis curve bootstrap."""
from __future__ import annotations

from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_calendar, _curve_reference, _deposit_helper, _deposit_index_and_terms, _fra_helper, _one, _term_index,
)
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _day_counter, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.cross_currency_basis import solve_monotone_discount_pillar
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.vanilla_swap import par_swap_rate, swap_pillar_date, resolved_vanilla_swap
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup, rate_helper_cashflows
from ingot.market_builders.calibrated_coupon_ledgers import coupon_helper_legs_cashflows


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


def build_ccs_tenor_basis_two_curve(
    *, curve_node: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
    cashflows: list[RateHelperCashflowGroup] | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Build configured deposit and FRA nodes followed by long/short par-swap spread nodes."""
    segments = curve_node.findall("./Segments/*")
    if not segments or any(segment.tag not in {"Simple", "TenorBasis"} for segment in segments):
        raise UnsupportedInputError("tenor-basis-two curve has unsupported segment containers")
    kinds = [(segment.tag, _one(segment, "Type")) for segment in segments]
    deposit = ("Simple", "Deposit")
    fra = ("Simple", "FRA")
    basis = ("TenorBasis", "Tenor Basis Two Swaps")
    if kinds not in ([deposit, basis], [basis, deposit], [deposit, fra, basis]):
        raise UnsupportedInputError(
            "tenor-basis-two requires ordered deposit, optional FRA and basis segments")

    basis_segment = segments[kinds.index(basis)]
    seed_segments = [segment for segment in segments if segment is not basis_segment]
    mixed = fra in kinds
    for segment in seed_segments:
        projection = _one(segment, "ProjectionCurve", optional=mixed and segment is seed_segments[0])
        if projection not in {None, curve_id}:
            raise UnsupportedInputError(
                "tenor-basis-two deposit and FRA projections must reference the curve being built")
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
    index_conventions = conventions if mixed else None
    if mixed:
        fra_convention = _convention(conventions, "FRA", _one(seed_segments[-1], "Conventions"))
        if _one(fra_convention, "Index") != (short_name if long_given else long_name):
            raise UnsupportedInputError("tenor-basis-two FRA index must be the calibrated basis index")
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
    seed_helpers = []
    for segment in seed_segments:
        is_deposit = _one(segment, "Type") == "Deposit"
        helper_factory = _deposit_helper if is_deposit else _fra_helper
        for quote_node in segment.findall("./Quotes/Quote"):
            quote_id = (quote_node.text or "").strip()
            if quote_id not in quote_values:
                raise UnsupportedInputError(f"missing selected seed quote {quote_id!r}")
            quote = quote_values[quote_id]
            helper = helper_factory(segment, conventions, quote_id, quote, forwarding)
            index = None
            if cashflows is not None:
                if is_deposit:
                    index, _, _ = _deposit_index_and_terms(
                        segment, conventions, quote_id, quote, forwarding)
                else:
                    fra_convention = _convention(conventions, "FRA", _one(segment, "Conventions"))
                    index = _term_index(_one(fra_convention, "Index"), forwarding, conventions=conventions)
            seed_helpers.append((quote_id, quote, helper, index))
    if not seed_helpers:
        raise UnsupportedInputError("tenor-basis-two curve has no seed quotes")

    curve = ql.PiecewiseLogLinearDiscount(
        ql_asof, [helper for _, _, helper, _ in seed_helpers], day_counter)
    if extrapolate:
        curve.enableExtrapolation()
    curve.discount(curve.maxDate())
    forwarding.linkTo(curve)
    pillars = []
    for quote_id, quote, helper, index in seed_helpers:
        implied = float(helper.impliedQuote())
        maturity = helper.pillarDate()
        pillars.append(HelperPillar(
            quote_id, quote,
            date(maturity.year(), maturity.month(), maturity.dayOfMonth()),
            implied, implied - quote,
        ))
        if cashflows is not None:
            cashflows.append(rate_helper_cashflows(
                curve_id, quote_id, quote, helper, index, asof=ql_asof,
                curve=curve, discount_curve=curve, base_currency=currency))
    if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
        raise ArithmeticError("selected tenor-basis-two seed quotes failed repricing")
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
            long_projection if long_projection is not None else curve),
            conventions=index_conventions)
        short_template = _term_index(short_name, ql.YieldTermStructureHandle(
            short_projection if short_projection is not None else curve),
            conventions=index_conventions)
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
            long_index = long_template.clone(ql.YieldTermStructureHandle(long_curve))
            short_index = short_template.clone(ql.YieldTermStructureHandle(short_curve))
            long_rate, _ = par_swap_rate(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=long_index, discount=discount_curve,
                fixed_frequency=long_frequency, fixed_convention=long_bdc,
                fixed_day_counter=long_day_counter,
            )
            short_rate, _ = par_swap_rate(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=short_index, discount=discount_curve,
                fixed_frequency=short_frequency, fixed_convention=short_bdc,
                fixed_day_counter=short_day_counter,
            )
            return long_rate - short_rate if long_minus_short else short_rate - long_rate

        # BasisTwoSwapHelper uses the latest of both swap maturity dates.
        long_end = swap_pillar_date(
            asof=ql_asof, tenor=swap_tenor, calendar=calendar,
            index=long_template, fixed_frequency=long_frequency,
            fixed_convention=long_bdc,
        )
        short_end = swap_pillar_date(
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
        if cashflows is not None:
            long_index = _term_index(long_name, ql.YieldTermStructureHandle(
                long_projection if long_given else curve), conventions=index_conventions)
            short_index = _term_index(short_name, ql.YieldTermStructureHandle(
                short_projection if short_given else curve), conventions=index_conventions)
            long_swap = resolved_vanilla_swap(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=long_index, discount=discount_curve,
                fixed_frequency=long_frequency, fixed_convention=long_bdc,
                fixed_day_counter=long_day_counter,
                fixed_rate=quote if long_minus_short else 0.)
            short_swap = resolved_vanilla_swap(
                asof=ql_asof, tenor=swap_tenor, calendar=calendar,
                index=short_index, discount=discount_curve,
                fixed_frequency=short_frequency, fixed_convention=short_bdc,
                fixed_day_counter=short_day_counter,
                fixed_rate=0. if long_minus_short else quote)
            cashflows.append(coupon_helper_legs_cashflows(
                curve_id, "Tenor Basis Two Swaps", quote_id, pillar_date.to_date(),
                asof=ql_asof, currency=currency, discount=discount_curve,
                signed_legs=((1., long_swap.fixedLeg()), (-1., long_swap.floatingLeg()),
                             (-1., short_swap.fixedLeg()), (1., short_swap.floatingLeg()))))
    return curve, tuple(pillars)


__all__ = ["build_ccs_tenor_basis_two_curve"]
