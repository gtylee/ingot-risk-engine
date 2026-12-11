"""Source-configured FX-forward helper curve for selected ORE yield curves."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_calendar, _curve_reference, _one, validate_inccy_discount_reference,
)
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _period
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.cross_currency_helper_cashflows import fx_forward_helper_cashflows
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


def _required_curve(
    curves: Mapping[str, ql.YieldTermStructure], reference: str,
) -> ql.YieldTermStructure:
    selected = curves.get(reference)
    if selected is None:
        raise UnsupportedInputError(
            f"cross-currency curve recipe requires selected curve {reference!r}")
    return selected


def _spot_for(
    spots: Mapping[str, CcsFxSpot], spot_rate_id: str,
) -> CcsFxSpot:
    prefix = "FX/RATE/"
    if not spot_rate_id.startswith(prefix):
        raise UnsupportedInputError("cross-currency segment has an unsupported FX spot reference")
    pair = spot_rate_id[len(prefix):].split("/")
    if len(pair) != 2 or any(len(value) != 3 or not value.isalpha() for value in pair):
        raise UnsupportedInputError("cross-currency segment has a malformed FX spot reference")
    reference = f"FX/{pair[0].upper()}/{pair[1].upper()}"
    selected = spots.get(reference)
    if selected is None or selected.quote_id != spot_rate_id or selected.pair != "".join(pair).upper():
        raise UnsupportedInputError(
            f"cross-currency segment FX spot {spot_rate_id!r} is not selected with that orientation")
    return selected


def _bool(node: ET.Element, tag: str, *, default: bool | None = None) -> bool:
    raw = _one(node, tag, optional=True)
    if raw is None:
        if default is None:
            raise UnsupportedInputError(f"{node.tag} requires one {tag} value")
        return default
    if raw.casefold() in {"true", "yes", "1", "y"}:
        return True
    if raw.casefold() in {"false", "no", "0", "n"}:
        return False
    raise UnsupportedInputError(f"{node.tag} has invalid {tag} value {raw!r}")


def _source_curve(
    *, segment: ET.Element, conventions: ET.Element, currency: str, asof: date,
    day_counter: ql.DayCounter, extrapolate: bool, quote_values: Mapping[str, float],
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
    curve_config_root: ET.Element | None = None,
    cashflows: list[RateHelperCashflowGroup] | None = None,
    curve_id: str | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...], CcsFxSpot, ET.Element]:
    convention = _convention(conventions, "FX", _one(segment, "Conventions"))
    source = _one(convention, "SourceCurrency").upper()
    target = _one(convention, "TargetCurrency").upper()
    if currency not in {source, target}:
        raise UnsupportedInputError("selected FX-forward currencies do not include its Yield currency")
    spot = _spot_for(selected_spots, _one(segment, "SpotRate"))
    if spot.pair != source + target:
        raise UnsupportedInputError("selected FX-forward spot orientation differs from its convention")
    if not _bool(convention, "SpotRelative", default=True):
        raise UnsupportedInputError("FX-forward recipe requires spot-relative forward points")
    points_factor = float(_one(convention, "PointsFactor"))
    if not isfinite(points_factor) or points_factor <= 0:
        raise UnsupportedInputError("selected FX-forward PointsFactor must be finite and positive")
    known_currency = target if currency == source else source
    known_curve_id = _one(segment, "DiscountCurve", optional=True)
    if known_curve_id:
        known_curve_reference = _curve_reference(known_currency, known_curve_id)
    else:
        known_curve_reference = (native_discount_references or {}).get(known_currency)
        if not known_curve_reference:
            raise UnsupportedInputError(
                f"selected FX-forward curve requires the {known_currency} inCcy discount curve")
        if curve_config_root is None:
            raise UnsupportedInputError("selected FX-forward fallback requires the source curve configuration")
        validate_inccy_discount_reference(known_currency, known_curve_reference, curve_config_root)
    known_curve = _required_curve(available_curves, known_curve_reference)
    calendar = _curve_calendar(_one(convention, "AdvanceCalendar"))
    if calendar is None:
        raise UnsupportedInputError("selected FX-forward convention has no advance calendar")
    fixing_days = int(_one(convention, "SpotDays"))
    if fixing_days < 0:
        raise UnsupportedInputError("selected FX-forward SpotDays cannot be negative")
    business_day = _bday(_one(convention, "Convention", optional=True) or "Following")
    end_of_month = _bool(convention, "EOM", default=False)
    quote_nodes = segment.findall("./Quotes/Quote")
    points = {}
    for quote_node in quote_nodes:
        quote_id = (quote_node.text or "").strip()
        fields = quote_id.split("/")
        if len(fields) == 5 and fields[:4] == ["FXFWD", "RATE", source, target]:
            if quote_id in quote_values:
                points[fields[-1].upper()] = quote_values[quote_id] / points_factor

    helpers = []
    raw_quotes = []
    for quote_node in quote_nodes:
        quote_id = (quote_node.text or "").strip()
        fields = quote_id.split("/")
        if (len(fields) != 5 or fields[:4] != ["FXFWD", "RATE", source, target]
                or quote_id not in quote_values):
            raise UnsupportedInputError(f"unsupported selected FX-forward quote {quote_id!r}")
        quote = quote_values[quote_id]
        tenor_text = fields[-1].upper()
        if tenor_text in {"ON", "TN", "SN"}:
            if fixing_days > 2:
                # ORE excludes these short pillars when the spot lag exceeds
                # two business days.
                continue
            if tenor_text == "ON":
                start_days = 0
                if fixing_days == 0:
                    helper_spot = spot.value
                elif fixing_days == 1:
                    helper_spot = spot.value - points["ON"]
                else:
                    if "TN" not in points:
                        continue
                    helper_spot = spot.value - points["ON"] - points["TN"]
            elif tenor_text == "TN":
                start_days = 1
                helper_spot = spot.value - points["TN"]
            else:
                start_days = fixing_days
                helper_spot = spot.value
            helpers.append(ql.FxSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(points[tenor_text])),
                ql.QuoteHandle(ql.SimpleQuote(helper_spot)),
                ql.Period(1, ql.Days), start_days, calendar, business_day,
                end_of_month, known_currency == source,
                ql.YieldTermStructureHandle(known_curve)))
            raw_quotes.append((quote_id, quote))
            continue
        tenor = _period(tenor_text)
        if tenor.length() <= 0:
            raise UnsupportedInputError(f"selected FX-forward tenor is not positive: {quote_id!r}")
        helpers.append(ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quote / points_factor)),
            ql.QuoteHandle(ql.SimpleQuote(spot.value)), tenor, fixing_days, calendar,
            business_day, end_of_month, known_currency == source,
            ql.YieldTermStructureHandle(known_curve),
        ))
        raw_quotes.append((quote_id, quote))
    if not helpers:
        raise UnsupportedInputError("selected FX-forward segment has no available quotes")
    curve = ql.PiecewiseLogLinearDiscount(
        ql.Date.from_date(asof), helpers, day_counter)
    if extrapolate:
        curve.enableExtrapolation()
    curve.discount(curve.maxDate())
    pillars = []
    for (quote_id, quote), helper in zip(raw_quotes, helpers):
        implied = float(helper.impliedQuote()) * points_factor
        maturity = helper.latestDate()
        pillars.append(HelperPillar(
            quote_id, quote,
            date(maturity.year(), maturity.month(), maturity.dayOfMonth()),
            implied, implied - quote,
        ))
        if cashflows is not None:
            by_currency = {currency: curve, known_currency: known_curve}
            cashflows.append(fx_forward_helper_cashflows(
                curve_id, quote_id, helper, asof=ql.Date.from_date(asof),
                source_currency=source, target_currency=target, spot=spot.value,
                source_discount_curve=by_currency[source],
                target_discount_curve=by_currency[target],
            ))
    if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
        raise ArithmeticError("selected FX-forward curve failed source quote repricing")
    nodes = DiscountCurveNodes.from_quantlib(
        tuple(curve.dates()), tuple(float(curve.discount(day)) for day in curve.dates()))
    return nodes.to_quantlib(day_counter, extrapolate=extrapolate), tuple(pillars), spot, convention




__all__ = ["_bool", "_required_curve", "_source_curve", "_spot_for"]
