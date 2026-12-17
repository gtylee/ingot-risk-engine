"""Fixed-float cross-currency source curve recipe with scoped fixings."""
from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _curve_calendar, _curve_reference, _day_counter, _frequency, _one, _term_index,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import (
    _required_curve, _spot_for,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _convention
from ingot.adapters.market_inputs.ore_helper_fixings import index_history, selected_index_fixings
from ingot.domain.fixings import FixingSelection
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period, _bday
from ingot.market_builders.fixed_float_cross_currency import (
    FixedFloatCCSQuote, bootstrap_fixed_float_ccs_curve,
)
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


def _fixed_float_curve(
    *, segment: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    fixings_file: Path | None,
    fixing_selection: FixingSelection | None,
    cashflows: list[RateHelperCashflowGroup] | None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Build the source-selected single fixed/float cross-currency segment."""
    convention = _convention(
        conventions, "CrossCurrencyFixFloat", _one(segment, "Conventions"))
    fixed_currency = _one(convention, "FixedCurrency").upper()
    if fixed_currency != currency.upper():
        raise UnsupportedInputError(
            "fixed-float helper fixed currency must match the selected curve")
    index_id = _one(convention, "Index")
    float_ref = _curve_reference(index_id[:3], _one(segment, "ProjectionCurveForeign"))
    discount_ref = _curve_reference(index_id[:3], _one(segment, "DiscountCurve"))
    projection_curve = _required_curve(available_curves, float_ref)
    discount_curve = _required_curve(available_curves, discount_ref)
    index = _term_index(
        index_id, ql.YieldTermStructureHandle(projection_curve), conventions=conventions)
    float_currency = index.currency().code().upper()
    fixing_values: dict[ql.Date, float] = {}
    if fixing_selection is not None:
        fixing_values = selected_index_fixings(fixing_selection, index_id)
    elif fixings_file is not None:
        try:
            fixing_lines = Path(fixings_file).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise UnsupportedInputError("fixed-float source fixing file is unavailable") from exc
        seen_fixings: set[date] = set()
        for line in fixing_lines:
            fields = line.partition("#")[0].split()
            if len(fields) != 3 or fields[1].upper() != index_id.upper():
                continue
            try:
                fixing_date = date.fromisoformat(fields[0])
                fixing_value = float(fields[2])
            except ValueError as exc:
                raise UnsupportedInputError("fixed-float source fixing row is invalid") from exc
            if fixing_date > asof:
                continue
            if fixing_date in seen_fixings or not math.isfinite(fixing_value):
                raise UnsupportedInputError("fixed-float source fixing is duplicate or nonfinite")
            seen_fixings.add(fixing_date)
            fixing_values[ql.Date.from_date(fixing_date)] = fixing_value
    if (float_currency == fixed_currency
            or index.tenor().length() <= 0
            or (curve_id == _one(segment, "DiscountCurve"))
            or float_ref == discount_ref):
        raise UnsupportedInputError("fixed-float helper currency or curve roles are inconsistent")
    spot = _spot_for(selected_spots, _one(segment, "SpotRate"))
    spot_parts = spot.quote_id.split("/")
    if (len(spot_parts) != 4 or spot_parts[:2] != ["FX", "RATE"]
            or tuple(item.upper() for item in spot_parts[2:]) != (float_currency, fixed_currency)
            or spot.pair != float_currency + fixed_currency):
        raise UnsupportedInputError(
            "fixed-float helper FX quote must be quoted from float to fixed currency")
    fx_conventions = [node for node in conventions.findall("./FX")
                      if ((node.findtext("./SourceCurrency") or "").strip().upper(),
                          (node.findtext("./TargetCurrency") or "").strip().upper())
                      == (float_currency, fixed_currency)]
    if len(fx_conventions) != 1:
        raise UnsupportedInputError("fixed-float helper FX settlement convention is missing or ambiguous")
    fx_convention = fx_conventions[0]
    fx_days = int(_one(fx_convention, "SpotDays"))
    if fx_days < 0:
        raise UnsupportedInputError("fixed-float helper FX spot lag is invalid")
    fx_calendar = _curve_calendar(_one(fx_convention, "AdvanceCalendar"))
    if fx_calendar is None:
        raise UnsupportedInputError("fixed-float helper FX convention has no calendar")

    settlement_days = int(_one(convention, "SettlementDays"))
    if settlement_days < 0:
        raise UnsupportedInputError("fixed-float helper settlement lag is invalid")
    settlement_calendar = _curve_calendar(_one(convention, "SettlementCalendar"))
    if settlement_calendar is None:
        raise UnsupportedInputError("fixed-float helper convention has no settlement calendar")
    fixed_frequency = _frequency(_one(convention, "FixedFrequency"))
    fixed_schedule_convention = _bday(_one(convention, "FixedConvention"))
    payment_convention = _bday(_one(convention, "SettlementConvention"))
    fixed_day_counter = _day_counter(_one(convention, "FixedDayCounter"))
    expected_frequency_period = ql.Period(fixed_frequency)

    quotes: list[FixedFloatCCSQuote] = []
    for quote_node in segment.findall("./Quotes/Quote"):
        quote_key = (quote_node.text or "").strip()
        fields = quote_key.split("/")
        if (len(fields) != 7 or fields[:2] != ["CC_FIX_FLOAT_SWAP", "RATE"]
                or fields[2].upper() != float_currency
                or _period(fields[3]) != index.tenor()
                or fields[4].upper() != fixed_currency
                or _period(fields[5]) != expected_frequency_period
                or quote_key not in quote_values):
            raise UnsupportedInputError(
                f"fixed-float helper quote {quote_key!r} disagrees with its resolved source terms")
        tenor = _period(fields[6])
        if tenor.length() <= 0:
            raise UnsupportedInputError(f"fixed-float helper quote {quote_key!r} has invalid tenor")
        quotes.append(FixedFloatCCSQuote(quote_key, tenor, quote_values[quote_key]))
    if not quotes:
        raise UnsupportedInputError("fixed-float helper segment has no selected quote pillars")

    with index_history(index, fixing_values):
        built = bootstrap_fixed_float_ccs_curve(
            curve_id=curve_id, asof=ql.Date.from_date(asof), quotes=tuple(quotes),
            spot=spot.value, fixed_currency=fixed_currency, float_currency=float_currency,
            fixed_frequency=fixed_frequency, fixed_day_counter=fixed_day_counter,
            fixed_convention=fixed_schedule_convention,
            payment_convention=payment_convention,
            payment_calendar=settlement_calendar, settlement_days=settlement_days,
            float_index=index, float_projection_curve=projection_curve,
            float_discount_curve=discount_curve, curve_day_counter=day_counter,
            base_currency=currency.upper(), fx_spot_settlement_days=fx_days,
            fx_spot_calendar=fx_calendar,
        )
    if not extrapolate:
        built.curve.enableExtrapolation(False)
    pillars = tuple(HelperPillar(
        quote.quote_key, quote.rate, pillar, implied, implied - quote.rate,
    ) for quote, pillar, implied in zip(
        quotes, built.pillars, built.implied_quotes, strict=True))
    if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
        raise ArithmeticError("fixed-float source curve failed quote repricing")
    if cashflows is not None:
        cashflows.extend(built.helper_cashflows)
    return built.curve, pillars
