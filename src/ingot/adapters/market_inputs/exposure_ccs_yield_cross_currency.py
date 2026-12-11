"""Source-configured FX-forward and cross-currency basis curve recipes."""
from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _curve_calendar, _curve_reference, _day_counter, _frequency, _one,
    _term_index, validate_inccy_discount_reference,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_basis import (
    _basis_quote_curve,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import (
    _required_curve, _source_curve, _spot_for,
)
from ingot.errors import UnsupportedInputError
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.risk_inputs.ore_cross_currency_declarations import ConfiguredCrossCurrencySegment
from ingot.adapters.risk_inputs.ore_cross_currency_curve import build_cross_currency_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _convention
from ingot.market_builders.fixed_float_cross_currency import (
    FixedFloatCCSQuote, bootstrap_fixed_float_ccs_curve,
)
from ingot.market.ql_conventions import _period, _bday


def build_ccs_cross_currency_curve(
    *, curve_node: ET.Element, conventions: ET.Element, quote_values: Mapping[str, float],
    currency: str, curve_id: str, asof: date, day_counter: ql.DayCounter,
    extrapolate: bool, available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
    fixings_file: Path | None = None,
    curve_config_file=None,
    curve_config_root: ET.Element | None = None,
    conventions_file=None,
    cashflows: list[RateHelperCashflowGroup] | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    segments = curve_node.findall("./Segments/*")
    if not segments or any(segment.tag != "CrossCurrency" for segment in segments):
        raise UnsupportedInputError(
            "selected cross-currency recipe cannot mix domestic and cross-currency segments")
    fx_segments = [segment for segment in segments if _one(segment, "Type") == "FX Forward"]
    basis_segments = [segment for segment in segments
                      if _one(segment, "Type") == "Cross Currency Basis Swap"]
    fixed_float_segments = [segment for segment in segments
                            if _one(segment, "Type") == "Cross Currency Fix Float Swap"]
    if fixed_float_segments:
        if len(segments) != 1 or len(fixed_float_segments) != 1:
            raise UnsupportedInputError(
                "fixed-float cross-currency curve cannot mix helper segment types")
        return _fixed_float_curve(
            segment=fixed_float_segments[0], conventions=conventions,
            quote_values=quote_values, currency=currency, curve_id=curve_id,
            asof=asof, day_counter=day_counter, extrapolate=extrapolate,
            available_curves=available_curves, selected_spots=selected_spots,
            fixings_file=fixings_file,
            cashflows=cashflows,
        )
    if len(fx_segments) == len(basis_segments) == 1:
        fx_segment, basis_segment = fx_segments[0], basis_segments[0]
        fx_convention_id = _one(fx_segment, "Conventions")
        basis_convention_id = _one(basis_segment, "Conventions")
        basis_convention = _convention(conventions, "CrossCurrencyBasis", basis_convention_id)
        if (_one(basis_convention, "IsResettable", optional=True) or "N").casefold() in {
                "y", "yes", "true", "1"}:
            if (_one(basis_convention, "FlatIndexIsResettable", optional=True) or "N").casefold() not in {
                    "y", "yes", "true", "1"}:
                raise UnsupportedInputError(
                    "resettable cross-currency basis requires a resettable flat index")
            if curve_config_file is None or conventions_file is None:
                raise UnsupportedInputError("resettable cross-currency recipe needs selected source files")
            return _build_resettable_curve(
                curve_node=curve_node, conventions=conventions,
                quote_values=quote_values, currency=currency, curve_id=curve_id,
                asof=asof, day_counter=day_counter, extrapolate=extrapolate,
                available_curves=available_curves, fx_segment=fx_segment,
                basis_segment=basis_segment, fx_convention_id=fx_convention_id,
                basis_convention_id=basis_convention_id,
                selected_spots=selected_spots,
                native_discount_references=native_discount_references or {},
                curve_config_file=curve_config_file, conventions_file=conventions_file,
            )
    curve = None
    all_pillars: list[HelperPillar] = []
    selected_spot = None
    fx_convention = None
    for segment in segments:
        segment_type = (_one(segment, "Type")).strip()
        if segment_type == "FX Forward":
            if curve is not None:
                raise UnsupportedInputError("multiple selected FX-forward segments are unsupported")
            curve, pillars, selected_spot, fx_convention = _source_curve(
                segment=segment, conventions=conventions, currency=currency, asof=asof,
                day_counter=day_counter, extrapolate=extrapolate, quote_values=quote_values,
                available_curves=available_curves, selected_spots=selected_spots,
                native_discount_references=native_discount_references,
                curve_config_root=curve_config_root,
                cashflows=cashflows, curve_id=curve_id,
            )
            all_pillars.extend(pillars)
        elif segment_type == "Cross Currency Basis Swap":
            if curve is None or selected_spot is None or fx_convention is None:
                raise UnsupportedInputError("cross-currency basis segment must follow FX-forward pillars")
            basis_spot = _spot_for(selected_spots, _one(segment, "SpotRate"))
            if basis_spot != selected_spot:
                raise UnsupportedInputError(
                    "cross-currency basis FX spot differs from its forward segment")
            curve, pillars = _basis_quote_curve(
                segment=segment, conventions=conventions, currency=currency,
                curve_id=curve_id, asof=asof, day_counter=day_counter,
                extrapolate=extrapolate, quote_values=quote_values, curve=curve,
                available_curves=available_curves, selected_spots=selected_spots,
                spot=selected_spot, fx_convention=fx_convention, cashflows=cashflows,
            )
            all_pillars.extend(pillars)
        else:
            raise UnsupportedInputError(
                f"selected cross-currency curve segment {segment_type!r} is unsupported")
    if curve is None or not all_pillars:
        raise UnsupportedInputError("selected cross-currency curve has no supported quote pillars")
    return curve, tuple(all_pillars)


def _fixed_float_curve(
    *, segment: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    fixings_file: Path | None,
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
    if fixings_file is not None:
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
            index.addFixing(ql.Date.from_date(fixing_date), fixing_value, True)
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


def _build_resettable_curve(
    *, curve_node: ET.Element, conventions: ET.Element,
    quote_values: Mapping[str, float], currency: str, curve_id: str,
    asof: date, day_counter: ql.DayCounter, extrapolate: bool,
    available_curves: Mapping[str, ql.YieldTermStructure],
    fx_segment: ET.Element, basis_segment: ET.Element,
    fx_convention_id: str, basis_convention_id: str,
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str],
    curve_config_file, conventions_file,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Use the shared resettable basis kernel for the source-selected roles."""
    from ingot.adapters.ore_curve_inputs import resolve_curve_specs

    def config_fields(tag: str, identifier: str) -> dict[str, str]:
        node = _convention(conventions, tag, identifier)
        return {child.tag: (child.text or "").strip() for child in node}

    fx_fields = config_fields("FX", fx_convention_id)
    source = fx_fields.get("SourceCurrency", "").upper()
    target = fx_fields.get("TargetCurrency", "").upper()
    if currency.upper() not in {source, target}:
        raise UnsupportedInputError("selected FX-forward currencies do not include its Yield currency")
    known_currency = target if currency.upper() == source else source
    fx_discount_id = _one(fx_segment, "DiscountCurve", optional=True)
    root = ET.parse(curve_config_file).getroot()
    if not fx_discount_id:
        native_reference = native_discount_references.get(known_currency)
        if not native_reference:
            raise UnsupportedInputError(
                f"selected FX-forward curve requires the {known_currency} inCcy discount curve")
        validate_inccy_discount_reference(known_currency, native_reference, root)
        fx_discount_id = native_reference.rsplit("/", 1)[-1]
    validate_inccy_discount_reference(
        known_currency, _curve_reference(known_currency, fx_discount_id), root)
    basis_discount_id = _one(basis_segment, "DiscountCurve", optional=True)
    if not basis_discount_id:
        native_reference = native_discount_references.get(known_currency)
        if not native_reference:
            raise UnsupportedInputError(
                f"selected basis curve requires the {known_currency} inCcy discount curve")
        validate_inccy_discount_reference(known_currency, native_reference, root)
        basis_discount_id = native_reference.rsplit("/", 1)[-1]
    validate_inccy_discount_reference(
        known_currency, _curve_reference(known_currency, basis_discount_id), root)
    if (curve_node.findtext("./DiscountCurve") or "").strip() not in {"", curve_id}:
        raise UnsupportedInputError("resettable basis requires a self-discounting calibrated curve")
    # The selected FX discount is already a source-built curve. Its recipe
    # may be an IborFallback or another non-helper type; parsing it again as
    # a projection helper spec loses that source role. Only the explicitly
    # selected projection curves need index convention overrides here.
    selected_ids = {
        _one(basis_segment, "ProjectionCurveDomestic"),
        _one(basis_segment, "ProjectionCurveForeign"),
    }
    source_request = SimpleNamespace(curve_config_file=curve_config_file,
                                     conventions_file=conventions_file)
    selected_specs = resolve_curve_specs(source_request, selected_ids)
    curve_currencies = {}
    # The full configured mapping is needed to validate both sides of the FX
    # pair; roles and dependencies still supply the actual curve objects.
    for node in root.findall("./YieldCurves/YieldCurve"):
        configured_id = (node.findtext("./CurveId") or "").strip()
        configured_currency = (node.findtext("./Currency") or "").strip().upper()
        if configured_id and configured_currency:
            curve_currencies[configured_id] = configured_currency

    fx = ConfiguredCrossCurrencySegment(
        "FX Forward", fx_convention_id,
        tuple((item.text or "").strip() for item in fx_segment.findall("./Quotes/Quote")),
        fx_discount_id, _one(fx_segment, "SpotRate"),
    )
    basis = ConfiguredCrossCurrencySegment(
        "Cross Currency Basis Swap", basis_convention_id,
        tuple((item.text or "").strip() for item in basis_segment.findall("./Quotes/Quote")),
        basis_discount_id, _one(basis_segment, "SpotRate"),
        _one(basis_segment, "ProjectionCurveDomestic"),
        _one(basis_segment, "ProjectionCurveForeign"),
    )
    dependencies = {
        identifier: available_curves[reference]
        for identifier in selected_ids | {fx_discount_id, basis_discount_id}
        if (reference := _curve_reference(curve_currencies[identifier], identifier))
        in available_curves
    }
    raw_quotes = dict(quote_values)
    selected_spot = _spot_for(selected_spots, _one(fx_segment, "SpotRate"))
    raw_quotes[selected_spot.quote_id] = selected_spot.value
    fx_curve, fx_pillars, resettable_pillars = build_cross_currency_curve(
        asof=asof, curve_id=curve_id, curve_currency=currency,
        fx_segment=fx, basis_segment=basis,
        fx_fields=config_fields("FX", fx_convention_id),
        basis_fields=config_fields("CrossCurrencyBasis", basis_convention_id),
        quote_values=raw_quotes, curve_currencies=curve_currencies,
        dependencies=dependencies, specs=selected_specs,
        day_counter_name=(curve_node.findtext("./YieldCurveDayCounter") or "A365").strip(),
        extrapolate=extrapolate,
    )
    pillars = (*fx_pillars, *(HelperPillar(
        item.key, item.quote, item.maturity, item.implied_quote, item.residual,
    ) for item in resettable_pillars))
    return fx_curve, tuple(pillars)


__all__ = ["build_ccs_cross_currency_curve"]
