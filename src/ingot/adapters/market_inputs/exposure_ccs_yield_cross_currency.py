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
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fixed_float import (
    _fixed_float_curve,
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
from ingot.adapters.market_inputs.ore_helper_fixings import (
    fixing_policy_request, index_history, selected_index_fixings,
)
from ingot.domain.fixings import FixingSelection


def build_ccs_cross_currency_curve(
    *, curve_node: ET.Element, conventions: ET.Element, quote_values: Mapping[str, float],
    currency: str, curve_id: str, asof: date, day_counter: ql.DayCounter,
    extrapolate: bool, available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
    fixings_file: Path | None = None,
    fixing_selection: FixingSelection | None = None,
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
            fixing_selection=fixing_selection,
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
                fixing_selection=fixing_selection,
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
                fixing_selection=fixing_selection,
            )
            all_pillars.extend(pillars)
        else:
            raise UnsupportedInputError(
                f"selected cross-currency curve segment {segment_type!r} is unsupported")
    if curve is None or not all_pillars:
        raise UnsupportedInputError("selected cross-currency curve has no supported quote pillars")
    return curve, tuple(all_pillars)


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
    fixing_selection: FixingSelection | None = None,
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
    source_request = fixing_policy_request(
        fixing_selection, curve_config_file=curve_config_file,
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
        extrapolate=extrapolate, fixing_selection=fixing_selection,
    )
    pillars = (*fx_pillars, *(HelperPillar(
        item.key, item.quote, item.maturity, item.implied_quote, item.residual,
    ) for item in resettable_pillars))
    return fx_curve, tuple(pillars)


__all__ = ["build_ccs_cross_currency_curve"]
