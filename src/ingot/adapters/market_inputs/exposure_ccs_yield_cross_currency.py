"""Source-configured FX-forward and cross-currency basis curve recipes."""
from __future__ import annotations

from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import _one
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_basis import (
    _basis_quote_curve,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency_fx import (
    _source_curve, _spot_for,
)
from ingot.errors import UnsupportedInputError
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


def build_ccs_cross_currency_curve(
    *, curve_node: ET.Element, conventions: ET.Element, quote_values: Mapping[str, float],
    currency: str, curve_id: str, asof: date, day_counter: ql.DayCounter,
    extrapolate: bool, available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    cashflows: list[RateHelperCashflowGroup] | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    segments = curve_node.findall("./Segments/*")
    if not segments or any(segment.tag != "CrossCurrency" for segment in segments):
        raise UnsupportedInputError(
            "selected cross-currency recipe cannot mix domestic and cross-currency segments")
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


__all__ = ["build_ccs_cross_currency_curve"]
