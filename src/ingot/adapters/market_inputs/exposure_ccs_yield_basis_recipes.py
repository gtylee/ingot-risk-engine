"""Selected tenor-basis and BMA CCS yield-curve recipe branches."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.adapters.market_inputs.exposure_ccs_yield_currency_fields import (
    bma_basis_currency_fields, tenor_basis_two_currency_fields,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _convention, _curve_reference, _one,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_types import CcsYieldRecipe
from ingot.adapters.market_inputs.exposure_ccs_yield_bma import build_ccs_bma_basis_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_basis_two import (
    build_ccs_tenor_basis_two_curve,
)
from ingot.market.ql_conventions import _day_counter


def build_ccs_yield_basis_recipe(
    *, reference: str, asof: date, curve_node: ET.Element, conventions: ET.Element,
    segments: list[ET.Element], segment_types: set[str], currency: str, curve_id: str,
    curve_config_file: Path, conventions_file: Path,
    fixings_file: Path | None, fixing_selection, available_curves: Mapping[str, ql.YieldTermStructure],
    quote_values: Mapping[str, float], capture_cashflows: bool,
) -> CcsYieldRecipe | None:
    if "Tenor Basis Two Swaps" in segment_types:
        if segment_types not in (
            {"Deposit", "Tenor Basis Two Swaps"},
            {"Deposit", "FRA", "Tenor Basis Two Swaps"},
        ):
            raise UnsupportedInputError(
                "tenor-basis-two selected curve requires deposits and basis, with optional FRAs")
        day_counter = _day_counter(
            (curve_node.findtext("./YieldCurveDayCounter") or "A365").strip())
        extrapolation = (curve_node.findtext("./Extrapolation") or "true").strip().casefold()
        if extrapolation not in {"true", "yes", "1", "y", "false", "no", "0", "n"}:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has invalid Extrapolation")
        cashflows = [] if capture_cashflows else None
        curve, pillars = build_ccs_tenor_basis_two_curve(
            curve_node=curve_node, conventions=conventions, quote_values=quote_values,
            currency=currency, curve_id=curve_id, asof=asof,
            day_counter=day_counter, extrapolate=extrapolation in {"true", "yes", "1", "y"},
            available_curves=available_curves, cashflows=cashflows,
        )
        segment = next(segment for segment in segments
                       if (segment.findtext("./Type") or "").strip()
                       == "Tenor Basis Two Swaps")
        convention_id = _one(segment, "Conventions")
        convention = _convention(conventions, "TenorBasisTwoSwap", convention_id)
        long_projection_id = _one(segment, "ProjectionCurvePay", optional=True) or curve_id
        short_projection_id = _one(segment, "ProjectionCurveReceive", optional=True) or curve_id
        long_dependency = (_curve_reference(currency, long_projection_id)
                           if long_projection_id != curve_id else reference)
        short_dependency = (_curve_reference(currency, short_projection_id)
                            if short_projection_id != curve_id else reference)
        discount_id = (curve_node.findtext("./DiscountCurve") or "").strip()
        fields = tenor_basis_two_currency_fields(
            output_reference=reference, curve_node=curve_node, segment=segment,
            convention=convention, currency=currency,
            curve_config_file=curve_config_file, conventions_file=conventions_file,
            convention_id=convention_id,
            quote_ids=tuple((item.text or "").strip()
                            for item in segment.findall("./Quotes/Quote")),
            discount_id=discount_id, long_projection_id=long_projection_id,
            short_projection_id=short_projection_id, long_dependency=long_dependency,
            short_dependency=short_dependency,
            long_index=_one(convention, "LongIndex"),
            short_index=_one(convention, "ShortIndex"),
        )
        return CcsYieldRecipe(curve, pillars, tuple(cashflows or ()), fields)

    if "BMA Basis Swap" in segment_types:
        if segment_types != {"BMA Basis Swap"}:
            raise UnsupportedInputError("BMA selected curve cannot mix helper segment types")
        if fixings_file is None:
            raise UnsupportedInputError(
                "BMA recipe requires the source fixingDataFile to price its first Ibor coupon")
        day_counter = _day_counter(
            (curve_node.findtext("./YieldCurveDayCounter") or "A365").strip())
        extrapolation = (curve_node.findtext("./Extrapolation") or "true").strip().casefold()
        if extrapolation not in {"true", "yes", "1", "y", "false", "no", "0", "n"}:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has invalid Extrapolation")
        cashflows = [] if capture_cashflows else None
        fixing_args = ({"fixing_selection": fixing_selection}
                       if fixing_selection is not None else {})
        curve, pillars = build_ccs_bma_basis_curve(
            curve_node=curve_node, conventions=conventions, quote_values=quote_values,
            currency=currency, curve_id=curve_id, asof=asof,
            day_counter=day_counter, extrapolate=extrapolation in {"true", "yes", "1", "y"},
            available_curves=available_curves, fixings_file=fixings_file,
            cashflows=cashflows, **fixing_args,
        )
        segment = segments[0]
        convention_id = _one(segment, "Conventions")
        convention = _convention(conventions, "BMABasisSwap", convention_id)
        projection_id = _one(segment, "ProjectionCurve")
        discount_id = (curve_node.findtext("./DiscountCurve") or "").strip()
        projection_reference = _curve_reference(currency, projection_id)
        fields = bma_basis_currency_fields(
            output_reference=reference, curve_node=curve_node, segment=segment,
            convention=convention, currency=currency,
            curve_config_file=curve_config_file, conventions_file=conventions_file,
            convention_id=convention_id,
            quote_ids=tuple((item.text or "").strip()
                            for item in segment.findall("./Quotes/Quote")),
            discount_id=discount_id, projection_id=projection_id,
            projection_reference=projection_reference,
            bma_index=_one(convention, "BMAIndex"),
            index_name=_one(convention, "Index"),
        )
        return CcsYieldRecipe(curve, pillars, tuple(cashflows or ()), fields)
    return None


__all__ = ["build_ccs_yield_basis_recipe"]
