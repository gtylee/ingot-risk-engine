"""Source-bound QuantLib recipes for selected CCS yield curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _day_counter
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import (
    _basis_helper, _curve_reference, _deposit_helper, _deposit_index_and_terms, _fra_helper, _ois_helper,
    _convention, _one, _term_index,
    _swap_helper,
)
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.ore_helper_policy import source_helper_policy
from ingot.adapters.ore_curve_quotes import resolve_quote_key_fields
from ingot.market_builders.helper_pillars import HelperPillarPolicy, select_helper_groups
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_cross_currency import (
    build_ccs_cross_currency_curve,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_basis_two import (
    build_ccs_tenor_basis_two_curve,
)
from ingot.adapters.market_inputs.exposure_ccs_yield_bma import (
    build_ccs_bma_basis_curve,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup, rate_helper_cashflows


@dataclass(frozen=True, slots=True)
class CcsYieldRecipe:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()


def _read_quotes(path: Path, asof: date, required: set[str], optional: set[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise UnsupportedInputError("selected CCS curve quote file is unavailable") from exc
    selected = required | optional
    for line in lines:
        fields = line.partition("#")[0].split()
        if len(fields) < 2 or fields[1] not in selected:
            continue
        if len(fields) != 3 or fields[0] != asof.strftime("%Y%m%d") or fields[1] in values:
            raise UnsupportedInputError(
                f"selected curve quote {fields[1]!r} is malformed, duplicated or wrong-dated")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError(f"selected curve quote {fields[1]!r} is invalid") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"selected curve quote {fields[1]!r} is nonfinite")
        values[fields[1]] = value
    missing = required - values.keys()
    if missing:
        raise UnsupportedInputError(f"missing selected CCS curve quote {sorted(missing)[0]!r}")
    return values


def _build_ccs_source_yield_curve_impl(
    *, reference: str, asof: date, curve_config_file: Path,
    conventions_file: Path, market_file: Path,
    fixings_file: Path | None,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    capture_cashflows: bool = False,
    at_par_coupons: bool = True,
) -> CcsYieldRecipe:
    """Build supported selected raw Deposit/OIS/FRA/Swap/TenorBasis curves.

    Raise an explicit source-recipe reason for a selected curve containing a
    different instrument segment; no partial curve is bootstrapped.
    """
    fields = reference.split("/")
    if len(fields) != 3 or fields[0] != "Yield":
        raise UnsupportedInputError(f"invalid selected Yield reference {reference!r}")
    currency, curve_id = fields[1].upper(), fields[2]
    try:
        root = ET.parse(curve_config_file).getroot()
        conventions = ET.parse(conventions_file).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError("selected CCS curve configuration is unavailable or invalid") from exc
    configs = [node for node in root.findall("./YieldCurves/YieldCurve")
               if (node.findtext("./CurveId") or "").strip() == curve_id]
    if len(configs) != 1:
        raise UnsupportedInputError(f"selected curve {curve_id!r} is missing or duplicated")
    curve_node = configs[0]
    if (curve_node.findtext("./Currency") or "").strip().upper() != currency:
        raise UnsupportedInputError(f"selected curve {curve_id!r} currency differs from its Yield reference")
    segments = curve_node.findall("./Segments/*")
    if any((segment.findtext("Type") or "").strip()=="Average OIS" for segment in segments):
        # Composite quote pairs and distinct overnight/fixed geometries
        # are handled by the shared typed source builder, not a partial
        # conventional curve that silently drops the composite strip.
        from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
        discount_id=(curve_node.findtext("DiscountCurve") or "").strip()
        dependency={}
        if discount_id and discount_id!=curve_id:
            selected_discount=available_curves.get(_curve_reference(currency,discount_id))
            if selected_discount is not None:
                dependency[discount_id]=selected_discount
        closure=build_ore_helper_curve(
            asof=asof,curve_id=curve_id,curve_config_file=curve_config_file,
            conventions_file=conventions_file,market_file=market_file,
            dependency_curves=dependency,capture_cashflows=capture_cashflows)
        return CcsYieldRecipe(closure.curve,closure.pillars,closure.cashflows)
    has_cross_currency = any(segment.tag == "CrossCurrency" for segment in segments)
    supported = ({"FX Forward", "Cross Currency Basis Swap"} if has_cross_currency else
                 {"Deposit", "OIS", "FRA", "Swap", "Future", "Tenor Basis Swap",
                  "Tenor Basis Two Swaps", "BMA Basis Swap"})
    for segment in segments:
        allowed_containers = {"CrossCurrency"} if has_cross_currency else {"Simple", "TenorBasis"}
        if segment.tag not in allowed_containers:
            raise UnsupportedInputError(
                f"selected curve {curve_id!r} has unsupported segment container {segment.tag!r}")
        segment_type = (segment.findtext("./Type") or "").strip()
        if segment_type not in supported:
            raise UnsupportedInputError(
                f"selected curve {curve_id!r} has unsupported segment {segment_type!r}")
    if not segments:
        raise UnsupportedInputError(f"selected curve {curve_id!r} has no helper segments")
    interpolation = (curve_node.findtext("./InterpolationMethod") or "LogLinear").strip()
    variable = (curve_node.findtext("./InterpolationVariable") or "Discount").strip()
    if interpolation.casefold() != "loglinear" or variable.casefold() != "discount":
        raise UnsupportedInputError(
            f"selected curve {curve_id!r} requires unsupported {variable}/{interpolation} interpolation")

    selected_quotes: dict[str, bool] = {}
    for segment in segments:
        quote_nodes = segment.findall("./Quotes/Quote")
        if not quote_nodes:
            continue
        for quote_node in quote_nodes:
            quote_id = (quote_node.text or "").strip()
            optional = quote_node.get("optional", "false").strip().casefold()
            if (not quote_id or optional not in {"true", "false"}
                    or quote_id in selected_quotes):
                raise UnsupportedInputError(f"selected curve {curve_id!r} has an invalid quote declaration")
            selected_quotes[quote_id] = optional == "true"
    required = {key for key, optional in selected_quotes.items() if not optional}
    optional = set(selected_quotes) - required
    quote_values = _read_quotes(market_file, asof, required, optional)
    if not quote_values:
        raise UnsupportedInputError(f"selected curve {curve_id!r} has no available helper quotes")

    segment_types = {(segment.findtext("./Type") or "").strip() for segment in segments}
    policies = tuple(source_helper_policy(segment) for segment in segments)
    if segment_types & {"Tenor Basis Two Swaps", "BMA Basis Swap", "FX Forward",
                        "Cross Currency Basis Swap"}:
        if any(policy != HelperPillarPolicy() for policy in policies):
            raise UnsupportedInputError("specialized curve recipe has unsupported explicit pillar policy")
        if not at_par_coupons:
            raise UnsupportedInputError("specialized source curve requires at-par coupon mode")
    if "Tenor Basis Two Swaps" in segment_types:
        if segment_types != {"Deposit", "Tenor Basis Two Swaps"}:
            raise UnsupportedInputError(
                "tenor-basis-two selected curve may contain only deposit and basis segments")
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
        return CcsYieldRecipe(curve, pillars, tuple(cashflows or ()))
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
        curve, pillars = build_ccs_bma_basis_curve(
            curve_node=curve_node, conventions=conventions, quote_values=quote_values,
            currency=currency, curve_id=curve_id, asof=asof,
            day_counter=day_counter, extrapolate=extrapolation in {"true", "yes", "1", "y"},
            available_curves=available_curves, fixings_file=fixings_file,
            cashflows=cashflows,
        )
        return CcsYieldRecipe(curve, pillars, tuple(cashflows or ()))

    if any(segment.tag == "CrossCurrency" for segment in segments):
        day_counter = _day_counter(
            (curve_node.findtext("./YieldCurveDayCounter") or "A365").strip())
        extrapolation = (curve_node.findtext("./Extrapolation") or "true").strip().casefold()
        if extrapolation not in {"true", "yes", "1", "y", "false", "no", "0", "n"}:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has invalid Extrapolation")
        cashflows = [] if capture_cashflows else None
        curve, pillars = build_ccs_cross_currency_curve(
            curve_node=curve_node, conventions=conventions, quote_values=quote_values,
            currency=currency, curve_id=curve_id, asof=asof, day_counter=day_counter,
            extrapolate=extrapolation in {"true", "yes", "1", "y"},
            available_curves=available_curves, selected_spots=selected_spots,
            cashflows=cashflows,
        )
        return CcsYieldRecipe(curve, pillars, tuple(cashflows or ()))

    discount_id = (curve_node.findtext("./DiscountCurve") or "").strip()
    # Use the same typed subperiod scalar closure, not an independent CCS
    # approximation or a vanilla helper with a changed floating frequency.
    if "Future" in segment_types or any(segment.findtext("Type") == "Swap" and
           (_convention(conventions, "Swap", _one(segment, "Conventions"))
            .findtext("FloatFrequency") or "").strip() for segment in segments):
        from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
        dependencies = {}
        if discount_id and discount_id != curve_id:
            reference = _curve_reference(currency, discount_id)
            if reference not in available_curves:
                raise UnsupportedInputError(f"subperiod swap requires built discount curve {reference!r}")
            dependencies[discount_id] = available_curves[reference]
        closure = build_ore_helper_curve(
            asof=asof, curve_id=curve_id, curve_config_file=curve_config_file,
            conventions_file=conventions_file, market_file=market_file,
            dependency_curves=dependencies, capture_cashflows=capture_cashflows,
            at_par_coupons=at_par_coupons, fixings_file=fixings_file,
        )
        return CcsYieldRecipe(closure.curve, closure.pillars, closure.cashflows)
    discount_curve = None
    if discount_id and discount_id != curve_id:
        discount_reference = _curve_reference(currency, discount_id)
        selected_discount = available_curves.get(discount_reference)
        if selected_discount is None:
            raise UnsupportedInputError(f"selected curve requires built discount curve {discount_reference!r}")
        discount_curve = ql.YieldTermStructureHandle(selected_discount)

    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    settings.evaluationDate = ql.Date.from_date(asof)
    try:
        forward = ql.RelinkableYieldTermStructureHandle()
        groups = []
        for segment, policy in zip(segments, policies, strict=True):
            helpers: list[tuple[str, float, ql.RateHelper, ql.IborIndex | None]] = []
            segment_type = (segment.findtext("./Type") or "").strip()
            projection = (segment.findtext("./ProjectionCurve") or "").strip()
            if segment_type == "Swap" and projection not in {"", curve_id}:
                raise UnsupportedInputError("term swap helper cannot solve an external projection role")
            for quote_node in segment.findall("./Quotes/Quote"):
                quote_id = (quote_node.text or "").strip()
                if quote_id not in quote_values:
                    continue
                value = quote_values[quote_id]
                if segment_type in {"Deposit", "FRA", "Swap", "Tenor Basis Swap"}:
                    resolve_quote_key_fields(quote_id, segment_type, curve_id, currency)
                index_hint = None
                if segment_type == "Deposit":
                    helper = _deposit_helper(segment, conventions, quote_id, value, forward)
                    if capture_cashflows:
                        index_hint, _, _ = _deposit_index_and_terms(
                            segment, conventions, quote_id, value, forward)
                elif segment_type == "OIS":
                    helper = _ois_helper(
                        segment, conventions, quote_id, value, asof=asof,
                        curve_id=curve_id, currency=currency, discount_id=discount_id,
                        available_curves=available_curves,
                    )
                elif segment_type == "FRA":
                    helper = _fra_helper(segment, conventions, quote_id, value, forward)
                    if capture_cashflows:
                        index_hint = _term_index(_one(
                            _convention(conventions, "FRA", _one(segment, "Conventions")), "Index"),
                            forward, conventions=conventions)
                elif segment_type == "Swap":
                    if discount_curve is None:
                        if discount_id in {"", curve_id}:
                            discount_curve = ql.YieldTermStructureHandle()
                        else:
                            raise UnsupportedInputError(
                                f"selected swap curve {curve_id!r} has no discount curve binding")
                    helper = _swap_helper(
                        segment, conventions, quote_id, value, forward, discount_curve,
                        at_par_coupons=at_par_coupons)
                else:
                    if discount_curve is None:
                        raise UnsupportedInputError(
                            f"selected tenor-basis curve {curve_id!r} has no discount curve binding")
                    helper = _basis_helper(
                        segment, conventions, quote_id, value, curve_id, currency,
                        forward, available_curves, discount_curve, at_par_coupons=at_par_coupons,
                    )
                helpers.append((quote_id, value, helper, index_hint))
            groups.append((policy, helpers))
        helpers = select_helper_groups(groups)
        if not helpers:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has no available helper quotes")
        day_counter = _day_counter(
            (curve_node.findtext("./YieldCurveDayCounter") or "A365").strip())
        curve = ql.PiecewiseLogLinearDiscount(
            ql.Date.from_date(asof), [helper for _, _, helper, _ in helpers], day_counter)
        extrapolate = (curve_node.findtext("./Extrapolation") or "true").strip().casefold()
        if extrapolate in {"true", "yes", "1", "y"}:
            curve.enableExtrapolation()
        elif extrapolate not in {"false", "no", "0", "n"}:
            raise UnsupportedInputError(f"selected curve {curve_id!r} has invalid Extrapolation")
        forward.linkTo(curve)
        curve.discount(curve.maxDate())
        pillars = []
        cashflows = []
        for quote_id, value, helper, index_hint in helpers:
            implied = float(helper.impliedQuote())
            maturity = helper.pillarDate()
            pillars.append(HelperPillar(
                quote_id, value,
                date(maturity.year(), maturity.month(), maturity.dayOfMonth()),
                implied, implied - value,
            ))
            if capture_cashflows:
                snapshot = rate_helper_cashflows(
                    curve_id, quote_id, value, helper, index_hint,
                    asof=ql.Date.from_date(asof), curve=curve,
                    discount_curve=selected_discount if discount_id and discount_id != curve_id else curve,
                    base_currency=currency,
                )
                if snapshot is not None:
                    cashflows.append(snapshot)
        if any(abs(pillar.residual) > 1e-8 for pillar in pillars):
            raise ArithmeticError(f"selected CCS curve {curve_id!r} failed quote repricing")
        nodes = DiscountCurveNodes.from_quantlib(
            tuple(curve.dates()),
            tuple(float(curve.discount(day)) for day in curve.dates()),
        )
        return CcsYieldRecipe(
            nodes.to_quantlib(day_counter, extrapolate=extrapolate in {"true", "yes", "1", "y"}),
            tuple(pillars), tuple(cashflows),
        )
    finally:
        settings.evaluationDate = previous_date


def build_ccs_source_yield_curve(
    *, reference: str, asof: date, curve_config_file: Path,
    conventions_file: Path, market_file: Path,
    fixings_file: Path | None = None,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot] | None = None,
    capture_cashflows: bool = False,
    at_par_coupons: bool = True,
) -> CcsYieldRecipe:
    with source_curve_ql_state(asof, at_par_coupons=at_par_coupons):
        return _build_ccs_source_yield_curve_impl(
            reference=reference, asof=asof, curve_config_file=curve_config_file,
            conventions_file=conventions_file, market_file=market_file,
            fixings_file=fixings_file,
            available_curves=available_curves,
            selected_spots=selected_spots or {}, capture_cashflows=capture_cashflows,
            at_par_coupons=at_par_coupons,
        )


__all__ = ["CcsYieldRecipe", "build_ccs_source_yield_curve"]
