"""ORE-selected CCS swaption instrument and curve binding helpers."""
from __future__ import annotations

from datetime import date, datetime
from hashlib import sha256
from math import isfinite, sqrt
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.model_inputs.calibration_request_types import FactorCalibrationRequest
from ingot.calibration.lgm.swaption import (
    compile_instrument, normal_vol_from_price, source_curve_digest,
)
from ingot.calibration.lgm.types import (
    SwaptionConvention, SwaptionModelProfile, SwaptionQuote,
)
from ingot.conventions.indices import make_index
from ingot.curve_views import ContinuousCurveView
from ingot.market_builders.quantlib_curve_mapping import (
    CurveRole, map_quantlib_yield_curve,
)
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions._xml_common import parse_period
from ingot.scenario_identity import canonical_day_counter


def _one(node: ET.Element, path: str, *, optional: bool = False) -> str | None:
    matches = node.findall(path)
    if optional and not matches:
        return None
    if len(matches) != 1 or (not optional and not (matches[0].text or "").strip()):
        raise ExposureCcsMarketError(f"{node.tag} requires one {path}")
    return (matches[0].text or "").strip()


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _canonical_fixed_day_counter(value: str) -> str:
    key = value.strip().upper().replace(" ", "")
    if key in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return "ACT/365F"
    if key in {"A360", "ACT/360", "ACTUAL/360"}:
        return "ACT/360"
    if key in {"30/360", "30U/360"}:
        return "30/360"
    if key in {"30/360(BONDBASIS)", "30/360BOND BASIS"}:
        return "30/360 BOND BASIS"
    raise ExposureCcsMarketError(f"unsupported selected swap fixed day counter {value!r}")


def _frequency_period(value: str) -> ql.Period:
    frequencies = {
        "ANNUAL": ql.Period(1, ql.Years),
        "SEMIANNUAL": ql.Period(6, ql.Months),
        "QUARTERLY": ql.Period(3, ql.Months),
        "MONTHLY": ql.Period(1, ql.Months),
    }
    try:
        return frequencies[value.strip().upper()]
    except KeyError as exc:
        raise ExposureCcsMarketError(f"unsupported selected swap fixed frequency {value!r}") from exc


def _business_day_convention(value: int) -> str:
    supported = {
        ql.Following: "Following",
        ql.ModifiedFollowing: "ModifiedFollowing",
        ql.Unadjusted: "Unadjusted",
    }
    try:
        return supported[value]
    except KeyError as exc:
        raise ExposureCcsMarketError("selected index uses an unsupported business-day convention") from exc


def _curve_view(curve: ql.YieldTermStructure, reference: str,
                source_hashes: tuple[tuple[str, str], ...], *,
                role: CurveRole) -> ContinuousCurveView:
    """Freeze the selected log-linear curve with the shared QuantLib mapper."""
    try:
        through_date = _pydate(curve.maxDate())
        source_digest = sha256(repr((reference, tuple(source_hashes))).encode()).hexdigest()
        mapping = map_quantlib_yield_curve(
            curve, role=role, through_date=through_date,
            source_identity=f"ore-ccs-calibration:{reference}:{source_digest}",
            allow_extrapolation=bool(curve.allowsExtrapolation()), jump_factors=(),
        )
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} cannot be frozen exactly: {exc}") from exc
    if mapping.snapshot.interpolation != "LogLinearDiscount":
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} is not log-linear discount")
    if mapping.snapshot.dated_values[-1][0] != through_date:
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} horizon differs from its final node")
    return mapping.view.source


def _select_swap_index_curve_group(market_root: ET.Element,
                                   role: ResolvedMarketRole) -> ET.Element:
    configuration = [node for node in market_root.findall("./Configuration")
                     if node.get("id") == role.selected_configuration]
    if len(configuration) != 1:
        raise ExposureCcsMarketError(
            f"selected market configuration {role.selected_configuration!r} is missing or duplicated")
    group_id = _one(configuration[0], "./SwapIndexCurvesId", optional=True) or "default"
    matches = [node for node in market_root.findall("./SwapIndexCurves")
               if node.get("id") == group_id]
    if not matches and group_id != "default":
        matches = [node for node in market_root.findall("./SwapIndexCurves")
                   if node.get("id") == "default"]
    if len(matches) != 1:
        raise ExposureCcsMarketError(f"selected SwapIndexCurves group {group_id!r} is missing or ambiguous")
    return matches[0]


def _swap_index_discount_reference(
    name: str, group: ET.Element, role: ResolvedMarketRole,
) -> str:
    matches = [node for node in group.findall("./SwapIndex") if node.get("name") == name]
    if len(matches) != 1:
        raise ExposureCcsMarketError(f"selected ORE swap index {name!r} is missing or duplicated")
    discounting_index = _one(matches[0], "./Discounting")
    mapping = role.objects.get("IndexForwardingCurves")
    if mapping is None or discounting_index not in mapping.values:
        raise ExposureCcsMarketError(
            f"selected swap-index discounting index {discounting_index!r} has no role curve")
    return mapping.values[discounting_index]


def _swap_terms(name: str, conventions_root: ET.Element) -> tuple[str, str, str]:
    swap_indices = [node for node in conventions_root.findall("./SwapIndex")
                    if _one(node, "./Id") == name]
    if len(swap_indices) != 1:
        raise ExposureCcsMarketError(f"selected ORE swap-index convention {name!r} is missing or duplicated")
    swap_id = _one(swap_indices[0], "./Conventions")
    swaps = [node for node in conventions_root.findall("./Swap")
             if _one(node, "./Id") == swap_id]
    if len(swaps) != 1:
        raise ExposureCcsMarketError(f"selected ORE swap convention {swap_id!r} is missing or duplicated")
    return (_one(swaps[0], "./Index"), _one(swaps[0], "./FixedFrequency"),
            _one(swaps[0], "./FixedDayCounter"))


def _period_years(period: ql.Period) -> float:
    if period.units() == ql.Years:
        return float(period.length())
    if period.units() == ql.Months:
        return period.length() / 12.0
    if period.units() == ql.Weeks:
        return period.length() * 7.0 / 365.0
    if period.units() == ql.Days:
        return period.length() / 365.0
    raise ExposureCcsMarketError("unsupported ORE swaption term unit")


def _instrument_for_target(
    request: FactorCalibrationRequest, target, surface, target_volatility: float,
    discount_curve: ContinuousCurveView, projection_curve: ContinuousCurveView,
    projection_curve_reference: str, convention_root: ET.Element, asof: date,
) :
    if target.term is None or target.strike_kind != "ATM":
        raise ExposureCcsMarketError(f"unsupported selected IR calibration target {request.factor}")
    short_name = surface.short_swap_index_base
    long_name = surface.swap_index_base
    short_tenor = _period_years(ql.Period(short_name.rsplit("-", 1)[-1]))
    term = parse_period(target.term.source)
    term_period = ql.Period(term.amount, {"D": ql.Days, "W": ql.Weeks,
                                           "M": ql.Months, "Y": ql.Years}[term.unit])
    rounded_term_years = int(_period_years(term_period) + 0.5)
    swap_index_name = long_name if rounded_term_years > short_tenor else short_name
    index_name, fixed_frequency, fixed_day_counter = _swap_terms(swap_index_name, convention_root)
    try:
        ql_index = make_index(index_name, forwarding_curve=ql.FlatForward(
            ql.Date.from_date(asof), 0.0, ql.Actual365Fixed()))
    except (ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(f"unsupported selected ORE floating index {index_name!r}") from exc
    expiry = surface.surface.optionDateFromTenor(ql.Period(target.expiry.source))
    calendar = ql_index.fixingCalendar()
    start = ql_index.valueDate(calendar.adjust(expiry))
    end = calendar.advance(start, term_period, ql_index.businessDayConvention())
    ql_name = _business_day_convention(ql_index.businessDayConvention())
    profile = SwaptionModelProfile(
        ql_index.currency().code(), surface.surface.calendar().name(),
        swap_index_name, index_name,
    )
    convention = SwaptionConvention(
        profile=profile,
        fixed_frequency=_frequency_period(fixed_frequency).length().__str__()
            + ("M" if _frequency_period(fixed_frequency).units() == ql.Months else "Y"),
        business_day_convention=ql_name,
        fixed_day_count=_canonical_fixed_day_counter(fixed_day_counter),
        model_day_count=canonical_day_counter(discount_curve.day_counter),
        floating_frequency=ql_index.tenor().length().__str__()
            + ("M" if ql_index.tenor().units() == ql.Months else "Y"),
        floating_business_day_convention=ql_name,
        floating_payment_convention=ql_name,
        floating_day_count=canonical_day_counter(ql_index.dayCounter().name()),
        floating_fixing_days=int(ql_index.fixingDays()),
        coupon_projection="at_par",
    )
    expiry_date = _pydate(expiry)
    start_date, end_date = _pydate(start), _pydate(end)
    if surface.quote_type == "Normal":
        quote_volatility = target_volatility
        quote_provenance = (
            f"ORE selected normal surface={request.surface.object_reference};"
            f"source_sha256={surface.source_sha256!r};vol={target_volatility!r}")
    elif surface.quote_type == "Lognormal":
        if canonical_day_counter(surface.surface.dayCounter().name()) != "ACT/365F":
            raise ExposureCcsMarketError(
                "selected lognormal CCS swaption surface requires an ACT/365F Black price clock")
        provisional = SwaptionQuote(
            f"{request.factor}:{target.ordinal}:{target.expiry.source}x{target.term.source}",
            expiry_date, start_date, end_date, None, 0.0, True,
            provenance="selected-lognormal-surface-provisional",
            volatility_reference_date=asof,
            volatility_day_counter=surface.surface.dayCounter().name(),
        )
        resolved = compile_instrument(provisional, asof, discount_curve, convention,
                                      projection_curve=projection_curve)
        if resolved.forward <= 0:
            raise ExposureCcsMarketError(
                f"selected lognormal target has nonpositive forward for {request.factor}")
        standard_deviation = target_volatility * sqrt(resolved.quote_expiry_time)
        black_price = resolved.annuity * ql.blackFormula(
            ql.Option.Call, resolved.forward, resolved.quote.strike,
            standard_deviation, 1.0, 0.0)
        quote_volatility = normal_vol_from_price(
            black_price, resolved.forward, resolved.quote.strike,
            resolved.quote_expiry_time, resolved.annuity, True)
        quote_provenance = (
            f"ORE selected lognormal surface={request.surface.object_reference};"
            f"source_sha256={surface.source_sha256!r};source_vol={target_volatility!r};"
            f"Bachelier-equivalent target price={black_price!r}")
    else:
        raise ExposureCcsMarketError(f"unsupported CCS swaption volatility type {surface.quote_type!r}")
    quote = SwaptionQuote(
        f"{request.factor}:{target.ordinal}:{target.expiry.source}x{target.term.source}",
        expiry_date, start_date, end_date, None, quote_volatility, True,
        provenance=quote_provenance,
        volatility_reference_date=asof,
        volatility_day_counter=surface.surface.dayCounter().name(),
    )
    instrument = compile_instrument(quote, asof, discount_curve, convention,
                                    projection_curve=projection_curve)
    if instrument.source_curve_digest != source_curve_digest(discount_curve):
        raise ExposureCcsMarketError("resolved swaption lost selected discount curve provenance")
    if instrument.projection_curve_digest != source_curve_digest(projection_curve):
        raise ExposureCcsMarketError("resolved swaption lost selected index curve provenance")
    if surface.quote_type == "Lognormal" and abs(instrument.target_price - black_price) > 2e-12:
        raise ExposureCcsMarketError("lognormal source target conversion failed price preservation")
    return instrument, projection_curve_reference
