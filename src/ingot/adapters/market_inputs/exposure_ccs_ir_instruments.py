"""ORE-selected CCS swaption instrument and curve binding helpers."""
from __future__ import annotations

from bisect import bisect_left
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log, sqrt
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
                source_hashes: tuple[tuple[str, str], ...]) -> ContinuousCurveView:
    asof = _pydate(curve.referenceDate())
    ql_dc = curve.dayCounter()
    day_counter = canonical_day_counter(ql_dc.name())
    if day_counter not in {"ACT/365F", "ACT/360"}:
        raise ExposureCcsMarketError(f"unsupported selected calibration curve clock {ql_dc.name()!r}")
    try:
        raw_nodes = tuple(curve.nodes())
    except (AttributeError, RuntimeError) as exc:
        raise ExposureCcsMarketError(f"selected calibration curve {reference!r} has no dated nodes") from exc
    if not raw_nodes:
        raise ExposureCcsMarketError(f"selected calibration curve {reference!r} has no dated nodes")
    dates = tuple(_pydate(item[0]) for item in raw_nodes)
    discounts = tuple(float(item[1]) for item in raw_nodes)
    times = tuple(float(ql_dc.yearFraction(curve.referenceDate(), item[0])) for item in raw_nodes)
    knots = tuple(zip(times, discounts, strict=True))
    if (dates[0] != asof or abs(times[0]) > 1e-14 or abs(discounts[0] - 1.0) > 1e-12
            or any(b[0] <= a[0] for a, b in zip(knots, knots[1:]))
            or any(not isfinite(t) or not isfinite(df) or df <= 0 for t, df in knots)):
        raise ExposureCcsMarketError(f"selected calibration curve {reference!r} has invalid source nodes")
    log_discounts = tuple(log(value) for value in discounts)

    def discount_time(time: float) -> float:
        time = float(time)
        if not isfinite(time) or time < 0 or time > times[-1]:
            raise ValueError("calibration curve query is outside source nodes")
        upper = bisect_left(times, time)
        if upper < len(times) and times[upper] == time:
            return discounts[upper]
        if upper <= 0 or upper >= len(times):
            raise ValueError("calibration curve query is outside source nodes")
        lower = upper - 1
        weight = (time - times[lower]) / (times[upper] - times[lower])
        return exp(log_discounts[lower] + weight * (log_discounts[upper] - log_discounts[lower]))

    # Reject a curve whose selected QL interpolation differs from log-linear DF.
    for left, right in zip(raw_nodes, raw_nodes[1:]):
        midpoint = left[0] + (right[0] - left[0]) // 2
        sample_time = float(ql_dc.yearFraction(curve.referenceDate(), midpoint))
        if abs(discount_time(sample_time) - float(curve.discount(midpoint))) > 2e-11:
            raise ExposureCcsMarketError(
                f"selected calibration curve {reference!r} is not log-linear discount")

    def time_from_date(value: date) -> float:
        if isinstance(value, datetime) or not isinstance(value, date) or value < asof:
            raise ValueError("calibration curve query requires a future calendar date")
        return float(ql_dc.yearFraction(curve.referenceDate(), ql.Date.from_date(value)))

    digest = sha256(repr((reference, ql_dc.name(), tuple(source_hashes),
                          tuple(zip(dates, knots, strict=True)))).encode()).hexdigest()
    return ContinuousCurveView(
        asof, ql_dc.name(), "LogLinearDiscount", times[-1],
        f"ore-ccs-calibration:{reference}:{digest}", time_from_date,
        discount_time, knots,
    )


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
