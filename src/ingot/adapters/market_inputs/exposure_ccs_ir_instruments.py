"""ORE-selected CCS swaption instrument and curve binding helpers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite, sqrt
from xml.etree import ElementTree as ET

import QuantLib as ql
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period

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
                role: CurveRole,
                through_date: date | None = None) -> ContinuousCurveView:
    """Freeze the selected log-linear curve through an explicitly required date.

    The source's extrapolation flag is passed through to the shared mapper. A
    calibration schedule may query a few days beyond the final market node
    (for example, after an index fixing or payment-date adjustment); those
    dates are admitted only when the selected source curve itself allows
    extrapolation.
    """
    try:
        requested_through = (
            _pydate(curve.maxDate()) if through_date is None else through_date)
        source_digest = sha256(repr((reference, tuple(source_hashes))).encode()).hexdigest()
        mapping = map_quantlib_yield_curve(
            curve, role=role, through_date=requested_through,
            source_identity=f"ore-ccs-calibration:{reference}:{source_digest}",
            allow_extrapolation=None, jump_factors=(),
        )
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} cannot be frozen exactly: {exc}") from exc
    if mapping.snapshot.interpolation != "LogLinearDiscount":
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} is not log-linear discount")
    if (mapping.snapshot.through_date != requested_through
            or not mapping.snapshot.dated_values
            or mapping.snapshot.dated_values[-1][0] != mapping.snapshot.source_max_date):
        raise ExposureCcsMarketError(
            f"selected calibration curve {reference!r} source horizon differs from its final node")
    return mapping.view.source


@dataclass(frozen=True, slots=True)
class _TargetSchedule:
    """Date-only QL resolution shared by curve closure and instrument build."""

    swap_index_name: str
    index_name: str
    fixed_frequency: str
    fixed_day_counter: str
    index: ql.IborIndex
    expiry: ql.Date
    start: ql.Date
    end: ql.Date


def _target_schedule(
    request: FactorCalibrationRequest, target, surface,
    convention_root: ET.Element, asof: date,
) -> _TargetSchedule:
    """Resolve the exact selected swap-index dates without reading a curve."""
    if target.term is None or target.strike_kind != "ATM":
        raise ExposureCcsMarketError(f"unsupported selected IR calibration target {request.factor}")
    short_name = surface.short_swap_index_base
    long_name = surface.swap_index_base
    short_tenor = _period_years(ql.Period(short_name.rsplit("-", 1)[-1]))
    try:
        term = parse_period(target.term.source)
    except ValueError as exc:
        raise ExposureCcsMarketError("dated swaption term requires a separately resolved exact-date helper") from exc
    term_period = ql.Period(term.amount, {"D": ql.Days, "W": ql.Weeks,
                                           "M": ql.Months, "Y": ql.Years}[term.unit])
    if term.unit not in {"M","Y"}:
        raise ExposureCcsMarketError("unsupported sub-month or day/week swaption helper term")
    rounded_term_years = int(_period_years(term_period) + 0.5)
    swap_index_name = long_name if rounded_term_years > short_tenor else short_name
    index_name, fixed_frequency, fixed_day_counter = _swap_terms(
        swap_index_name, convention_root)
    try:
        index = make_index(index_name, forwarding_curve=ql.FlatForward(
            ql.Date.from_date(asof), 0.0, ql.Actual365Fixed()))
    except (ValueError, RuntimeError) as exc:
        raise ExposureCcsMarketError(
            f"unsupported selected ORE floating index {index_name!r}") from exc
    if isinstance(index, ql.OvernightIndex):
        raise ExposureCcsMarketError("overnight swap-index calibration requires the ORE OIS helper and is unsupported")
    calendar = index.fixingCalendar()
    # IrModelBuilder passes period/period coordinates to QL SwaptionHelper.
    # Its exercise date uses the selected underlying index calendar and BDC,
    # not the (possibly different) surface optionDateFromTenor convention.
    # An explicitly resolved date/period helper instead uses the date itself.
    explicit_expiry = getattr(target, "expiry_date", None)
    if explicit_expiry is not None:
        expiry = ql.Date.from_date(explicit_expiry)
    else:
        expiry = calendar.advance(ql.Date.from_date(asof), ql.Period(target.expiry.source),
                                  index.businessDayConvention())
    start = index.valueDate(calendar.adjust(expiry))
    end = calendar.advance(start, term_period, index.businessDayConvention())
    return _TargetSchedule(swap_index_name, index_name, fixed_frequency,
                           fixed_day_counter, index, expiry, start, end)


def _target_curve_query_dates(schedule: _TargetSchedule) -> tuple[date, ...]:
    """Return every date queried by the generic swaption schedule compiler."""
    index = schedule.index
    calendar = index.fixingCalendar()
    convention = index.businessDayConvention()
    start, end = schedule.start, schedule.end
    dates = {
        _pydate(schedule.expiry), _pydate(start), _pydate(end),
    }

    fixed_schedule = ql.Schedule(
        start, end, _frequency_period(schedule.fixed_frequency), calendar,
        convention, convention, ql.DateGeneration.Forward, False,
    )
    fixed_dates = tuple(fixed_schedule)
    dates.update(_pydate(value) for value in fixed_dates)
    dates.update(_pydate(calendar.adjust(value, convention)) for value in fixed_dates[1:])

    float_schedule = ql.Schedule(
        start, end, index.tenor(), calendar, convention, convention,
        ql.DateGeneration.Forward, False,
    )
    for cashflow in ql.IborLeg(
            [1.0], float_schedule, index, paymentConvention=convention):
        coupon = ql.as_floating_rate_coupon(cashflow)
        fixing = coupon.fixingDate()
        value_date, projection_end, _ = ql_ibor_coupon_projection_period(
            index, fixing, coupon.accrualEndDate(),
            fixing_days=coupon.fixingDays(), at_par=True,
        )
        maturity_date = index.maturityDate(value_date)
        dates.update(_pydate(value) for value in (
            fixing, value_date, maturity_date, projection_end, cashflow.date(),
            coupon.accrualStartDate(), coupon.accrualEndDate(),
        ))
    return tuple(sorted(dates))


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
        if any(_one(node, "./Id") == swap_id for node in conventions_root.findall("./OIS")):
            raise ExposureCcsMarketError("overnight swap-index calibration requires the ORE OIS helper and is unsupported")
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
    *, resolved_schedule: _TargetSchedule | None = None,
) :
    schedule = resolved_schedule or _target_schedule(
        request, target, surface, convention_root, asof)
    swap_index_name = schedule.swap_index_name
    index_name = schedule.index_name
    fixed_frequency = schedule.fixed_frequency
    fixed_day_counter = schedule.fixed_day_counter
    ql_index = schedule.index
    expiry = schedule.expiry
    calendar = ql_index.fixingCalendar()
    start, end = schedule.start, schedule.end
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
    # QL SwaptionHelper::blackPrice constructs Normal/Bachelier or shifted
    # Black on Actual365Fixed(), independently of the selected surface clock
    # used to pick the observed volatility and of the LGM discount curve clock.
    helper_volatility_clock = "ACT/365F"
    if surface.quote_type == "Normal":
        quote_volatility = target_volatility
        quote_provenance = (
            f"ORE selected normal surface={request.surface.object_reference};"
            f"source_sha256={surface.source_sha256!r};vol={target_volatility!r}")
    elif surface.quote_type == "Lognormal":
        provisional = SwaptionQuote(
            f"{request.factor}:{target.ordinal}:{target.expiry.source}x{target.term.source}",
            expiry_date, start_date, end_date, None, 0.0, True,
            provenance="selected-lognormal-surface-provisional",
            volatility_reference_date=asof,
            volatility_day_counter=helper_volatility_clock,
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
        volatility_day_counter=helper_volatility_clock,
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
