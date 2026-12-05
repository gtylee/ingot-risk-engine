"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.conventions.indices import make_index, make_overnight_index, resolve_index
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import (BuiltMarket, IndexOverrideSpec, MarketSnapshot,
                                SelectedCurveSpec)
from ingot.scenario_identity import canonical_day_counter
from .conventions import _bday, _calendar, _date, _day_counter, _period


def _required_text(node: ET.Element, field: str, convention_id: str) -> str:
    value = (node.findtext(f"./{field}") or "").strip()
    if not value:
        raise UnsupportedInputError(
            f"convention {convention_id!r} requires explicit {field}"
        )
    return value


def _source_calendar(name: str | None, *, fallback: ql.Calendar | None = None) -> ql.Calendar | None:
    if not name or not name.strip():
        return fallback
    names = tuple(item.strip() for item in name.split(",") if item.strip())
    if not names:
        return fallback
    calendars = [_calendar(item) for item in names]
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def _deposit_index(index_name: str, tenor: str,
                   override: IndexOverrideSpec | None = None) -> ql.IborIndex:
    try:
        try:
            convention = resolve_index(index_name)
        except ValueError:
            convention = resolve_index(index_name, tenor=tenor)
        if convention.overnight:
            return make_index(convention.name)
        convention = resolve_index(index_name, tenor=tenor)
        if override is None:
            return make_index(convention.name)
        base = make_index(convention.name)
        family, _, index_tenor = convention.name.rpartition("-")
        return ql.IborIndex(family, _period(index_tenor), override.settlement_days,
                            base.currency(), _source_calendar(override.fixing_calendar),
                            _bday(override.business_day_convention), override.end_of_month,
                            _day_counter(override.day_counter))
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported deposit index {index_name!r} for tenor {tenor!r}: {exc}"
        ) from exc


def _make_helper_curve(request: RunRequest, curve_node: ET.Element,
                       quote_cfg: tuple[tuple[str, str, bool], ...],
                       quote_values: Mapping[str, float], *,
                       extrapolate: bool = True,
                       index_overrides: Mapping[str, IndexOverrideSpec] | None = None
                       ) -> ql.YieldTermStructure:
    """Bootstrap the explicitly configured OIS and overnight deposit helpers."""
    curve_id = (curve_node.findtext("./CurveId") or "").strip()
    interpolation = (curve_node.findtext("./InterpolationMethod") or "LogLinear").strip()
    variable = (curve_node.findtext("./InterpolationVariable") or "Discount").strip()
    if interpolation.lower() != "loglinear" or variable.lower() != "discount":
        raise UnsupportedInputError(f"curve {curve_id} requires unsupported {variable}/{interpolation} interpolation")
    conventions = ET.parse(request.conventions_file).getroot()
    configured = {qid: (segment, segment.findtext("./Type"),
                        (segment.findtext("./Conventions") or "").strip())
                  for segment in curve_node.findall("./Segments/Simple")
                  for qid_node in segment.findall("./Quotes/Quote")
                  if (qid := (qid_node.text or "").strip())}
    helpers = []
    index_cache: dict[str, ql.IborIndex] = {}
    asof = _date(request.context.asof)
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    settings.evaluationDate = asof
    try:
        for quote_id, _tenor, _optional in quote_cfg:
            if quote_id not in quote_values:
                continue
            if quote_id not in configured:
                raise UnsupportedInputError(f"quote {quote_id!r} has no supported Simple segment")
            segment, segment_type, convention_id = configured[quote_id]
            if segment_type not in {"OIS", "Deposit"}:
                raise UnsupportedInputError(f"unsupported helper segment {segment_type!r} in {curve_id}")
            quote = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[quote_id])))
            parts = quote_id.split("/")
            if len(parts) < 5 or not parts[-1].strip():
                raise UnsupportedInputError(f"unsupported helper quote identifier {quote_id!r}")
            tenor = parts[-1].strip()
            period = _period(tenor)
            if segment_type == "Deposit":
                conv = next((n for n in conventions.findall("./Deposit")
                             if (n.findtext("./Id") or "").strip() == convention_id), None)
                if conv is None:
                    raise UnsupportedInputError(f"missing deposit convention {convention_id!r}")
                start_match = re.fullmatch(r"(\d+)D", parts[-2].strip().upper())
                if start_match is None:
                    raise UnsupportedInputError(
                        f"deposit quote {quote_id!r} must encode a day-based forward start"
                    )
                forward_start_days = int(start_match.group(1))
                index_based_text = _required_text(conv, "IndexBased", convention_id).lower()
                if index_based_text in {"true", "yes", "1"}:
                    index_name = _required_text(conv, "Index", convention_id)
                    try:
                        try:
                            named = resolve_index(index_name)
                        except ValueError:
                            named = resolve_index(index_name, tenor=tenor)
                        index_id = (named.name if named.overnight
                                    else resolve_index(index_name, tenor=tenor).name)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"unsupported deposit index {index_name!r} for tenor {tenor!r}: {exc}") from exc
                    if index_id not in index_cache:
                        index_cache[index_id] = _deposit_index(
                            index_name, tenor, (index_overrides or {}).get(index_id))
                    index = index_cache[index_id]
                    helpers.append(ql.DepositRateHelper(
                        quote, period, forward_start_days, index.fixingCalendar(),
                        index.businessDayConvention(), index.endOfMonth(), index.dayCounter()
                    ))
                elif index_based_text in {"false", "no", "0"}:
                    calendar_name = _required_text(conv, "Calendar", convention_id)
                    convention_name = _required_text(conv, "Convention", convention_id)
                    eom_text = _required_text(conv, "EOM", convention_id).lower()
                    if eom_text in {"true", "yes", "1"}:
                        eom = True
                    elif eom_text in {"false", "no", "0"}:
                        eom = False
                    else:
                        raise UnsupportedInputError(
                            f"invalid EOM value {eom_text!r} in deposit convention {convention_id!r}"
                        )
                    day_counter_name = _required_text(conv, "DayCounter", convention_id)
                    settlement_days_text = _required_text(conv, "SettlementDays", convention_id)
                    try:
                        settlement_days = int(settlement_days_text)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"invalid SettlementDays in deposit convention {convention_id!r}"
                        ) from exc
                    if settlement_days < 0:
                        raise UnsupportedInputError(
                            f"invalid SettlementDays in deposit convention {convention_id!r}"
                        )
                    helpers.append(ql.DepositRateHelper(
                        quote, period, forward_start_days,
                        _source_calendar(calendar_name), _bday(convention_name), eom,
                        _day_counter(day_counter_name),
                    ))
                else:
                    raise UnsupportedInputError(
                        f"invalid IndexBased value {index_based_text!r} in deposit convention {convention_id!r}"
                    )
            else:
                conv = next((n for n in conventions.findall("./OIS")
                             if (n.findtext("./Id") or "").strip() == convention_id), None)
                if conv is None:
                    raise UnsupportedInputError(f"missing OIS convention {convention_id!r}")
                index_name = _required_text(conv, "Index", convention_id)
                cache_key = index_name.upper()
                if cache_key not in index_cache:
                    try:
                        index_cache[cache_key] = make_overnight_index(index_name)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"unsupported OIS index {index_name!r} in convention {convention_id!r}: {exc}"
                        ) from exc
                index = index_cache[cache_key]
                spot_lag_text = _required_text(conv, "SpotLag", convention_id)
                try:
                    spot_lag = int(spot_lag_text)
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"invalid SpotLag in OIS convention {convention_id!r}"
                    ) from exc
                if spot_lag < 0:
                    raise UnsupportedInputError(
                        f"invalid SpotLag in OIS convention {convention_id!r}"
                    )
                payment_lag_text = conv.findtext("./PaymentLag")
                try:
                    payment_lag = int(payment_lag_text.strip()) if payment_lag_text else 0
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"invalid PaymentLag in OIS convention {convention_id!r}"
                    ) from exc
                if payment_lag < 0:
                    raise UnsupportedInputError(
                        f"invalid PaymentLag in OIS convention {convention_id!r}"
                    )
                frequency_name = (conv.findtext("./FixedFrequency") or "Annual").strip().lower()
                frequency = {"annual": ql.Annual, "semiannual": ql.Semiannual,
                             "quarterly": ql.Quarterly, "monthly": ql.Monthly}.get(frequency_name)
                if frequency is None:
                    raise UnsupportedInputError(f"unsupported OIS payment frequency {frequency_name!r}")
                payment_conv = _bday((conv.findtext("./FixedPaymentConvention") or "Following").strip())
                fixed_conv = _bday((conv.findtext("./FixedConvention") or "Following").strip())
                fixed_dc = _day_counter(_required_text(conv, "FixedDayCounter", convention_id))
                fixed_calendar = _source_calendar(
                    conv.findtext("./FixedCalendar"), fallback=index.fixingCalendar()
                )
                payment_calendar = _source_calendar(conv.findtext("./PaymentCalendar"))
                rule_name = (conv.findtext("./Rule") or "Backward").strip().lower()
                rule = {"backward": ql.DateGeneration.Backward,
                        "forward": ql.DateGeneration.Forward}.get(rule_name)
                if rule is None:
                    raise UnsupportedInputError(f"unsupported OIS schedule rule {rule_name!r}")
                eom_text = (conv.findtext("./EOM") or "false").strip().lower()
                if eom_text in {"true", "1", "yes"}:
                    eom = True
                elif eom_text in {"false", "0", "no"}:
                    eom = False
                else:
                    raise UnsupportedInputError(
                        f"invalid EOM value {eom_text!r} in OIS convention {convention_id!r}"
                    )
                helper_args = {
                    "paymentLag": payment_lag,
                    "paymentConvention": payment_conv,
                    "paymentFrequency": frequency,
                    "endOfMonth": eom,
                    "fixedCalendar": fixed_calendar,
                    "convention": fixed_conv,
                    "fixedDayCount": fixed_dc,
                    "rule": rule,
                }
                if payment_calendar is not None:
                    helper_args["paymentCalendar"] = payment_calendar
                helpers.append(ql.OISRateHelper(spot_lag, period, quote, index, **helper_args))
        if not helpers:
            raise UnsupportedInputError(f"curve {curve_id} has no available supported bootstrap quotes")
        dc = _day_counter((curve_node.findtext("./YieldCurveDayCounter") or "A365F").strip())
        curve = ql.PiecewiseLogLinearDiscount(asof, helpers, dc)
        if extrapolate:
            curve.enableExtrapolation()
        # Force lazy bootstrap here so errors surface at the curve-build boundary.
        curve.discount(curve.maxDate())
        return curve
    finally:
        settings.evaluationDate = old_date


def _make_curve(request: RunRequest, spec: SelectedCurveSpec,
                quote_values: Mapping[str, float]) -> ql.YieldTermStructure:
    """Build a curve from its selected immutable ORE configuration snapshot."""
    quote_cfg = tuple((item.quote_id, item.tenor, item.optional) for item in spec.quote_specs)
    if spec.zero_convention is None:
        config = ET.parse(request.curve_config_file).getroot()
        curve_node = config.find(f"./YieldCurves/YieldCurve[CurveId='{spec.curve_id}']")
        if curve_node is None:
            raise UnsupportedInputError(f"curve {spec.curve_id!r} is not declared")
        configured_currency = (curve_node.findtext("./Currency") or "").strip().upper()
        if configured_currency != spec.currency:
            raise UnsupportedInputError(f"curve {spec.curve_id!r} currency changed after selection")
        return _make_helper_curve(request, curve_node, quote_cfg, quote_values,
                                  extrapolate=spec.extrapolate,
                                  index_overrides=spec.index_overrides)

    if any(item.segment_type.lower() != "zero" for item in spec.quote_specs):
        raise UnsupportedInputError("direct zero curve mixes unsupported segment types")
    if (spec.interpolation_variable.lower() != "discount"
            or spec.interpolation_method.lower() != "loglinear"):
        raise UnsupportedInputError(
            f"curve {spec.curve_id} requires unsupported {spec.interpolation_variable}/"
            f"{spec.interpolation_method} interpolation")
    if spec.extrapolation_method != "ContinuousForward":
        raise UnsupportedInputError(
            f"direct zero extrapolation method {spec.extrapolation_method!r} is unsupported")

    convention = spec.zero_convention
    if convention is None:
        raise UnsupportedInputError("selected direct zero curve is missing its convention")
    quote_counter = _day_counter(convention.day_counter)
    curve_counter = _day_counter(spec.day_counter)
    tenor_calendar = _calendar(convention.tenor_calendar)
    spot_calendar = (_calendar(convention.spot_calendar)
                     if convention.spot_calendar else ql.NullCalendar())
    roll = _bday(convention.roll_convention)
    compounding = {
        "simple": ql.Simple,
        "continuous": ql.Continuous,
        "compounded": ql.Compounded,
    }.get(convention.compounding.strip().lower())
    if compounding is None:
        raise UnsupportedInputError(f"unsupported zero compounding convention {convention.compounding!r}")
    frequencies = {
        "annual": ql.Annual,
        "semiannual": ql.Semiannual,
        "quarterly": ql.Quarterly,
        "monthly": ql.Monthly,
        "weekly": ql.Weekly,
        "daily": ql.Daily,
    }
    frequency = frequencies.get(convention.compounding_frequency.strip().lower())
    if frequency is None:
        raise UnsupportedInputError(
            f"unsupported zero compounding frequency {convention.compounding_frequency!r}")

    anchor = _date(request.context.asof)
    nodes: dict[ql.Date, float] = {}
    for item in spec.quote_specs:
        if item.quote_id not in quote_values:
            if item.optional:
                continue
            raise UnsupportedInputError(
                f"missing raw quote {item.quote_id!r} required by curve {spec.curve_id}")
        parts = item.quote_id.split("/")
        if (len(parts) != 6 or parts[0].upper() != "ZERO" or parts[1].upper() != "RATE"
                or parts[2].upper() != spec.currency or parts[3] != spec.curve_id):
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} does not bind to curve {spec.currency}/{spec.curve_id}")
        try:
            quote_counter_for_id = _day_counter(parts[4])
            period = _period(item.tenor)
        except UnsupportedInputError:
            raise
        if quote_counter_for_id.name() != quote_counter.name():
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} day counter differs from selected convention "
                f"{convention.identifier!r}")
        spot = (spot_calendar.advance(anchor, convention.spot_lag, ql.Days)
                if convention.spot_lag else anchor)
        maturity = tenor_calendar.advance(spot, period, roll, convention.end_of_month)
        if maturity <= anchor:
            raise UnsupportedInputError(f"zero quote {item.quote_id!r} maturity does not follow as-of")
        year_fraction = quote_counter.yearFraction(anchor, maturity)
        if year_fraction <= 0:
            raise UnsupportedInputError(f"zero quote {item.quote_id!r} has nonpositive accrual")
        try:
            rate = float(quote_values[item.quote_id])
            discount = ql.InterestRate(rate, quote_counter, compounding,
                                       frequency).discountFactor(year_fraction)
        except RuntimeError as exc:
            raise UnsupportedInputError(f"zero quote {item.quote_id!r} cannot be compounded") from exc
        if not isfinite(discount) or discount <= 0:
            raise UnsupportedInputError(f"zero quote {item.quote_id!r} produced invalid discount factor")
        if maturity in nodes:
            raise UnsupportedInputError(f"selected zero quotes collide on maturity {maturity}")
        nodes[maturity] = discount

    if not nodes:
        raise UnsupportedInputError(f"curve {spec.curve_id} has no available direct zero quotes")
    dates = [anchor, *sorted(nodes)]
    discounts = [1.0, *(nodes[day] for day in sorted(nodes))]
    curve = ql.DiscountCurve(dates, discounts, curve_counter, ql.NullCalendar(), ql.LogLinear())
    if spec.extrapolate:
        curve.enableExtrapolation()
    return curve
