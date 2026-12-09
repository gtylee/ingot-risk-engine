"""Build resolved ORE helper curves and snapshot their live helper legs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.conventions.indices import make_index, make_overnight_index, resolve_index
from ingot.market.ql_conventions import (
    _bday,
    _date,
    _day_counter,
    _period,
    _source_calendar,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_pillars import select_typed_helper_rows
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_builders.term_helper import build_term_fra_helper, build_term_swap_helper
from ingot.market_builders.subperiod_swap_curve import build_subperiod_swap_curve, has_subperiod_swap
from ingot.market_builders.future_helper import (
    build_source_future_helper, source_future_history, verify_source_future_prices,
)
from ingot.market_builders.rate_helper_cashflows import (
    RateHelperCashflowGroup,
    rate_helper_cashflows,
)
from ingot.market_types import SelectedCurveSpec


@dataclass(frozen=True, slots=True)
class HelperCurveCashflowClosure:
    """Frozen curve evidence plus rows captured from its live QL helpers."""

    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...]


def _deposit_index(index_name: str, tenor: str, spec: SelectedCurveSpec) -> ql.IborIndex:
    try:
        try:
            convention = resolve_index(index_name)
        except ValueError:
            convention = resolve_index(index_name, tenor=tenor)
        if convention.overnight:
            index = make_index(convention.name, override=spec.index_overrides.get(convention.name))
        else:
            convention = resolve_index(index_name, tenor=tenor)
            index = make_index(convention.name, override=spec.index_overrides.get(convention.name))
    except ValueError as exc:
        raise ValueError(
            f"unsupported deposit index {index_name!r} for {spec.curve_id}/{tenor}") from exc
    return index


def _term_index(
    index_name: str,
    tenor: str | None,
    forward_curve: ql.RelinkableYieldTermStructureHandle,
    spec: SelectedCurveSpec,
) -> ql.IborIndex:
    try:
        convention = resolve_index(index_name, tenor=tenor)
        if convention.overnight or convention.currency != spec.currency:
            raise ValueError("term index does not match the selected curve currency")
        return make_index(
            convention.name,
            forwarding_curve=forward_curve,
            override=spec.index_overrides.get(convention.name),
        )
    except ValueError as exc:
        raise ValueError(
            f"unsupported term index {index_name!r} for {spec.curve_id}") from exc


def _build(
    asof: date,
    spec: SelectedCurveSpec,
    quote_values: Mapping[str, float],
    dependency_curves: Mapping[str, ql.YieldTermStructure],
) -> HelperCurveCashflowClosure:
    if spec.helper_segments and has_subperiod_swap(spec):
        closure = build_subperiod_swap_curve(asof, spec, quote_values, dependency_curves,
                                             prefix_builder=_build)
        return HelperCurveCashflowClosure(closure.curve, closure.pillars, closure.cashflows)
    if (spec.zero_convention is not None or not spec.helper_segments
            or spec.interpolation_method.strip().lower() != "loglinear"
            or spec.interpolation_variable.strip().lower() != "discount"
            or spec.extrapolation_method != "ContinuousForward"):
        raise ValueError(f"unsupported helper curve recipe {spec.curve_id!r}")

    quote_specs = {item.quote_id: item for item in spec.quote_specs}
    configured_ids = {quote_id for segment in spec.helper_segments for quote_id in segment.quote_ids}
    if (set(quote_values) - configured_ids
            or any(not isfinite(value) for value in quote_values.values())):
        raise ValueError(f"{spec.curve_id} received an unselected or invalid market quote")
    if not configured_ids <= quote_specs.keys():
        raise ValueError(f"{spec.curve_id} helper quote specification is incomplete")

    dependencies = dict(dependency_curves)
    has_swap = any(segment.segment_type == "Swap" for segment in spec.helper_segments)
    if has_swap and spec.discount_curve_id != spec.curve_id:
        if not spec.discount_curve_id or spec.discount_curve_id not in dependencies:
            raise ValueError(f"{spec.curve_id} requires its selected discount curve")
        if dependencies[spec.discount_curve_id].referenceDate() != _date(asof):
            raise ValueError(f"{spec.curve_id} discount curve has a different as-of date")
    allowed_dependencies = ({spec.discount_curve_id}
                            if spec.discount_curve_id and spec.discount_curve_id != spec.curve_id else set())
    if set(dependencies) - allowed_dependencies:
        raise ValueError(f"{spec.curve_id} received an unselected curve dependency")

    forward_curve = ql.RelinkableYieldTermStructureHandle()
    if has_swap and spec.discount_curve_id == spec.curve_id:
        discount_handle = ql.YieldTermStructureHandle()
    elif has_swap:
        discount_handle = ql.YieldTermStructureHandle(dependencies[spec.discount_curve_id])
    else:
        discount_handle = ql.YieldTermStructureHandle()

    helpers: list[tuple[str, float, ql.RateHelper, ql.IborIndex | None]] = []
    index_cache: dict[str, ql.IborIndex] = {}
    for segment in spec.helper_segments:
        for quote_id in segment.quote_ids:
            quote_spec = quote_specs[quote_id]
            if quote_spec.convention_id != segment.convention_id:
                raise ValueError(f"{quote_id} differs from its resolved helper convention")
            if quote_id not in quote_values:
                if quote_spec.optional:
                    continue
                raise ValueError(f"{spec.curve_id} is missing required helper quote {quote_id}")
            quote_value = float(quote_values[quote_id])
            quote = ql.QuoteHandle(ql.SimpleQuote(quote_value))
            period = _period(quote_spec.tenor)
            index_hint: ql.IborIndex | None = None

            if segment.segment_type == "Deposit" and segment.deposit is not None:
                terms = segment.deposit
                if quote_spec.forward_start_days is None:
                    raise ValueError(f"{quote_id} deposit has no resolved forward start")
                if terms.index_based:
                    if not terms.index_name:
                        raise ValueError(f"{quote_id} deposit has no resolved index")
                    index_hint = _deposit_index(terms.index_name, quote_spec.tenor, spec)
                    calendar = index_hint.fixingCalendar()
                    convention = index_hint.businessDayConvention()
                    end_of_month = index_hint.endOfMonth()
                    day_counter = index_hint.dayCounter()
                else:
                    if (terms.calendar is None or terms.business_day_convention is None
                            or terms.end_of_month is None or terms.day_counter is None):
                        raise ValueError(f"{quote_id} deposit convention is incomplete")
                    calendar = _source_calendar(terms.calendar)
                    convention = _bday(terms.business_day_convention)
                    end_of_month = terms.end_of_month
                    day_counter = _day_counter(terms.day_counter)
                helper = ql.DepositRateHelper(
                    quote, period, quote_spec.forward_start_days, calendar,
                    convention, end_of_month, day_counter,
                )
            elif segment.segment_type == "Future" and segment.future is not None:
                helper, index_hint = build_source_future_helper(
                    spec, segment, quote_spec, quote_value, forward_curve, asof)
                if helper is None:
                    continue
            elif segment.segment_type == "FRA" and segment.fra is not None:
                if not quote_spec.forward_start_tenor or not quote_spec.index_tenor:
                    raise ValueError(f"{quote_id} FRA has no resolved start/index tenor")
                index_hint = _term_index(segment.fra.index_name, None, forward_curve, spec)
                if resolve_index(segment.fra.index_name).tenor != quote_spec.index_tenor:
                    raise ValueError(f"{quote_id} FRA tenor differs from its index")
                helper = build_term_fra_helper(
                    quote, _period(quote_spec.forward_start_tenor), index_hint,
                    pillar_choice=segment.pillar_choice,
                )
            elif segment.segment_type == "Swap" and segment.swap is not None:
                if segment.projection_curve not in {None, spec.curve_id}:
                    raise ValueError("term swap helper cannot solve an external projection curve")
                if quote_spec.settlement_days is None or not quote_spec.index_tenor:
                    raise ValueError(f"{quote_id} swap has no resolved settlement/index tenor")
                index_hint = _term_index(segment.swap.index_name, None, forward_curve, spec)
                if resolve_index(segment.swap.index_name).tenor != quote_spec.index_tenor:
                    raise ValueError(f"{quote_id} swap tenor differs from its index")
                helper = build_term_swap_helper(
                    quote, period, index_hint, discount_handle, segment.swap,
                    pillar_choice=segment.pillar_choice, at_par_coupons=spec.at_par_coupons,
                )
            elif segment.segment_type == "OIS" and segment.ois is not None:
                terms = segment.ois
                index_key = resolve_index(terms.index_name).name
                if index_key not in index_cache:
                    index_cache[index_key] = make_overnight_index(
                        terms.index_name, override=spec.index_overrides.get(index_key),
                    )
                index_hint = index_cache[index_key]
                payment_frequency = {
                    "annual": ql.Annual,
                    "semiannual": ql.Semiannual,
                    "quarterly": ql.Quarterly,
                    "monthly": ql.Monthly,
                }.get(terms.payment_frequency.strip().lower())
                rule = {
                    "backward": ql.DateGeneration.Backward,
                    "forward": ql.DateGeneration.Forward,
                }.get(terms.rule.strip().lower())
                if payment_frequency is None or rule is None:
                    raise ValueError(f"{quote_id} OIS schedule is unsupported")
                fixed_calendar = _source_calendar(
                    terms.fixed_calendar, fallback=index_hint.fixingCalendar(),
                )
                payment_calendar = _source_calendar(terms.payment_calendar)
                helper_arguments = {
                    "paymentLag": terms.payment_lag,
                    "paymentConvention": _bday(terms.payment_convention),
                    "paymentFrequency": payment_frequency,
                    "endOfMonth": terms.end_of_month,
                    "fixedCalendar": fixed_calendar,
                    "convention": _bday(terms.fixed_convention),
                    "fixedDayCount": _day_counter(terms.fixed_day_counter),
                    "rule": rule,
                }
                if payment_calendar is not None:
                    helper_arguments["paymentCalendar"] = payment_calendar
                helper = ql.OISRateHelper(terms.spot_lag, period, quote, index_hint,
                                          **helper_arguments)
            else:
                raise ValueError(f"{spec.curve_id} has an unsupported helper segment")
            helpers.append((quote_id, quote_value, helper, index_hint))

    helpers = select_typed_helper_rows(spec.helper_segments, helpers)
    if not helpers:
        raise ValueError(f"{spec.curve_id} has no available helper quotes")
    ql_asof = _date(asof)
    curve = ql.PiecewiseLogLinearDiscount(ql_asof, [row[2] for row in helpers],
                                          _day_counter(spec.day_counter))
    if spec.extrapolate:
        curve.enableExtrapolation()
    curve.discount(max(helper.latestDate() for _, _, helper, _ in helpers))
    verify_source_future_prices(asof, spec, curve, helpers)
    if any(segment.segment_type in {"FRA", "Swap"} for segment in spec.helper_segments):
        forward_curve.linkTo(curve)

    pillars: list[HelperPillar] = []
    cashflow_groups: list[RateHelperCashflowGroup] = []
    discount_curve = dependencies.get(spec.discount_curve_id, curve)
    for quote_key, quote, helper, index_hint in helpers:
        implied = float(helper.impliedQuote())
        residual = implied - quote
        if not isfinite(implied) or not isfinite(residual) or abs(residual) > 1e-8:
            raise ArithmeticError(f"{spec.curve_id} helper failed quote repricing at {quote_key}")
        pillar_date = helper.pillarDate().to_date()
        pillars.append(HelperPillar(quote_key, quote, pillar_date, implied, residual))
        snapshot = rate_helper_cashflows(
            spec.curve_id, quote_key, quote, helper, index_hint,
            asof=ql_asof, curve=curve, discount_curve=discount_curve,
            base_currency=spec.currency,
        )
        if snapshot is not None:
            cashflow_groups.append(snapshot)

    if len(cashflow_groups) != len(helpers):
        raise ValueError(f"{spec.curve_id} has a helper without typed cashflow support")
    node_dates = tuple(curve.dates())
    frozen_curve = DiscountCurveNodes.from_quantlib(
        node_dates, tuple(float(curve.discount(day)) for day in node_dates),
    ).to_quantlib(_day_counter(spec.day_counter), extrapolate=spec.extrapolate)
    return HelperCurveCashflowClosure(frozen_curve, tuple(pillars), tuple(cashflow_groups))


def build_helper_curve_with_cashflows(
    asof: date,
    spec: SelectedCurveSpec,
    quote_values: Mapping[str, float],
    *,
    dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None,
) -> HelperCurveCashflowClosure:
    """Calibrate resolved helpers and snapshot their legs before freezing nodes."""
    if not isinstance(asof, date) or not isinstance(spec, SelectedCurveSpec):
        raise ValueError("an explicit as-of date and resolved helper curve are required")
    with (source_curve_ql_state(asof, at_par_coupons=spec.at_par_coupons),
          source_future_history(asof, spec, quote_values)):
        return _build(asof, spec, quote_values, dict(dependency_curves or {}))


__all__ = ["HelperCurveCashflowClosure", "build_helper_curve_with_cashflows"]
