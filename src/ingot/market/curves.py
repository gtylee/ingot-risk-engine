"""Build QuantLib curves from immutable, already-resolved market definitions."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc

from ingot.errors import UnsupportedInputError
from ingot.market_builders.helper_curve import HelperPillar
from ingot.conventions.indices import (IndexOverrideSpec, make_index,
                                       make_overnight_index, resolve_index)
from ingot.market_types import SelectedCurveSpec
from .ql_conventions import _bday, _calendar, _date, _day_counter, _period, _source_calendar


def _deposit_index(index_name: str, tenor: str,
                   override: IndexOverrideSpec | None = None) -> ql.IborIndex:
    try:
        try:
            convention = resolve_index(index_name)
        except ValueError:
            convention = resolve_index(index_name, tenor=tenor)
        if convention.overnight:
            return make_index(convention.name, override=override)
        convention = resolve_index(index_name, tenor=tenor)
        return make_index(convention.name, override=override)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported deposit index {index_name!r} for tenor {tenor!r}: {exc}"
        ) from exc


def _make_helper_curve(asof: date, spec: SelectedCurveSpec,
                       quote_values: Mapping[str, float]) -> ql.YieldTermStructure:
    settings = ql.Settings.instance()
    previous_evaluation_date = settings.evaluationDate
    settings.evaluationDate = _date(asof)
    try:
        return _build_helper_curve(asof, spec, quote_values)
    finally:
        settings.evaluationDate = previous_evaluation_date


def _build_helper_curve(asof: date, spec: SelectedCurveSpec,
                        quote_values: Mapping[str, float], *,
                        with_evidence: bool = False):
    """Build selected OIS/deposit helpers using resolved typed terms only."""
    curve_id = spec.curve_id
    if (spec.interpolation_method.strip().lower() != "loglinear"
            or spec.interpolation_variable.strip().lower() != "discount"):
        raise UnsupportedInputError(
            f"curve {curve_id} requires unsupported {spec.interpolation_variable}/"
            f"{spec.interpolation_method} interpolation")
    if not spec.helper_segments:
        raise UnsupportedInputError(f"curve {curve_id!r} has no resolved helper segment definitions")
    quote_specs = {item.quote_id: item for item in spec.quote_specs}
    helpers = []
    helper_quotes: list[tuple[str, float, ql.RateHelper]] = []
    index_cache: dict[str, ql.IborIndex] = {}
    for segment in spec.helper_segments:
        for quote_id in segment.quote_ids:
            quote_spec = quote_specs.get(quote_id)
            if quote_spec is None or quote_spec.convention_id != segment.convention_id:
                raise UnsupportedInputError(
                    f"quote {quote_id!r} does not bind to its resolved helper segment")
            if quote_id not in quote_values:
                if quote_spec.optional:
                    continue
                raise UnsupportedInputError(
                    f"missing raw quote {quote_id!r} required by curve {curve_id}")
            quote = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[quote_id])))
            period = _period(quote_spec.tenor)
            if segment.segment_type == "Deposit":
                terms = segment.deposit
                if terms is None or quote_spec.forward_start_days is None:
                    raise UnsupportedInputError(
                        f"deposit quote {quote_id!r} has incomplete resolved terms")
                forward_start = quote_spec.forward_start_days
                if forward_start < 0:
                    raise UnsupportedInputError(
                        f"deposit quote {quote_id!r} has a negative forward start")
                if terms.index_based:
                    index_name = terms.index_name
                    if not index_name:
                        raise UnsupportedInputError(
                            f"deposit convention {terms.identifier!r} lacks a resolved index")
                    try:
                        try:
                            named = resolve_index(index_name)
                        except ValueError:
                            named = None
                        index_id = (named.name if named is not None and named.overnight
                                    else resolve_index(index_name, tenor=quote_spec.tenor).name)
                    except ValueError as exc:
                        raise UnsupportedInputError(
                            f"unsupported deposit index {index_name!r} for tenor "
                            f"{quote_spec.tenor!r}: {exc}") from exc
                    if index_id not in index_cache:
                        index_cache[index_id] = _deposit_index(
                            index_name, quote_spec.tenor, spec.index_overrides.get(index_id))
                    index = index_cache[index_id]
                    helper = ql.DepositRateHelper(
                        quote, period, forward_start, index.fixingCalendar(),
                        index.businessDayConvention(), index.endOfMonth(), index.dayCounter())
                else:
                    if (terms.calendar is None or terms.business_day_convention is None
                            or terms.end_of_month is None or terms.day_counter is None):
                        raise UnsupportedInputError(
                            f"deposit convention {terms.identifier!r} lacks resolved calendar terms")
                    helper = ql.DepositRateHelper(
                        quote, period, forward_start, _source_calendar(terms.calendar),
                        _bday(terms.business_day_convention), terms.end_of_month,
                        _day_counter(terms.day_counter))
                helpers.append(helper)
                helper_quotes.append((quote_id, float(quote_values[quote_id]), helper))
                continue

            if segment.segment_type != "OIS" or segment.ois is None:
                raise UnsupportedInputError(
                    f"curve {curve_id!r} has an unsupported resolved helper segment")
            terms = segment.ois
            try:
                index_id = resolve_index(terms.index_name).name
            except ValueError as exc:
                raise UnsupportedInputError(
                    f"unsupported OIS index {terms.index_name!r} in "
                    f"convention {terms.identifier!r}: {exc}") from exc
            if index_id not in index_cache:
                try:
                    index_cache[index_id] = make_overnight_index(
                        terms.index_name, override=spec.index_overrides.get(index_id))
                except ValueError as exc:
                    raise UnsupportedInputError(
                        f"unsupported OIS index {terms.index_name!r} in "
                        f"convention {terms.identifier!r}: {exc}") from exc
            index = index_cache[index_id]
            frequency = {
                "annual": ql.Annual,
                "semiannual": ql.Semiannual,
                "quarterly": ql.Quarterly,
                "monthly": ql.Monthly,
            }.get(terms.payment_frequency.strip().lower())
            if frequency is None:
                raise UnsupportedInputError(
                    f"unsupported OIS payment frequency {terms.payment_frequency!r}")
            rule = {
                "backward": ql.DateGeneration.Backward,
                "forward": ql.DateGeneration.Forward,
            }.get(terms.rule.strip().lower())
            if rule is None:
                raise UnsupportedInputError(f"unsupported OIS schedule rule {terms.rule!r}")
            fixed_calendar = _source_calendar(
                terms.fixed_calendar, fallback=index.fixingCalendar())
            payment_calendar = _source_calendar(terms.payment_calendar)
            helper_args = {
                "paymentLag": terms.payment_lag,
                "paymentConvention": _bday(terms.payment_convention),
                "paymentFrequency": frequency,
                "endOfMonth": terms.end_of_month,
                "fixedCalendar": fixed_calendar,
                "convention": _bday(terms.fixed_convention),
                "fixedDayCount": _day_counter(terms.fixed_day_counter),
                "rule": rule,
            }
            if payment_calendar is not None:
                helper_args["paymentCalendar"] = payment_calendar
            helper = ql.OISRateHelper(terms.spot_lag, period, quote, index, **helper_args)
            helpers.append(helper)
            helper_quotes.append((quote_id, float(quote_values[quote_id]), helper))

    if not helpers:
        raise UnsupportedInputError(
            f"curve {curve_id} has no available supported bootstrap quotes")
    curve = ql.PiecewiseLogLinearDiscount(
        _date(asof), helpers, _day_counter(spec.day_counter))
    if spec.extrapolate:
        curve.enableExtrapolation()
    curve.discount(curve.maxDate())
    if with_evidence:
        evidence_rows = []
        for quote_id, quote, helper in helper_quotes:
            implied = float(helper.impliedQuote())
            evidence_rows.append(HelperPillar(
                quote_id, quote,
                date(helper.latestDate().year(), helper.latestDate().month(),
                     helper.latestDate().dayOfMonth()),
                implied, implied - quote))
        evidence = tuple(evidence_rows)
        if any(abs(item.residual) > 1e-8 for item in evidence):
            raise ArithmeticError(f"{curve_id} helper failed independent quote repricing")
        return curve, evidence
    return curve


def build_helper_curve_with_evidence(
    asof: date, spec: SelectedCurveSpec, quote_values: Mapping[str, float],
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Build one ORE-resolved Deposit/OIS curve with helper quote evidence."""
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    settings.evaluationDate = _date(asof)
    try:
        result = _build_helper_curve(asof, spec, quote_values, with_evidence=True)
        assert isinstance(result, tuple)
        return result
    finally:
        settings.evaluationDate = previous


def _make_curve(asof: date, spec: SelectedCurveSpec,
                quote_values: Mapping[str, float]) -> ql.YieldTermStructure:
    """Build a curve from its selected immutable ORE configuration snapshot."""
    if spec.zero_convention is None:
        return _make_helper_curve(asof, spec, quote_values)

    if any(item.segment_type.lower() != "zero" for item in spec.quote_specs):
        raise UnsupportedInputError("direct zero curve mixes unsupported segment types")
    if spec.helper_segments:
        raise UnsupportedInputError("direct zero curve unexpectedly includes helper segments")
    if (spec.interpolation_variable.strip().lower() != "discount"
            or spec.interpolation_method.strip().lower() != "loglinear"):
        raise UnsupportedInputError(
            f"curve {spec.curve_id} requires unsupported {spec.interpolation_variable}/"
            f"{spec.interpolation_method} interpolation")
    if spec.extrapolation_method != "ContinuousForward":
        raise UnsupportedInputError(
            f"direct zero extrapolation method {spec.extrapolation_method!r} is unsupported")

    convention = spec.zero_convention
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
        raise UnsupportedInputError(
            f"unsupported zero compounding convention {convention.compounding!r}")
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

    anchor = _date(asof)
    nodes: dict[ql.Date, float] = {}
    for item in spec.quote_specs:
        if item.quote_id not in quote_values:
            if item.optional:
                continue
            raise UnsupportedInputError(
                f"missing raw quote {item.quote_id!r} required by curve {spec.curve_id}")
        if not item.quote_day_counter:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} lacks a resolved quote day counter")
        quote_counter_for_id = _day_counter(item.quote_day_counter)
        if quote_counter_for_id.name() != quote_counter.name():
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} day counter differs from selected convention "
                f"{convention.identifier!r}")
        period = _period(item.tenor)
        spot = (spot_calendar.advance(anchor, convention.spot_lag, ql.Days)
                if convention.spot_lag else anchor)
        maturity = tenor_calendar.advance(spot, period, roll, convention.end_of_month)
        if maturity <= anchor:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} maturity does not follow as-of")
        year_fraction = quote_counter.yearFraction(anchor, maturity)
        if year_fraction <= 0:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} has nonpositive accrual")
        try:
            rate = float(quote_values[item.quote_id])
            discount = ql.InterestRate(
                rate, quote_counter, compounding, frequency).discountFactor(year_fraction)
        except RuntimeError as exc:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} cannot be compounded") from exc
        if not isfinite(discount) or discount <= 0:
            raise UnsupportedInputError(
                f"zero quote {item.quote_id!r} produced invalid discount factor")
        if maturity in nodes:
            raise UnsupportedInputError(
                f"selected zero quotes collide on maturity {maturity}")
        nodes[maturity] = discount

    if not nodes:
        raise UnsupportedInputError(
            f"curve {spec.curve_id} has no available direct zero quotes")
    dates = [anchor, *sorted(nodes)]
    discounts = [1.0, *(nodes[day] for day in sorted(nodes))]
    curve = ql.DiscountCurve(
        dates, discounts, curve_counter, ql.NullCalendar(), ql.LogLinear())
    if spec.extrapolate:
        curve.enableExtrapolation()
    return curve


__all__ = ["_make_curve"]
