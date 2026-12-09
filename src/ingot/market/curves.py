"""Build QuantLib curves from immutable, already-resolved market definitions."""
from __future__ import annotations

from datetime import date
from typing import Mapping

try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc

from ingot.errors import UnsupportedInputError
from ingot.market.direct_zero_curve import build_direct_zero_curve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_pillars import select_typed_helper_rows
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_builders.term_helper import build_term_fra_helper, build_term_swap_helper
from ingot.market_builders.subperiod_swap_curve import has_subperiod_swap
from ingot.market_builders.future_helper import (
    build_source_future_helper, source_future_history, verify_source_future_prices,
)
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


def _term_index(index_name: str, tenor: str | None,
                forwarding_curve: ql.YieldTermStructureHandle,
                spec: SelectedCurveSpec) -> ql.IborIndex:
    try:
        convention = resolve_index(index_name, tenor=tenor)
        if convention.overnight or convention.currency != spec.currency:
            raise ValueError("term index does not match the selected curve currency")
        return make_index(convention.name, forwarding_curve=forwarding_curve,
                          override=spec.index_overrides.get(convention.name))
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported term index {index_name!r} for selected curve {spec.curve_id!r}: {exc}") from exc


def _make_helper_curve(asof: date, spec: SelectedCurveSpec,
                       quote_values: Mapping[str, float], *,
                       dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None
                       ) -> ql.YieldTermStructure:
    with (source_curve_ql_state(asof, at_par_coupons=spec.at_par_coupons),
          source_future_history(asof, spec, quote_values)):
        return _build_helper_curve(asof, spec, quote_values, dependency_curves=dependency_curves)


def _build_helper_curve(asof: date, spec: SelectedCurveSpec,
                        quote_values: Mapping[str, float], *,
                        with_evidence: bool = False,
                        dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None):
    """Build resolved deposit/OIS/FRA/swap helpers from selected market terms."""
    curve_id = spec.curve_id
    if has_subperiod_swap(spec):
        from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
        selected_quotes = {item.quote_id: quote_values[item.quote_id]
                           for item in spec.quote_specs if item.quote_id in quote_values}
        closure = build_helper_curve_with_cashflows(asof, spec, selected_quotes,
                                                   dependency_curves=dependency_curves)
        return (closure.curve, closure.pillars) if with_evidence else closure.curve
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
    dependencies = dict(dependency_curves or {})
    forward_curve = ql.RelinkableYieldTermStructureHandle()
    discount_handle = ql.YieldTermStructureHandle()
    has_swap_helper = any(segment.segment_type == "Swap" for segment in spec.helper_segments)
    if has_swap_helper and spec.discount_curve_id == curve_id:
        discount_handle = ql.YieldTermStructureHandle()
    elif has_swap_helper:
        if not spec.discount_curve_id:
            raise UnsupportedInputError(
                f"swap curve {curve_id!r} has no resolved discount dependency")
        dependency = dependencies.get(spec.discount_curve_id)
        if dependency is None:
            raise UnsupportedInputError(
                f"curve {curve_id!r} requires selected discount curve "
                f"{spec.discount_curve_id!r}")
        if dependency.referenceDate() != _date(asof):
            raise UnsupportedInputError("discount dependency has a different reference date")
        discount_handle = ql.YieldTermStructureHandle(dependency)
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

            if segment.segment_type == "Future" and segment.future is not None:
                helper, _ = build_source_future_helper(
                    spec, segment, quote_spec, float(quote_values[quote_id]), forward_curve, asof)
                if helper is not None:
                    helpers.append(helper)
                    helper_quotes.append((quote_id, float(quote_values[quote_id]), helper))
                continue

            if segment.segment_type == "FRA" and segment.fra is not None:
                if not quote_spec.forward_start_tenor or not quote_spec.index_tenor:
                    raise UnsupportedInputError(
                        f"FRA quote {quote_id!r} lacks resolved start or index tenor")
                index = _term_index(segment.fra.index_name, None, forward_curve, spec)
                if resolve_index(segment.fra.index_name).tenor != quote_spec.index_tenor:
                    raise UnsupportedInputError(
                        f"FRA quote {quote_id!r} index tenor disagrees with its convention")
                start = _period(quote_spec.forward_start_tenor)
                if start.units() not in {ql.Months, ql.Years} or start.length() <= 0:
                    raise UnsupportedInputError(
                        f"FRA quote {quote_id!r} has an unsupported start tenor")
                helper = build_term_fra_helper(quote, start, index, pillar_choice=segment.pillar_choice)
                helpers.append(helper)
                helper_quotes.append((quote_id, float(quote_values[quote_id]), helper))
                continue

            if segment.segment_type == "Swap" and segment.swap is not None:
                if segment.projection_curve not in {None, spec.curve_id}:
                    raise UnsupportedInputError("term swap helper cannot solve an external projection curve")
                if quote_spec.settlement_days is None or not quote_spec.index_tenor:
                    raise UnsupportedInputError(
                        f"swap quote {quote_id!r} lacks resolved settlement or index tenor")
                index = _term_index(segment.swap.index_name, None, forward_curve, spec)
                if resolve_index(segment.swap.index_name).tenor != quote_spec.index_tenor:
                    raise UnsupportedInputError(
                        f"swap quote {quote_id!r} index tenor disagrees with its convention")
                if not spec.discount_curve_id:
                    raise UnsupportedInputError(
                        f"swap curve {curve_id!r} has no resolved discount dependency")
                helper = build_term_swap_helper(
                    quote, period, index, discount_handle, segment.swap,
                    pillar_choice=segment.pillar_choice, at_par_coupons=spec.at_par_coupons)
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

    helper_quotes = select_typed_helper_rows(spec.helper_segments, helper_quotes)
    helpers = [row[2] for row in helper_quotes]
    if not helpers:
        raise UnsupportedInputError(
            f"curve {curve_id} has no available supported bootstrap quotes")
    curve = ql.PiecewiseLogLinearDiscount(
        _date(asof), helpers, _day_counter(spec.day_counter))
    if spec.extrapolate:
        curve.enableExtrapolation()
    if any(segment.segment_type in {"FRA", "Swap"} for segment in spec.helper_segments):
        forward_curve.linkTo(curve)
    curve.discount(curve.maxDate())
    verify_source_future_prices(asof, spec, curve, helper_quotes)
    if with_evidence:
        evidence_rows = []
        for quote_id, quote, helper in helper_quotes:
            implied = float(helper.impliedQuote())
            evidence_rows.append(HelperPillar(
                quote_id, quote,
                helper.pillarDate().to_date(),
                implied, implied - quote))
        evidence = tuple(evidence_rows)
        if any(abs(item.residual) > 1e-8 for item in evidence):
            raise ArithmeticError(f"{curve_id} helper failed independent quote repricing")
    # Relative-date helpers observe QuantLib's process-global Settings. Even
    # a piecewise curve constructed with a fixed reference date reboots its
    # helpers when evaluationDate changes. Freeze the *actual calibrated node
    # grid* before the caller restores that date; a fixed log-linear discount
    # curve has exactly the same interpolation, day count and extrapolation.
    frozen = DiscountCurveNodes.from_quantlib(curve.dates(), curve.data()).to_quantlib(
        curve.dayCounter(), extrapolate=curve.allowsExtrapolation())
    return (frozen, evidence) if with_evidence else frozen


def build_helper_curve_with_evidence(
    asof: date, spec: SelectedCurveSpec, quote_values: Mapping[str, float], *,
    dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None,
) -> tuple[ql.YieldTermStructure, tuple[HelperPillar, ...]]:
    """Return fixed calibrated nodes and independently repriced helper evidence."""
    with (source_curve_ql_state(asof, at_par_coupons=spec.at_par_coupons),
          source_future_history(asof, spec, quote_values)):
        result = _build_helper_curve(asof, spec, quote_values, with_evidence=True,
                                     dependency_curves=dependency_curves)
        assert isinstance(result, tuple)
        return result


def _make_curve(asof: date, spec: SelectedCurveSpec,
                quote_values: Mapping[str, float], *,
                dependency_curves: Mapping[str, ql.YieldTermStructure] | None = None
                ) -> ql.YieldTermStructure:
    """Build a curve from its selected immutable ORE configuration snapshot."""
    if spec.zero_convention is None:
        return _make_helper_curve(asof, spec, quote_values,
                                  dependency_curves=dependency_curves)
    return build_direct_zero_curve(asof, spec, quote_values)


__all__ = ["_make_curve"]
