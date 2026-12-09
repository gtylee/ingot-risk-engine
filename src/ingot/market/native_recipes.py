"""Resolve typed caller-owned quote recipes using reusable rate helpers."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import date
from inspect import getsource
from functools import lru_cache
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention, _ql_date, _pydate
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.market_builders.helper_curve import bootstrap_helper_curve
from ingot.market.native_inputs import DatedCurve, MarketInputs, MarketConfiguration
from ingot.market.native_recipe_types import (
    DepositQuote, SwapRateQuote, NativeCurveRecipe, NativeCurveCalibration, _FREQUENCIES,
    native_curve_recipe_provenance,
)
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.par_instruments import _without_todays_fixing
from ingot.market_graph.cache import MarketBuildCache, stable_digest
from ingot.market_graph.native_curves import NativeIncrementalCurveResult, resolve_incremental_native_curve_graph


def _ql_curve(curve: DatedCurve):
    dates, dfs = zip(*curve.knots)
    result = ql.DiscountCurve([_ql_date(day) for day in dates], list(dfs),
                              day_counter(curve.day_count))
    if curve.extrapolate:
        result.enableExtrapolation()
    return result


@contextmanager
def _native_curve_helpers(
    asof: date, recipe: NativeCurveRecipe, *,
    discount_curve: DatedCurve | None,
    geometry_only: bool,
):
    """One helper factory; geometry-only mode never prices an instrument."""
    if not isinstance(recipe, NativeCurveRecipe) or type(asof) is not date:
        raise TypeError("calendar asof and typed native curve recipe required")
    if not geometry_only and (recipe.discount_curve_id is None) != (discount_curve is None):
        raise ValueError("swap helper discount dependency must be supplied explicitly")
    if geometry_only and discount_curve is not None:
        raise ValueError("helper geometry must not bind a market discount curve")
    dependency = None
    handle = ql.YieldTermStructureHandle()
    if discount_curve is not None:
        if (not isinstance(discount_curve, DatedCurve)
                or discount_curve.curve_id != recipe.discount_curve_id
                or discount_curve.currency != recipe.currency):
            raise ValueError("helper discount dependency does not match selected recipe")
        dependency = discount_curve.resolve(asof).source_identity
        handle = ql.YieldTermStructureHandle(_ql_curve(discount_curve))
    previous_date = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = _ql_date(asof)
        with coupon_mode(recipe.use_at_par_coupons), ExitStack() as stack:
            entries = []
            cleared_indices = set()
            for quote in recipe.quotes:
                if isinstance(quote, DepositQuote):
                    helper = ql.DepositRateHelper(
                        quote.rate, ql.Period(quote.tenor), quote.settlement_days,
                        _calendar(quote.calendar), _convention(quote.convention),
                        quote.end_of_month, day_counter(quote.day_count))
                else:
                    index = make_index(quote.index_name)
                    if quote.settlement_days < index.fixingDays():
                        raise ValueError("swap helper start requires an historical fixing")
                    if index.name() not in cleared_indices:
                        stack.enter_context(_without_todays_fixing(index, _ql_date(asof)))
                        cleared_indices.add(index.name())
                    helper = ql.SwapRateHelper(
                        quote.rate, ql.Period(quote.tenor), _calendar(quote.calendar),
                        _FREQUENCIES[quote.fixed_tenor], _convention(quote.convention),
                        day_counter(quote.fixed_day_count), index,
                        ql.QuoteHandle(), ql.Period(0, ql.Days), handle,
                        quote.settlement_days, ql.Pillar.LastRelevantDate, ql.Date(),
                        quote.end_of_month, not recipe.use_at_par_coupons,
                        _convention(quote.float_convention))
                    first = ql.as_floating_rate_coupon(helper.swap().floatingLeg()[0])
                    if first is None or first.fixingDate() < _ql_date(asof):
                        raise ValueError("swap helper requires an unsupported historical fixing")
                    if (discount_curve is not None and not discount_curve.extrapolate
                            and _pydate(helper.latestDate()) > discount_curve.knots[-1][0]):
                        raise ValueError("swap helper exceeds external discount curve horizon")
                entries.append((quote.quote_id, quote.rate, helper, 1.0))
            entries.sort(key=lambda row: row[2].latestDate())
            if len({row[2].latestDate().serialNumber() for row in entries}) != len(entries):
                raise ValueError("duplicate curve helper pillar")
            yield tuple(entries), dependency
    finally:
        ql.Settings.instance().evaluationDate = previous_date


@contextmanager
def native_curve_helpers(
    asof: date, recipe: NativeCurveRecipe, *,
    discount_curve: DatedCurve | None = None,
):
    """Yield live QL helpers only during the explicit source-bound build context."""
    with _native_curve_helpers(asof, recipe, discount_curve=discount_curve,
                               geometry_only=False) as resolved:
        yield resolved


def native_curve_geometry_receipt(asof: date, recipe: NativeCurveRecipe) -> tuple:
    """Exact resolved helper geometry for cache keys; no pricing/bootstrap.

    Building dates with the same native helper factory captures effective
    QuantLib holiday amendments and hidden index value/maturity conventions.
    The empty discount handle is used only for dates/periods, never for
    evaluating quotes or discount factors. A real external curve is still
    mandatory for the primal bootstrap.
    """
    settings = ql.Settings.instance()
    runtime = (ql.__version__, settings.includeReferenceDateEvents,
               settings.includeTodaysCashFlows)
    rows = []
    source_rows = {quote.quote_id: quote for quote in recipe.quotes}
    with _native_curve_helpers(asof, recipe, discount_curve=None,
                               geometry_only=True) as (entries, _):
        for identity, _, helper, _ in entries:
            quote = source_rows[identity]
            dates = tuple(_pydate(day) for day in (
                helper.earliestDate(), helper.maturityDate(),
                helper.pillarDate(), helper.latestRelevantDate(), helper.latestDate()))
            fixed, floating = (), ()
            if isinstance(quote, SwapRateQuote):
                swap = helper.swap()

                def coupon_geometry(cashflow):
                    coupon = ql.as_coupon(cashflow)
                    if coupon is None:
                        raise ValueError("native curve geometry requires ordinary coupon cashflows")
                    return (_pydate(coupon.date()), _pydate(coupon.accrualStartDate()),
                            _pydate(coupon.accrualEndDate()),
                            _pydate(coupon.referencePeriodStart()),
                            _pydate(coupon.referencePeriodEnd()),
                            float(coupon.accrualPeriod()), float(coupon.nominal()))

                fixed = tuple(coupon_geometry(cf) for cf in swap.fixedLeg())
                index = make_index(quote.index_name)
                projected = []
                for cf in swap.floatingLeg():
                    coupon = ql.as_floating_rate_coupon(cf)
                    if coupon is None:
                        raise ValueError("native curve geometry requires term-index coupons")
                    value, maturity, accrual = ql_ibor_coupon_projection_period(
                        index, coupon.fixingDate(), coupon.accrualEndDate(),
                        fixing_days=coupon.fixingDays(), at_par=recipe.use_at_par_coupons)
                    projected.append((*coupon_geometry(cf), _pydate(coupon.fixingDate()),
                                      _pydate(value), _pydate(maturity), float(accrual),
                                      float(coupon.gearing()), float(coupon.spread())))
                floating = tuple(projected)
            rows.append((identity, dates, fixed, floating))
    return runtime, tuple(rows)


def build_native_curve(
    asof: date, recipe: NativeCurveRecipe, *,
    discount_curve: DatedCurve | None = None,
) -> tuple[DatedCurve, NativeCurveCalibration]:
    """Build and independently reprice each resolved helper; return no QL handles."""
    with native_curve_helpers(asof, recipe, discount_curve=discount_curve) as (entries, dependency):
        frozen, pillars = bootstrap_helper_curve(
            recipe.curve_id, entries, asof=_ql_date(asof),
            day_counter=day_counter(recipe.day_count), extrapolate=recipe.extrapolate)
        nodes = tuple((_pydate(day), float(df)) for day, df in frozen.nodes())
    result = DatedCurve(recipe.curve_id, recipe.currency, nodes, recipe.day_count,
                       extrapolate=recipe.extrapolate,
                       provenance=native_curve_recipe_provenance(asof, recipe, dependency))
    evidence = NativeCurveCalibration(
        recipe.curve_id, result.resolve(asof).source_identity, pillars, dependency)
    return result, evidence


def resolve_native_curves(market: MarketInputs) -> tuple[Mapping[str, DatedCurve],
                                                         tuple[NativeCurveCalibration, ...]]:
    """Topologically resolve all recipes once from explicit caller-owned inputs."""
    pending = {curve.curve_id: curve for curve in market.curves
               if isinstance(curve, NativeCurveRecipe)}
    built = {curve.curve_id: curve for curve in market.curves if isinstance(curve, DatedCurve)}
    evidence = []
    while pending:
        ready = [spec for spec in pending.values()
                 if spec.discount_curve_id is None or spec.discount_curve_id in built]
        if not ready:
            raise ValueError("curve recipes have missing or cyclic discount dependencies")
        for spec in ready:
            curve, entry = build_native_curve(
                market.asof, spec, discount_curve=built.get(spec.discount_curve_id))
            built[spec.curve_id] = curve
            evidence.append(entry)
            del pending[spec.curve_id]
    return MappingProxyType(built), tuple(evidence)


# Capture actual owners once (instrumentation wrappers may count build calls).
# Fingerprint lazily so legacy cold import does not require source inspection.
_NATIVE_CURVE_BUILD_OWNERS = (
    _native_curve_helpers, native_curve_geometry_receipt, build_native_curve,
    bootstrap_helper_curve, DatedCurve.resolve, make_index, _without_todays_fixing,
    coupon_mode, native_curve_recipe_provenance)


@lru_cache(maxsize=1)
def _native_curve_builder_fingerprint() -> str:
    """Bind actual executable helper/build owners and native runtime version."""
    return stable_digest((
        "native-inline-curve-builder-v1", ql.__version__,
        *(getsource(owner) for owner in _NATIVE_CURVE_BUILD_OWNERS),
    ))


def resolve_native_curves_incremental(
    market: MarketInputs, *, cache: MarketBuildCache,
    market_configuration: MarketConfiguration | None = None,
) -> NativeIncrementalCurveResult:
    """Reuse exact immutable physical curve artifacts with independent lineage."""
    return resolve_incremental_native_curve_graph(
        market, cache=cache, market_configuration=market_configuration,
        build_curve=build_native_curve, geometry_receipt=native_curve_geometry_receipt,
        builder_hash=_native_curve_builder_fingerprint())


__all__ = ["build_native_curve", "resolve_native_curves", "resolve_native_curves_incremental"]
