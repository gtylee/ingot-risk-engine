"""One deterministic native swap evaluator, with reusable contractual geometry."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.ore_swap import (
    PreparedSwapLegGeometry, SwapLegInput, evaluate_ore_swap_leg,
)
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.conventions.registry import IndexConventionRegistry
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.analytics_results import NativeCashflowValuation, NativeTradeValuation
from ingot.domain.context import ValuationContext
from ingot.domain.trades import Swap, SwapLeg
from ingot.errors import UnsupportedAnalyticsError


@dataclass(frozen=True, slots=True)
class NativeSwapGeometryKey:
    """Exact dated geometry; notional, fixed rate and spread are economics."""

    asof: date
    index_registry_identity: str
    legs: tuple[SwapLeg, ...]

    def __post_init__(self):
        legs = tuple(self.legs)
        if (type(self.asof) is not date or not isinstance(self.index_registry_identity, str)
                or not self.index_registry_identity or not legs
                or any(not isinstance(leg, SwapLeg) for leg in legs)):
            raise ValueError("geometry key requires exact dated contractual swap legs")
        object.__setattr__(self, "legs", legs)


@dataclass(frozen=True, slots=True)
class PreparedNativeSwapGeometry:
    """No live QL handles, only the existing resolved immutable coupon schedules."""

    key: NativeSwapGeometryKey
    legs: tuple[PreparedSwapLegGeometry, ...]
    required_fixings: tuple[tuple[str, date], ...]
    runtime_identity: str

    def __post_init__(self):
        legs = tuple(self.legs)
        keys = tuple(tuple(key) for key in self.required_fixings)
        if (not isinstance(self.runtime_identity, str) or not self.runtime_identity
                or not isinstance(self.key, NativeSwapGeometryKey) or len(legs) != len(self.key.legs)
                or any(not isinstance(geometry, PreparedSwapLegGeometry) for geometry in legs)
                or len(keys) != len(set(keys))
                or any(len(key) != 2 or not isinstance(key[0], str)
                       or type(key[1]) is not date or key[1] > self.key.asof for key in keys)):
            raise ValueError("prepared swap geometry and fixing dependencies differ from dated key")
        object.__setattr__(self, "legs", legs)
        object.__setattr__(self, "required_fixings", keys)


def native_swap_geometry_key(
    trade: Swap, context: ValuationContext, index_conventions: IndexConventionRegistry,
) -> NativeSwapGeometryKey:
    if not isinstance(trade, Swap) or not isinstance(context, ValuationContext):
        raise TypeError("typed swap and valuation context required")
    if not isinstance(index_conventions, IndexConventionRegistry):
        raise TypeError("typed index registry required")
    # The prepared QL evaluator accepts variations in just these economics;
    # never share schedules across changed calendar, payer, index or dates.
    normalized = tuple(replace(leg, notional=1., spread=0.,
                               fixed_rate=0. if leg.leg_type == "fixed" else None)
                       for leg in trade.legs)
    return NativeSwapGeometryKey(
        asof=context.asof, index_registry_identity=index_conventions.binding_identity,
        legs=normalized)


def _overnight_fixing_dates(geometry: PreparedSwapLegGeometry):
    """The isolated native worker's actual overnight index/fixing geometry."""
    terms = geometry.terms
    from ingot.cashflows.ql_evaluation_worker import _overnight_index
    index = _overnight_index(
        terms.index_name, ql.YieldTermStructureHandle(), terms.fixing_days,
        asdict(terms.index_override) if terms.index_override is not None else None)
    counter = day_counter(terms.coupon_day_count)
    for coupon in geometry.coupons:
        ql_coupon = ql.OvernightIndexedCoupon(
            ql.Date.from_date(coupon.payment_date), 1.,
            ql.Date.from_date(coupon.accrual_start), ql.Date.from_date(coupon.accrual_end),
            index, dayCounter=counter)
        yield from (day.to_date() for day in ql_coupon.fixingDates())


def required_leg_fixings(
    geometry: PreparedSwapLegGeometry, asof: date,
    *, coupon_numbers: frozenset[int] | None = None,
) -> tuple[tuple[str, date], ...]:
    """Historical dependencies, including settled coupons if requested."""
    terms = geometry.terms
    if terms.index_name is None:
        return ()
    index = resolve_index(terms.index_name, override=terms.index_override)
    if index.overnight:
        if coupon_numbers is not None:
            raise UnsupportedAnalyticsError("selected overnight fixing subset not implemented")
        days = _overnight_fixing_dates(geometry)
    else:
        days = (row.index_dates.fixing_date for row in geometry.coupons
                if coupon_numbers is None or row.number in coupon_numbers)
    return tuple(sorted({(terms.index_name, day) for day in days if day <= asof}))


def prepare_native_swap_geometry(
    trade: Swap, context: ValuationContext, index_conventions: IndexConventionRegistry,
) -> PreparedNativeSwapGeometry:
    """Compile the actual schedule once and record exact historical fixing dates."""
    runtime_identity = quantlib_runtime_identity()
    key = native_swap_geometry_key(trade, context, index_conventions)
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date.from_date(context.asof)
        legs = tuple(PreparedSwapLegGeometry(native_swap_schedule(leg, index_conventions))
                     for leg in key.legs)
        fixings = tuple(sorted({item for leg in legs
                                for item in required_leg_fixings(leg, context.asof)}))
    finally:
        settings.evaluationDate = previous
    if quantlib_runtime_identity() != runtime_identity:
        raise ValueError("QuantLib runtime changed during native swap geometry preparation")
    return PreparedNativeSwapGeometry(key, legs, fixings, runtime_identity)


def price_native_swap(
    trade: Swap, *, context: ValuationContext, settings, configuration,
    curves: Mapping[str, DatedDiscountCurveInput],
    index_conventions: IndexConventionRegistry,
    fixing_history: Mapping[tuple[str, date], float],
    prepared_geometry: PreparedNativeSwapGeometry | None = None,
) -> tuple[NativeTradeValuation, tuple[NativeCashflowValuation, ...]]:
    """Use the ordinary native QL leg evaluator, retaining exact row order.

    The return currency is the swap's own currency. A caller of a separate
    multicurrency API must explicitly convert the finished local NPV.
    """
    if not isinstance(trade, Swap):
        raise TypeError("native swap valuation requires typed Swap")
    currencies = {leg.currency for leg in trade.legs}
    if len(currencies) != 1:
        raise UnsupportedAnalyticsError("native deterministic pricing supports local swaps only")
    if prepared_geometry is not None and (
            not isinstance(prepared_geometry, PreparedNativeSwapGeometry)
            or prepared_geometry.key != native_swap_geometry_key(trade, context, index_conventions)):
        raise ValueError("prepared native swap geometry differs from actual dated trade")
    if prepared_geometry is not None and prepared_geometry.runtime_identity != quantlib_runtime_identity():
        raise ValueError("QuantLib runtime changed; rebuild prepared native swap geometry")
    trade_rows = []
    for leg_no, leg in enumerate(trade.legs):
        try:
            discount_id = configuration.discount_curves[leg.currency]
            discount = curves[discount_id]
            projections = {}
            if leg.leg_type == "float":
                index = (leg.index or "").upper()
                projection_id = configuration.projection_curves[index]
                projections[index] = curves[projection_id]
        except KeyError as exc:
            raise ValueError(f"missing explicit market binding for swap leg: {exc.args[0]}") from exc
        geometry = prepared_geometry.legs[leg_no] if prepared_geometry is not None else None
        # Reconstruct the cheap actual terms for the existing evaluator's
        # matching guard. Cached coupon geometry may never supply economics
        # or change a caller's selected conventions.
        terms = native_swap_schedule(leg, index_conventions)
        typed_leg = SwapLegInput(trade.trade_id, leg_no + 1, leg.currency, terms)
        values = evaluate_ore_swap_leg(
            typed_leg, asof=context.asof,
            global_fixings=fixing_history, discount_curve=discount,
            projection_curves=projections, today_fixing=settings.today_fixing,
            include_settled_payment=settings.include_settlement_date_flows,
            use_at_par_coupons_curves=settings.use_at_par_coupons_curves,
            use_at_par_coupons_trades=settings.use_at_par_coupons_trades,
            prepared_geometry=geometry)
        for value in values:
            trade_rows.append(NativeCashflowValuation(
                value.trade_id, value.leg_number, value.coupon_number,
                value.accrual_start, value.accrual_end, value.payment_date,
                value.signed_amount, value.signed_accrued_amount, value.signed_npv,
                value.coupon_rate, value.accrual_fraction, value.currency,
                value.fixing_date, value.fixing_value, value.fixing_source,
                value.settled, value.flow_type, value.discount_source_identity,
                value.forward_source_identity))
    if prepared_geometry is not None and prepared_geometry.runtime_identity != quantlib_runtime_identity():
        raise ValueError("QuantLib runtime changed during prepared native swap valuation")
    npv = sum(row.signed_npv for row in trade_rows)
    if not isfinite(npv):
        raise ValueError(f"non-finite portfolio valuation for {trade.trade_id!r}")
    return NativeTradeValuation(trade.trade_id, next(iter(currencies)), npv), tuple(trade_rows)


__all__ = ["NativeSwapGeometryKey", "PreparedNativeSwapGeometry", "native_swap_geometry_key",
           "prepare_native_swap_geometry", "required_leg_fixings", "price_native_swap"]
