"""Incremental deterministic native trade pricing on materialized physical curves.

Geometry, local valuation, and reporting conversion have separate exact keys.
The state contains only the currently live portfolio, not a growing history.
A market-source or trade change never relies on a changed-ID hint; keys are
re-derived from the actual typed inputs and selected physical curve receipts.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import QuantLib as ql

from ingot.cashflows.native_swap_pricing import (
    PreparedNativeSwapGeometry, native_swap_geometry_key, prepare_native_swap_geometry,
    price_native_swap, required_leg_fixings,
)
from ingot.cashflows.ore_swap import _discount
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.trades import FXForward, Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.incremental.deterministic_types import (
    BondDependencyGeometry, DeterministicPricingState, DeterministicTradeValue,
    FxLocalLegValue, LocalPricingKey, LocalTradePricing, ReportingPricingKey, TradePricingEntry,
)
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipe_types import NativeCurveRecipe, native_curve_recipe_provenance
from ingot.conventions.daycounts import day_counter
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.native_product_pricing import price_native_bond
from ingot.products.bond_cashflows import compile_bond_cashflows
from ingot.products.bond_terms import BondContract
from ingot.products.fx_forward import deliverable_fx_forward_value


def _require_request(request):
    if not isinstance(request, (AnalyticsRequest, CrossCurrencyLgmRequest)):
        raise TypeError("incremental deterministic pricing requires a typed native request")
    allowed = (Swap, BondContract) if isinstance(request, AnalyticsRequest) else (Swap, FXForward)
    for trade in request.portfolio.trades:
        if not isinstance(trade, allowed):
            raise UnsupportedAnalyticsError(
                f"incremental deterministic pricing does not support {type(trade).__name__}")
        if isinstance(trade, BondContract):
            if request.market.index_conventions:
                raise UnsupportedAnalyticsError("configured index registry is not yet supported for native bonds")
            if trade.credit_curve_id is not None or any(
                    request.market.index_conventions.resolve(index).overnight for index in trade.floating_indices):
                raise UnsupportedAnalyticsError("incremental bonds require credit-free fixed/term coupons")
    return tuple(request.portfolio.trades)


def _materialized_curves(request, built):
    if not isinstance(built, Mapping):
        raise TypeError("materialized physical DatedCurve mapping required")
    result = dict(built)
    source = {curve.curve_id: curve for curve in request.market.curves}
    if set(result) != set(source):
        raise ValueError("materialized physical curve IDs differ from market request")
    for key, curve in result.items():
        claimed = source[key]
        if (not isinstance(curve, DatedCurve) or curve.curve_id != key
                or curve.currency != claimed.currency
                or isinstance(claimed, DatedCurve) and claimed != curve):
            raise ValueError("materialized physical curve differs from selected market source")
    inputs = {key: curve.resolve(request.context.asof) for key, curve in result.items()}
    for key, recipe in source.items():
        if not isinstance(recipe, NativeCurveRecipe):
            continue
        dependency = (inputs[recipe.discount_curve_id].source_identity
                      if recipe.discount_curve_id is not None else None)
        curve = result[key]
        if (curve.provenance != native_curve_recipe_provenance(request.context.asof, recipe, dependency)
                or curve.extrapolate != recipe.extrapolate
                or day_counter(curve.day_count).name() != day_counter(recipe.day_count).name()):
            raise ValueError("materialized quote curve provenance differs from selected recipe/dependency")
    return result, inputs


def _history(request, trades):
    """Preserve native worker boundary checks, even when an unused value changes."""
    asof = request.context.asof
    history = {key: value for key, value in request.market.fixings.items()
               if request.settings.today_fixing == "historical" or key[1] < asof}
    indices = {leg.index for trade in trades if isinstance(trade, Swap)
               for leg in trade.legs if leg.leg_type == "float"}
    indices.update(index for trade in trades if isinstance(trade, BondContract)
                   for index in trade.floating_indices)
    calendars = {}
    for (index, day), _ in history.items():
        if index not in indices:
            continue
        if index not in calendars:
            calendars[index] = request.market.index_conventions.make(index)
        # Native workers install all observations for a consumed index;
        # malformed unused dates cannot silently turn a cold error into a hit.
        if not calendars[index].isValidFixingDate(ql.Date.from_date(day)):
            raise ValueError(f"invalid historical fixing date for {index}: {day}")
    return history


def _bond_geometry_key(trade, request):
    return (trade, request.context.asof, request.settings.include_settlement_date_flows)


def _prepare_bond_geometry(trade, request):
    compiled = compile_bond_cashflows(trade)
    asof = request.context.asof
    include_today = request.settings.include_settlement_date_flows
    selected = {}
    for plan in compiled.coupons:
        if plan.coupon.payment_date > asof or (include_today and plan.coupon.payment_date == asof):
            selected.setdefault(plan.leg_number, set()).add(plan.coupon.number)
    fixings = tuple(sorted({
        fixing for leg_no, numbers in selected.items()
        for fixing in required_leg_fixings(compiled.geometries[leg_no-1], asof,
                                          coupon_numbers=frozenset(numbers))
    }))
    return BondDependencyGeometry(trade, asof, include_today, fixings)


def _geometry_cache(previous):
    swap_geometry, bond_geometry = {}, {}
    if previous is not None:
        for entry in previous.entries.values():
            geometry = entry.geometry
            if isinstance(geometry, PreparedNativeSwapGeometry):
                swap_geometry[geometry.key] = geometry
            elif isinstance(geometry, BondDependencyGeometry):
                bond_geometry[(geometry.contract, geometry.asof,
                               geometry.include_settlement_date_flows)] = geometry
    return swap_geometry, bond_geometry


def _select_geometry(trade, request, swap_cache, bond_cache):
    if isinstance(trade, Swap):
        key = native_swap_geometry_key(trade, request.context, request.market.index_conventions)
        geometry = swap_cache.get(key)
        if geometry is not None:
            return geometry, False
        geometry = prepare_native_swap_geometry(trade, request.context, request.market.index_conventions)
        swap_cache[key] = geometry
        return geometry, True
    if isinstance(trade, BondContract):
        key = _bond_geometry_key(trade, request)
        geometry = bond_cache.get(key)
        if geometry is not None:
            return geometry, False
        geometry = _prepare_bond_geometry(trade, request)
        bond_cache[key] = geometry
        return geometry, True
    return None, False


def _role_receipts(trade, request, curves):
    config = request.market_configuration
    roles = []
    if isinstance(trade, Swap):
        for leg in trade.legs:
            roles.append((f"discount:{leg.currency}", config.discount_curves[leg.currency]))
            if leg.leg_type == "float":
                roles.append((f"projection:{leg.index}", config.projection_curves[leg.index]))
    elif isinstance(trade, FXForward):
        roles.extend((f"discount:{code}", config.discount_curves[code])
                     for code in (trade.bought_currency, trade.sold_currency))
    else:
        roles.extend((("reference", trade.reference_curve_id),
                      ("income", trade.income_curve_id or trade.reference_curve_id)))
        roles.extend((f"projection:{index}", config.projection_curves[index])
                     for index in trade.floating_indices)
    return tuple((role, key, curves[key].source_identity) for role, key in sorted(set(roles)))


def _local_key(trade, request, geometry, curves, history):
    if isinstance(trade, Swap):
        kind, economics = "Swap", trade.legs
        inputs = ()
    elif isinstance(trade, FXForward):
        kind = "FXForward"
        economics = (trade.maturity, trade.bought_currency, trade.bought_amount,
                     trade.sold_currency, trade.sold_amount)
        inputs = ()
    else:
        kind, economics = "Bond", (trade,)
        inputs = (request.product_market.security_for(trade),)
    fixing_keys = geometry.required_fixings if geometry is not None else ()
    fixing_values = tuple((name, day, history.get((name, day))) for name, day in fixing_keys
                          if request.settings.today_fixing == "historical" or day < request.context.asof)
    return LocalPricingKey(
        trade_id=trade.trade_id, product_type=kind, economic_terms=economics,
        asof=request.context.asof,
        settings=request.settings if geometry is not None else None,
        index_registry_identity=request.market.index_conventions.binding_identity if geometry is not None else None,
        curve_roles=_role_receipts(trade, request, curves), fixing_values=fixing_values,
        product_inputs=inputs)


def _price_local(trade, request, geometry, curves, resolved_market, history):
    if isinstance(trade, Swap):
        value, rows = price_native_swap(
            trade, context=request.context, settings=request.settings,
            configuration=request.market_configuration, curves=curves,
            index_conventions=request.market.index_conventions, fixing_history=history,
            prepared_geometry=geometry)
        return LocalTradePricing(value.trade_id, "Swap", value.currency, value.npv, cashflows=rows)
    if isinstance(trade, BondContract):
        value = price_native_bond(request, trade, resolved_market)
        return LocalTradePricing(trade.trade_id, "Bond", trade.currency, value.signed_npv, bond_value=value)
    if not isinstance(trade, FXForward):
        raise UnsupportedAnalyticsError("unsupported incremental local valuation")
    legs = []
    settled = trade.maturity <= request.context.asof
    for code, amount in ((trade.bought_currency, trade.bought_amount),
                         (trade.sold_currency, -trade.sold_amount)):
        curve = curves[request.market_configuration.discount_curves[code]]
        df = 0. if settled else _discount(curve, trade.maturity)
        legs.append(FxLocalLegValue(code, trade.maturity, amount, df, amount*df,
                                    curve.source_identity, settled))
    return LocalTradePricing(trade.trade_id, "FXForward", None, None, fx_legs=tuple(legs))


def _reporting_key(trade, request):
    if isinstance(trade, Swap):
        ccys = {leg.currency for leg in trade.legs}
    elif isinstance(trade, FXForward):
        ccys = {trade.bought_currency, trade.sold_currency}
    else:
        ccys = {trade.currency}
    reporting = request.context.base_currency
    spots = tuple(getattr(request, "spots", ()))
    selected = []
    for code in sorted(ccys - {reporting}):
        matches = [quote for quote in spots if {quote.base_currency, quote.quote_currency} == {code, reporting}]
        if len(matches) != 1:
            raise ValueError(f"no unique explicit reporting FX quote for {code}/{reporting}")
        selected.append(matches[0])
    return ReportingPricingKey(reporting, tuple(selected))


def _reporting_value(local, key):
    base = key.reporting_currency
    factors = {base: 1.0}
    for quote in key.spots:
        if quote.quote_currency == base:
            factors[quote.base_currency] = quote.rate
        else:
            factors[quote.quote_currency] = 1.0 / quote.rate
    if local.product_type == "FXForward":
        bought, sold = local.fx_legs
        npv = deliverable_fx_forward_value(
            bought.signed_amount, bought.discount_factor, factors[bought.currency],
            -sold.signed_amount, sold.discount_factor, factors[sold.currency])
    else:
        npv = local.npv * factors[local.currency]
    return DeterministicTradeValue(local, base, npv, key.spots)


def update_deterministic_pricing(
    request: AnalyticsRequest | CrossCurrencyLgmRequest, built: Mapping[str, DatedCurve], *,
    previous: DeterministicPricingState | None = None,
) -> DeterministicPricingState:
    """Incrementally reprice the explicitly supported native deterministic book.

    Materialized curves come from the existing resolver (the incremental graph
    is its authority for quote recipes). Dated inputs are checked directly
    against their immutable request. Only actual local valuation calls are
    counted as repricing. A spot-only change reuses local prices and just
    recomputes reporting conversion; changed netting metadata does not
    invalidate deterministic PV. Bond dependency geometry is retained, but
    the existing deterministic bond price still compiles its own schedule.
    QuantLib calendars and implicit global pricing conventions are mutable;
    reuse requires the exact captured runtime identity. A drifted generation
    must be reopened without previous state.
    """
    if previous is not None and not isinstance(previous, DeterministicPricingState):
        raise TypeError("previous deterministic pricing state required")
    runtime_identity = quantlib_runtime_identity()
    if previous is not None and previous.runtime_identity != runtime_identity:
        raise ValueError("QuantLib runtime changed; reopen deterministic pricing without previous state")
    trades = _require_request(request)
    built, curves = _materialized_curves(request, built)
    history = _history(request, trades)
    resolved_market = replace(request.market, curves=tuple(built.values()), fixings=history)
    swap_cache, bond_cache = _geometry_cache(previous)
    cached = previous.entries if previous is not None else {}
    entries = {}
    compiled, geometry_reused, repriced, reporting_recomputed, reused = [], [], [], [], []
    for trade in trades:
        tid = trade.trade_id
        geometry, created = _select_geometry(trade, request, swap_cache, bond_cache)
        if geometry is not None:
            (compiled if created else geometry_reused).append(tid)
        local_key = _local_key(trade, request, geometry, curves, history)
        reporting_key = _reporting_key(trade, request)
        old = cached.get(tid)
        if old is not None and old.local_key == local_key:
            if old.reporting_key == reporting_key:
                entries[tid] = old
                reused.append(tid)
                continue
            local = old.local
        else:
            local = _price_local(trade, request, geometry, curves, resolved_market, history)
            repriced.append(tid)
        value = _reporting_value(local, reporting_key)
        entries[tid] = TradePricingEntry(local_key, geometry, reporting_key, value)
        reporting_recomputed.append(tid)
    ids = tuple(trade.trade_id for trade in trades)
    deleted = tuple(tid for tid in cached if tid not in entries)
    if quantlib_runtime_identity() != runtime_identity:
        raise ValueError("QuantLib runtime changed during deterministic pricing; retry from a stable runtime")
    return DeterministicPricingState(
        context=request.context, runtime_identity=runtime_identity, ordered_trade_ids=ids, entries=entries,
        geometry_compiled_trade_ids=tuple(compiled), geometry_reused_trade_ids=tuple(geometry_reused),
        repriced_trade_ids=tuple(repriced), reporting_recomputed_trade_ids=tuple(reporting_recomputed),
        reused_trade_ids=tuple(reused), deleted_trade_ids=deleted)


__all__ = ["update_deterministic_pricing", "DeterministicPricingState"]
