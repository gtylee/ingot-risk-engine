"""Serial preparation of the native fixed/IBOR NPV tensor slice.

Existing native schedule and fixing helpers remain the source of conventions;
this compiler resolves them once and emits only immutable numerical geometry.
"""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.ore_swap import _fixed_amount_accrued, _floating_day_count
from ingot.cashflows.schedules import compile_schedule
from ingot.conventions.daycounts import year_fraction
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.risk_objective import RiskAxis
from ingot.domain.trades import Swap
from ingot.domain.valuation_ir import CurveBinding, ValuationIR
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve
from ingot.risk_factors.native_keys import native_zero_node_factor
from ingot.numerical.log_discount import PhysicalCurveNodes
from ingot.numerical.resolved_swap import LinearCashflow, ResolvedSwapNpv
from ingot.risk_factors.types import BuiltNodeKey, RiskFactorDefinition


def _qdate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _pydate(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


def _selection(request: AnalyticsRequest):
    """One ordered physical factor per curve/date, even across aliased roles."""
    bindings: dict[tuple, CurveBinding] = {}
    for trade in request.portfolio.trades:
        for leg in trade.legs:
            discount_id = request.market_configuration.discount_curves[leg.currency]
            bindings[(leg.currency, "discount", "")] = CurveBinding(leg.currency, "discount", discount_id)
            if leg.leg_type == "float":
                index = resolve_index(leg.index)
                if index.overnight:
                    raise UnsupportedAnalyticsError("first AAD slice supports term IBOR, not overnight coupons")
                _floating_day_count(leg.day_count)
                projection = request.market_configuration.projection_curves[leg.index]
                key = (leg.currency, "projection", index.name)
                binding = CurveBinding(leg.currency, "projection", projection, index.name)
                if key in bindings and bindings[key] != binding:
                    raise ValueError("conflicting curve bindings for one canonical index")
                bindings[key] = binding
    selected = {b.curve_id for b in bindings.values()}
    curves = {c.curve_id: c for c in request.market.curves}
    definitions, times, rates, sources, geometries = [], [], [], [], {}
    for curve_id in sorted(selected):
        curve = curves[curve_id]
        if not isinstance(curve, DatedCurve):
            raise UnsupportedAnalyticsError("first AAD slice requires explicit dated nodes, not curve-quote risk")
        positions = (0, *range(len(times) + 1, len(times) + len(curve.knots)))
        geometry = PhysicalCurveNodes(curve_id, curve.currency, curve.day_count, curve.knots,
                                      positions, curve.extrapolate, curve.provenance)
        if geometry.times != tuple(year_fraction(curve.day_count, request.context.asof, day)
                                   for day, _df in curve.knots[1:]):
            raise ValueError("physical curve node clocks differ from QuantLib convention")
        source_identity = curve.resolve(request.context.asof).source_identity
        if geometry.source_identity != source_identity:
            raise ValueError("physical curve snapshot differs from resolved native source")
        sources.append((curve_id, source_identity))
        times.extend(geometry.times)
        rates.extend(geometry.zero_rates)
        for day, _discount in curve.knots[1:]:
            definitions.append(RiskFactorDefinition(
                native_zero_node_factor(curve_id, day), "continuous_zero_rate",
                "decimal_rate", curve.currency, "built_curve_node",
                BuiltNodeKey(f"{curve_id}/{day.isoformat()}"),
            ))
        geometries[curve_id] = geometry
    selection = ValuationIR(
        request.context.asof, request.context.base_currency, "deterministic_present_value",
        request.market_configuration.configuration_id,
        tuple(bindings[key] for key in sorted(bindings)), tuple(sources), RiskAxis(tuple(definitions)),
    )
    return selection, geometries, tuple(times), tuple(rates)


def _resolve_leg(request, trade, leg_number, leg, geometries):
    asof = request.context.asof
    terms = native_swap_schedule(leg)
    coupons = compile_schedule(terms)
    discount = geometries[request.market_configuration.discount_curves[leg.currency]]
    index = make_index(leg.index) if leg.leg_type == "float" else None
    projection = (geometries[request.market_configuration.projection_curves[leg.index]]
                  if index is not None else None)
    sign = -1.0 if leg.payer else 1.0
    flows = []
    for coupon in coupons:
        payment = coupon.payment_date
        # Match the native IBOR coupon contract before filtering payments:
        # settled coupons are still validated by the ordinary QL worker.
        if index is not None and payment < coupon.accrual_end:
            raise ValueError("native term IBOR requires payment no earlier than accrual end")
        settled = payment < asof or (payment == asof and not request.settings.include_settlement_date_flows)
        fixing, history = None, None
        if index is not None:
            fixing = coupon.index_dates.fixing_date
            historical = fixing < asof or (fixing == asof and request.settings.today_fixing == "historical")
            if historical:
                try:
                    history = request.market.fixings[(leg.index, fixing)]
                except KeyError as exc:
                    raise ValueError(f"missing required historical fixing {leg.index} {fixing}") from exc
        if settled:
            continue
        payment_point = discount.point(payment)
        if index is None:
            # Preserve the existing QuantLib fixed coupon amount, including
            # its contractual day count and stub convention, outside the graph.
            amount, _, _, coupon_accrual = _fixed_amount_accrued(coupon, terms, asof)
            flows.append(LinearCashflow(
                trade.trade_id, leg_number, coupon.number, payment,
                coupon.accrual_start, coupon.accrual_end, coupon_accrual,
                None, "fixed", None, payment_point, known_signed_amount=sign * amount))
        elif history is not None:
            amount = sign * terms.notional * coupon.coupon_accrual * (history + terms.spread)
            flows.append(LinearCashflow(
                trade.trade_id, leg_number, coupon.number, payment,
                coupon.accrual_start, coupon.accrual_end, coupon.coupon_accrual,
                fixing, "historical", leg.index, payment_point, observed_fixing=history,
                known_signed_amount=amount))
        else:
            fixing_days = index.fixingDays() if terms.fixing_days is None else terms.fixing_days
            start, end, accrual = ql_ibor_coupon_projection_period(
                index, _qdate(fixing), _qdate(coupon.accrual_end), fixing_days=fixing_days,
                at_par=request.settings.use_at_par_coupons_trades)
            flows.append(LinearCashflow(
                trade.trade_id, leg_number, coupon.number, payment,
                coupon.accrual_start, coupon.accrual_end, coupon.coupon_accrual,
                fixing, "projected", leg.index,
                payment_point, projection.point(_pydate(start)), projection.point(_pydate(end)),
                index_value_date=_pydate(start), index_maturity_date=_pydate(end),
                index_accrual=accrual, signed_nominal_accrual=sign * terms.notional * coupon.coupon_accrual,
                spread=terms.spread))
    return flows


def prepare_swap_npv(request: AnalyticsRequest) -> ResolvedSwapNpv:
    """Compile a bounded deterministic native fixed/IBOR portfolio once."""
    if not isinstance(request, AnalyticsRequest):
        raise TypeError("typed AnalyticsRequest required")
    if (not request.analytics.pricing or request.analytics.advanced
            or any(not isinstance(trade, Swap) for trade in request.portfolio.trades)):
        raise UnsupportedAnalyticsError("first AAD slice is deterministic fixed/IBOR swap NPV only")
    selection, geometries, times, rates = _selection(request)
    flows = tuple(
        flow for trade in request.portfolio.trades
        for leg_number, leg in enumerate(trade.legs, start=1)
        for flow in _resolve_leg(request, trade, leg_number, leg, geometries)
    )
    return ResolvedSwapNpv(selection, tuple(t.trade_id for t in request.portfolio.trades),
                           times, rates, flows, tuple(geometries.values()))
