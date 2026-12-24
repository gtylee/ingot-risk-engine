"""Pure valuation of market-evaluated rates cashflows and FX forwards."""

from __future__ import annotations

from math import isclose, isfinite

from ingot.domain import (
    CompiledCashflow,
    CapFloorTrade,
    EvaluatedFXForward,
    FXForward,
    FXSwapCashflow,
    FXSwap,
    FXSwapLegValuation,
    PricedCashflow,
    PricingResult,
    RunRequest,
    Swap,
    TradeValuation,
    ValuationContext,
)


from ingot.market.fx import fx_spot_conversion_factor
from ingot.products.fx_forward import deliverable_fx_forward_value


class UnsupportedConfiguration(ValueError):
    """Raised when a request is outside the explicitly supported MVP."""


def price(
    context: ValuationContext | RunRequest,
    trades_or_flows: tuple | list,
    flows: tuple[CompiledCashflow | EvaluatedFXForward, ...] | None = None,
    built_market: object | None = None,
) -> PricingResult:
    """Price evaluated instruments, with all ``npvs`` expressed in base CCY.

    Each single-currency rates trade is valued on its local discount and
    projection curves and translated once using the bound as-of FX factor.
    Mixed-currency legs within one swap remain outside this ordinary kernel.
    FX forwards are deliverable two-currency exchanges. Price the traded
    cross in its local NPV currency before translating that value once into
    the reporting currency; independent cross quotes need not remain
    arbitrage-consistent through sensitivity shocks.
    """
    # Compatibility facade for the original API; new engine calls pass only
    # explicit typed valuation inputs and a built market snapshot.
    if isinstance(context, RunRequest):
        request = context
        context, portfolio, evaluated_flows = request.context, request.portfolio, tuple(trades_or_flows)
    else:
        if not isinstance(context, ValuationContext):
            raise TypeError("context must be a ValuationContext")
        portfolio, evaluated_flows = tuple(trades_or_flows), tuple(flows or ())
        if built_market is None or getattr(built_market, "asof", None) != context.asof:
            raise ValueError("explicit BuiltMarket with a matching as-of date is required")
    flows = evaluated_flows
    flows = tuple(flows)
    if any(not isinstance(flow, (CompiledCashflow, EvaluatedFXForward)) for flow in flows):
        raise TypeError("flows must contain CompiledCashflow or EvaluatedFXForward values")

    if any(isinstance(trade, FXSwap) for trade in portfolio):
        if built_market is None:
            raise UnsupportedConfiguration("FX swap aggregation requires its bound BuiltMarket")
        if any(isinstance(trade, CapFloorTrade) for trade in portfolio):
            raise UnsupportedConfiguration("price FX swaps with linear trades before combining cap/floor valuations")
        components = tuple(
            component
            for trade in portfolio
            for component in (trade.components() if isinstance(trade, FXSwap) else (trade,))
        )
        component_result = price(context, components, flows, built_market)
        component_values = {value.trade_id: value for value in component_result.valuations}
        evaluated_fx = {flow.trade_id: flow for flow in flows
                        if isinstance(flow, EvaluatedFXForward)}
        grouped_ids = {component.trade_id for trade in portfolio if isinstance(trade, FXSwap)
                       for component in trade.components()}
        npvs = {trade_id: value for trade_id, value in component_result.npvs.items()
                if trade_id not in grouped_ids}
        valuations = [value for value in component_result.valuations
                      if value.trade_id not in grouped_ids]
        swap_legs = []
        swap_cashflows = []
        for trade in portfolio:
            if not isinstance(trade, FXSwap):
                continue
            near, far = trade.components()
            near_value, far_value = component_values[near.trade_id], component_values[far.trade_id]
            base_npv = near_value.npv_base + far_value.npv_base
            try:
                local_factor = fx_spot_conversion_factor(
                    built_market.fx_spots_asof, trade.near_bought_currency,
                    context.base_currency)
            except ValueError as exc:
                raise UnsupportedConfiguration(str(exc)) from exc
            local_npv = base_npv / local_factor
            npvs[trade.trade_id] = base_npv
            valuations.append(TradeValuation(
                trade_id=trade.trade_id, npv_local=local_npv,
                npv_currency=trade.near_bought_currency, npv_base=base_npv,
                notional=far_value.notional,
                notional_currency=far_value.notional_currency,
                notional_base=far_value.notional_base, maturity=trade.far_date,
            ))
            swap_legs.extend((
                FXSwapLegValuation(trade.trade_id, "near", near_value),
                FXSwapLegValuation(trade.trade_id, "far", far_value),
            ))
            for component, first_leg_no in ((near, 0), (far, 2)):
                market_value = evaluated_fx.get(component.trade_id)
                if market_value is None:
                    raise ValueError(f"missing evaluated FX swap component {component.trade_id!r}")
                payment_date = component.payment_date or component.maturity
                for leg_no, amount, currency, discount, fx_to_base in (
                    (first_leg_no, component.bought_amount, component.bought_currency,
                     market_value.bought_discount_factor, market_value.bought_fx_to_base),
                    (first_leg_no + 1, -component.sold_amount, component.sold_currency,
                     market_value.sold_discount_factor, market_value.sold_fx_to_base),
                ):
                    present_value = amount * discount
                    swap_cashflows.append(FXSwapCashflow(
                        trade.trade_id, leg_no, payment_date, currency, amount,
                        discount, present_value, fx_to_base, present_value * fx_to_base,
                    ))
        return PricingResult(context, tuple(portfolio), component_result.cashflows,
                             npvs, tuple(valuations), component_result.capfloor_valuations,
                             tuple(swap_legs), tuple(swap_cashflows))

    trades_by_id = {trade.trade_id: trade for trade in portfolio}
    npvs = {trade_id: 0.0 for trade_id in trades_by_id}
    local_npvs = {trade_id: 0.0 for trade_id in trades_by_id}
    valuation_ccy: dict[str, str] = {}
    seen: set[tuple[str, int, int]] = set()
    priced: list[PricedCashflow] = []
    fx_valuations: dict[str, TradeValuation] = {}
    swap_factors: dict[str, float] = {}
    for trade in portfolio:
        if not isinstance(trade, Swap):
            continue
        currency = trade.legs[0].currency
        if any(leg.currency != currency for leg in trade.legs):
            raise UnsupportedConfiguration("a swap with mixed leg currencies is not supported")
        if currency == context.base_currency:
            swap_factors[trade.trade_id] = 1.0
        else:
            if built_market is None:
                raise UnsupportedConfiguration("non-base swap valuation requires an explicit bound FX market")
            try:
                swap_factors[trade.trade_id] = fx_spot_conversion_factor(
                    built_market.fx_spots_asof, currency, context.base_currency)
            except ValueError as exc:
                raise UnsupportedConfiguration(str(exc)) from exc

    for evaluated in flows:
        if isinstance(evaluated, EvaluatedFXForward):
            trade = trades_by_id.get(evaluated.trade_id)
            if trade is None:
                raise ValueError(f"valuation refers to unknown trade {evaluated.trade_id!r}")
            if not isinstance(trade, FXForward):
                raise ValueError(f"FX valuation supplied for non-FX trade {evaluated.trade_id!r}")
            if evaluated.trade_id in fx_valuations:
                raise ValueError(f"duplicate FX valuation for {evaluated.trade_id!r}")
            # These factors map one unit of each contract currency into base.
            factors = {
                trade.bought_currency: evaluated.bought_fx_to_base,
                trade.sold_currency: evaluated.sold_fx_to_base,
            }
            try:
                local_factor = factors[evaluated.npv_currency]
                notional_factor = factors[evaluated.notional_currency]
            except KeyError as exc:
                raise ValueError("FX report currencies must match one of the forward currencies") from exc
            if trade.settlement == "Cash":
                fixing_forward = evaluated.cash_fixing_forward
                if fixing_forward is None:
                    raise ValueError("cash FX valuation requires an evaluated FX fixing forward")
                local_amount = (
                    trade.bought_amount - trade.sold_amount / fixing_forward
                    if evaluated.npv_currency == trade.bought_currency else
                    trade.bought_amount * fixing_forward - trade.sold_amount
                )
                payment_discount = (evaluated.bought_discount_factor
                                    if evaluated.npv_currency == trade.bought_currency
                                    else evaluated.sold_discount_factor)
                local_npv = local_amount * payment_discount
                base_npv = local_npv * local_factor
            else:
                base_npv = deliverable_fx_forward_value(
                    trade.bought_amount, evaluated.bought_discount_factor, evaluated.bought_fx_to_base,
                    trade.sold_amount, evaluated.sold_discount_factor, evaluated.sold_fx_to_base,
                )
                local_npv = base_npv / local_factor
            if (evaluated.bought_fx_to_sold is not None
                    and context.base_currency in (trade.bought_currency, trade.sold_currency)
                    and not isclose(evaluated.traded_fx_spot,
                                    evaluated.bought_fx_to_base / evaluated.sold_fx_to_base,
                                    rel_tol=1e-12, abs_tol=0.0)):
                raise UnsupportedConfiguration("traded FX spot differs from the same-pair reporting conversion")
            if (trade.settlement != "Cash" and evaluated.bought_fx_to_sold is not None
                    and context.base_currency not in (trade.bought_currency, trade.sold_currency)):
                # Native DiscountingFxForwardEngine values the exchange in
                # sold currency using the actual traded pair, not two
                # potentially independently shocked reporting conversions.
                sold_npv = deliverable_fx_forward_value(
                    trade.bought_amount, evaluated.bought_discount_factor, evaluated.traded_fx_spot,
                    trade.sold_amount, evaluated.sold_discount_factor, 1.0,
                )
                local_npv = (sold_npv if evaluated.npv_currency == trade.sold_currency
                             else sold_npv / evaluated.traded_fx_spot)
                base_npv = local_npv * local_factor
            notional_base = evaluated.notional * notional_factor
            if not all(isfinite(x) for x in (base_npv, local_npv, notional_base)):
                raise ValueError(f"non-finite valuation for FX trade {evaluated.trade_id!r}")
            npvs[trade.trade_id] += base_npv
            local_npvs[trade.trade_id] += local_npv
            valuation_ccy[trade.trade_id] = evaluated.npv_currency
            fx_valuations[trade.trade_id] = TradeValuation(
                trade_id=trade.trade_id,
                npv_local=local_npv,
                npv_currency=evaluated.npv_currency,
                npv_base=base_npv,
                notional=evaluated.notional,
                notional_currency=evaluated.notional_currency,
                notional_base=notional_base,
                maturity=evaluated.maturity or trade.maturity,
            )
            continue

        flow = evaluated
        trade = trades_by_id.get(flow.trade_id)
        if trade is None:
            raise ValueError(f"cashflow refers to unknown trade {flow.trade_id!r}")
        if not isinstance(trade, Swap):
            raise ValueError(f"cashflow supplied for non-swap trade {flow.trade_id!r}")
        key = (flow.trade_id, flow.leg_no, flow.cashflow_no)
        if key in seen:
            raise ValueError(f"duplicate cashflow key: {key!r}")
        seen.add(key)
        if flow.leg_no >= len(trade.legs):
            raise ValueError(f"cashflow refers to missing leg {flow.leg_no} on {flow.trade_id!r}")
        leg = trade.legs[flow.leg_no]
        if flow.payer != leg.payer or flow.currency != leg.currency:
            raise ValueError(f"cashflow payer/currency does not match leg {flow.leg_no} on {flow.trade_id!r}")
        if not isclose(flow.fx_to_base, swap_factors[flow.trade_id], rel_tol=1e-12, abs_tol=0.):
            raise UnsupportedConfiguration("evaluated cashflow FX conversion differs from bound as-of market")
        if not context.includes_swap_payment(flow.pay_date):
            raise UnsupportedConfiguration(
                f"cashflow {key!r} is due on or before valuation date; settled/accrued cashflow treatment is not implemented"
            )
        if flow.pay_date == context.asof and flow.discount_factor != 1.0:
            raise UnsupportedConfiguration("same-day swap payments require a unit discount factor")

        unsigned = flow.notional * flow.coupon * flow.accrual
        amount = -unsigned if flow.payer else unsigned
        present_value_local = amount * flow.discount_factor
        present_value_base = present_value_local * flow.fx_to_base
        if not all(isfinite(x) for x in (amount, present_value_local, present_value_base)):
            raise ValueError(f"non-finite amount or PV for cashflow {key!r}")
        priced.append(PricedCashflow(flow=flow, amount=amount,
                                    present_value=present_value_local,
                                    present_value_base=present_value_base))
        npvs[flow.trade_id] += present_value_base
        local_npvs[flow.trade_id] += present_value_local
        valuation_ccy.setdefault(flow.trade_id, flow.currency)
        if valuation_ccy[flow.trade_id] != flow.currency:
            raise UnsupportedConfiguration("a swap with mixed leg currencies is not supported")

    valuations: list[TradeValuation] = []
    for trade in portfolio:
        if isinstance(trade, FXForward):
            if trade.trade_id not in fx_valuations:
                raise ValueError(f"missing evaluated FX valuation for {trade.trade_id!r}")
            valuations.append(fx_valuations[trade.trade_id])
        elif isinstance(trade, Swap):
            currency = valuation_ccy.get(trade.trade_id, trade.legs[0].currency)
            if any(leg.currency != currency for leg in trade.legs):
                raise UnsupportedConfiguration("a swap with mixed leg currencies is not supported")
            # ORE's NPV report uses the trade currency for a single-currency swap.
            notional = trade.legs[0].notional
            factor = swap_factors[trade.trade_id]
            valuations.append(TradeValuation(
                trade_id=trade.trade_id,
                npv_local=local_npvs[trade.trade_id],
                npv_currency=currency,
                npv_base=npvs[trade.trade_id],
                notional=notional,
                notional_currency=currency,
                notional_base=notional * factor,
                maturity=max((f.flow.pay_date for f in priced if f.flow.trade_id == trade.trade_id),
                             default=max(leg.end for leg in trade.legs)),
            ))

    return PricingResult(context, tuple(portfolio), tuple(priced), npvs, tuple(valuations))
