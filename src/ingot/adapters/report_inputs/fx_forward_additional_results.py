"""Source-aware population of native additional results for supported FX forwards."""
from __future__ import annotations

from math import isclose, isfinite
from typing import Sequence

from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market_types import BuiltMarket
from ingot.market.fx import fx_spot_conversion_factor, physical_fx_forward_notional
from ingot.reports.additional_result_schema import (
    AdditionalResultsEventContext, AdditionalTradeResults,
)
from ingot.reports.additional_result_values import AdditionalCashflowResult

def populate_fx_forward_additional_results(
    trade: FXForward,
    evaluated: EvaluatedFXForward,
    market: BuiltMarket,
    *,
    multiplier: float = 1.0,
    source_sha256: Sequence[tuple[str, str]] | None = None,
    reciprocal_source_pair: tuple[str, str] | None = None,
) -> AdditionalTradeResults:
    """Build supported FX-forward rows from existing market data.

    ``evaluated`` must be the value-date result from INGOT's market compiler;
    its discount factors are cross-checked against the supplied ``BuiltMarket``.
    The source-backed output fields follow ``FxForward::build`` and
    ``DiscountingFxForwardEngine::calculate`` in pinned Engine bf423b2bf. This
    adapter supports physical and future cash sold-currency settlement with
    no discount-curve override. If physical payment is
    on the valuation date, callers must also provide the six validated source
    hashes so the reduced native result map can be bound to that exact event.
    A caller that has verified a shared physical spot convention may bind
    an explicit reciprocal source quote; no implicit fallback is performed.
    """
    if (not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward)
            or not isinstance(market, BuiltMarket)):
        raise ValueError("FX additional results require FXForward, EvaluatedFXForward, and BuiltMarket inputs")
    pay_date = evaluated.maturity
    if (evaluated.trade_id != trade.trade_id or pay_date is None or pay_date < trade.maturity
            or pay_date < market.asof or evaluated.npv_currency != trade.sold_currency):
        raise ValueError("FX forward evaluation must match a trade settling today or later and sold-currency NPV")

    bought, sold = trade.bought_currency, trade.sold_currency
    # Native builder requests forCcy + domCcy. When the XML adapter
    # establishes reciprocity, the inverse is a view of its selected quote,
    # not a second quote row or a reorientation of the trade cashflows.
    spot_key = (bought, sold)
    if reciprocal_source_pair is None:
        if spot_key not in market.fx_spots_asof:
            raise ValueError(f"FX additional results require direct market spot {bought}/{sold}")
        spot = market.fx_spots_asof[spot_key]
    else:
        if (trade.settlement != "Physical" or reciprocal_source_pair != spot_key[::-1]
                or reciprocal_source_pair not in market.fx_spots_asof):
            raise ValueError("invalid explicitly bound reciprocal physical FX quote")
        spot = fx_spot_conversion_factor(market.fx_spots_asof, bought, sold)
    if isinstance(spot, bool) or not isinstance(spot, (int, float)) or not isfinite(spot) or spot <= 0:
        raise ValueError("FX additional-results spot must be positive and finite")

    def market_fx_to_base(currency: str) -> float:
        """Resolve each currency factor from this market's base and FX quotes."""
        try:
            return fx_spot_conversion_factor(
                market.fx_spots_asof, currency, market.base_currency,
            )
        except ValueError as exc:
            raise ValueError(
                f"FX additional results require source FX from {currency} "
                f"to market base {market.base_currency}: {exc}"
            ) from exc

    expected_bought_fx_to_base = market_fx_to_base(bought)
    expected_sold_fx_to_base = market_fx_to_base(sold)
    if not isclose(evaluated.bought_fx_to_base, expected_bought_fx_to_base,
                   rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(
            f"evaluated {bought} FX-to-base factor does not match market base "
            f"{market.base_currency} and source FX"
        )
    if not isclose(evaluated.sold_fx_to_base, expected_sold_fx_to_base,
                   rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(
            f"evaluated {sold} FX-to-base factor does not match market base "
            f"{market.base_currency} and source FX"
        )
    evaluated_spot = evaluated.traded_fx_spot
    if not isclose(float(spot), evaluated_spot, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError("FX spot does not match the evaluated traded cross or currency-to-base factors")

    try:
        bought_curve = market.discount_curves[bought]
        sold_curve = market.discount_curves[sold]
    except KeyError as exc:
        raise ValueError(f"FX additional results require both {bought} and {sold} discount curves") from exc
    try:
        import QuantLib as ql
    except ImportError as exc:
        raise ValueError("FX additional-results population requires QuantLib-Python") from exc
    ql_pay_date = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    ql_asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    for currency, curve in ((bought, bought_curve), (sold, sold_curve)):
        if curve.referenceDate().to_date() != market.asof:
            raise ValueError(f"{currency} discount curve reference date does not match the market asof")
    cash = trade.settlement == "Cash"
    if cash and (trade.settlement_currency != sold or trade.fixing_date is None
                 or evaluated.cash_fixing_forward is None or pay_date <= market.asof):
        raise ValueError("cash FX additional results require a future sold-currency settlement")
    trade_data = {
        "isdaAssetClass": "Foreign Exchange",
        "isdaBaseProduct": "NDF" if cash else "Forward",
        "isdaSubProduct": "",
        "isdaTransaction": "",
        "soldCurrency": sold,
        "boughtCurrency": bought,
        "soldAmount": trade.sold_amount,
        "boughtAmount": trade.bought_amount,
        "valueDate": trade.maturity,
        "payDate": pay_date,
        "settlement": trade.settlement,
    }
    if cash:
        trade_data["fixingDate"] = trade.fixing_date
    if pay_date == market.asof:
        # The pinned engine sets these before checking its event date. Under
        # its default QuantLib Settings, a same-day payment has occurred.
        event_context = None
        if source_sha256 is not None:
            event_context = AdditionalResultsEventContext.bind(
                trade_id=trade.trade_id,
                product="FxForward",
                event_status="settled",
                event_date=pay_date,
                valuation_date=market.asof,
                source_sha256=source_sha256,
                trade_data=trade_data,
            )
        return AdditionalTradeResults(
            trade.trade_id, "FxForward", "DiscountingFxForwardEngine", trade_data,
            {
                "fairForwardRate": trade.sold_amount / trade.bought_amount,
                "currency[1]": sold,
                "currency[2]": bought,
            }, multiplier, event_context,
        )
    discount_factors = {
        bought: (float(bought_curve.discount(ql_asof)), float(bought_curve.discount(ql_pay_date))),
        sold: (float(sold_curve.discount(ql_asof)), float(sold_curve.discount(ql_pay_date))),
    }
    if any(not isfinite(value) or value <= 0 for pair in discount_factors.values() for value in pair):
        raise ValueError("FX additional-results discount factors must be positive and finite")
    bought_near, bought_far = discount_factors[bought]
    sold_near, sold_far = discount_factors[sold]
    if (not isclose(bought_far, evaluated.bought_discount_factor, rel_tol=1e-12, abs_tol=1e-14)
            or not isclose(sold_far, evaluated.sold_discount_factor, rel_tol=1e-12, abs_tol=1e-14)):
        raise ValueError("FX evaluation discount factors do not match the supplied market curves")

    fair_forward = float(spot) * (sold_near / sold_far) * (bought_far / bought_near)
    settlement_discount = sold_far / sold_near
    if not isfinite(fair_forward) or fair_forward <= 0:
        raise ValueError("FX fair forward rate must be positive and finite")
    if cash:
        bought_in_settlement = trade.bought_amount * evaluated.cash_fixing_forward
        current_notional, notional_currency = trade.sold_amount, sold
        reported_forward = 1.0 / evaluated.cash_fixing_forward
        bought_flow_currency = sold
    else:
        current_notional, notional_currency = physical_fx_forward_notional(
            bought, trade.bought_amount, sold, trade.sold_amount, fair_forward)
        bought_in_settlement = trade.bought_amount * fair_forward
        reported_forward = fair_forward
        bought_flow_currency = bought

    instrument_results = {
        "fairForwardRate": reported_forward,
        "currency[1]": sold,
        "currency[2]": bought,
        "fxSpot": float(spot),
        "discountFactor[1]": sold_far,
        "discountFactor[2]": bought_far,
        "legNPV[1]": -trade.sold_amount * settlement_discount,
        "legNPV[2]": bought_in_settlement * settlement_discount,
        "currentNotional": current_notional,
        "notionalCurrency": notional_currency,
        "cashFlowResults": (
            AdditionalCashflowResult(bought_in_settlement if cash else trade.bought_amount,
                                     bought_flow_currency, pay_date),
            AdditionalCashflowResult(-trade.sold_amount, sold, pay_date),
        ),
    }
    return AdditionalTradeResults(
        trade.trade_id, "FxForward", "DiscountingFxForwardEngine",
        trade_data, instrument_results, multiplier,
    )
