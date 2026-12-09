"""Shared scope and role checks for explicit native LGM scenario requests."""
from __future__ import annotations

from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve


def validate_native_lgm_configuration(
    *, context, market, market_configuration, model, scenario, spots, settings,
    minimum_currencies: int,
) -> tuple[FxSpotQuote, ...]:
    """Enforce ordered local rate and foreign/reporting FX roles, no implicit curve selection."""
    ccy = context.base_currency
    codes = model.currencies
    if (len(codes) < minimum_currencies or codes[0] != ccy or model.measure_currency != ccy
            or len(model.fx_factors) != len(codes) - 1):
        raise UnsupportedAnalyticsError(
            "native LGM requires ordered currencies and one modeled foreign/reporting FX factor per foreign currency")
    spots = tuple(spots)
    if any(not isinstance(spot, FxSpotQuote) for spot in spots):
        raise TypeError("each spot must be an explicitly oriented native FxSpotQuote")
    expected = tuple((factor.base_currency, factor.quote_currency) for factor in model.fx_factors)
    supplied = tuple((spot.base_currency, spot.quote_currency) for spot in spots)
    if supplied != expected:
        raise ValueError("spot quotes must match the modeled foreign/reporting orientation and order")
    if (context.asof != market.asof or any(spot.asof != context.asof for spot in spots)
            or scenario.observation_dates[0] != context.asof):
        raise ValueError("native LGM source dates must share exact as-of")
    if settings.include_settlement_date_flows or settings.use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("native LGM supports indexed term coupons and ex-payment marks only")
    if any(not isinstance(c, DatedCurve) for c in market.curves):
        raise UnsupportedAnalyticsError("native LGM requires explicit dated curves; no quote recalibration")
    curves = {c.curve_id: c for c in market.curves}
    discounts = dict(market_configuration.discount_curves)
    projections = dict(market_configuration.projection_curves)
    if set(discounts) != set(codes) or discounts != dict(model.model_discount_curves):
        raise ValueError("pricing and model discount roles must match all currencies exactly")
    for code, ref in discounts.items():
        if ref not in curves or curves[ref].currency != code:
            raise ValueError("discount curve currency/source differs from model")
    for name, ref in projections.items():
        if ref not in curves or not name.startswith(curves[ref].currency + "-") or curves[ref].currency not in codes:
            raise ValueError("named index projection curve currency differs")
    return spots


def validate_native_lgm_derivatives(*, trades, currencies, projection_curves) -> None:
    """Local vanilla swaps and contract-date deliverable forwards only."""
    codes = set(currencies)
    for trade in trades:
        if isinstance(trade, Swap):
            local = {leg.currency for leg in trade.legs}
            if len(local) != 1 or not local <= codes:
                raise UnsupportedAnalyticsError("only local-currency vanilla swaps, not CCS, are supported")
            for leg in trade.legs:
                if leg.leg_type == "float" and (leg.index not in projection_curves
                        or not leg.index.startswith(leg.currency + "-")):
                    raise ValueError("swap named index must use its exact local projection curve")
        elif isinstance(trade, FXForward):
            if not {trade.bought_currency, trade.sold_currency} <= codes:
                raise UnsupportedAnalyticsError("deliverable FX legs must use modeled currencies")
        else:
            raise UnsupportedAnalyticsError("only local swaps and plain deliverable FX forwards are supported")
