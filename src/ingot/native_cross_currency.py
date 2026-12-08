"""Explicit multicurrency native LGM source for opt-in frozen-model risk.

This does not relax the ordinary AnalyticsRequest/run product scope.
"""
from __future__ import annotations

from dataclasses import dataclass

from ingot.domain.analytics_request import ModelConfiguration, Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeScenarioConfiguration
from ingot.domain.trades import Swap, FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.native_scenarios import (
    _bindings, _xva, build_native_lgm_market, compile_native_swap_cashflows, native_exposure_from_marks,
)
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks


@dataclass(frozen=True, slots=True)
class CrossCurrencyLgmRequest:
    """Ordered multicurrency event-grid local swaps/contract-date FX forwards, static XVA.

    Each spot is quote/reporting units per one foreign unit, in model FX order. FX settlement
    is the explicit contractual maturity; no settlement-calendar inference.
    Selected discount curves are the model's own curves.
    """
    context: ValuationContext
    portfolio: Portfolio
    market: MarketInputs
    market_configuration: MarketConfiguration
    model: ModelConfiguration
    scenario: NativeScenarioConfiguration
    credit: NativeCreditConfiguration
    spots: tuple[FxSpotQuote, ...]
    settings: ValuationSettings = ValuationSettings()

    def __post_init__(self):
        for obj,cls in ((self.context,ValuationContext),(self.portfolio,Portfolio),
                        (self.market,MarketInputs),(self.market_configuration,MarketConfiguration),
                        (self.model,ModelConfiguration),(self.scenario,NativeScenarioConfiguration),
                        (self.credit,NativeCreditConfiguration),
                        (self.settings,ValuationSettings)):
            if not isinstance(obj,cls):
                raise TypeError("explicit typed cross-currency native source required")
        ccy=self.context.base_currency
        codes=self.model.currencies
        if (len(codes)<2 or codes[0]!=ccy or self.model.measure_currency!=ccy
                or len(self.model.fx_factors)!=len(codes)-1):
            raise UnsupportedAnalyticsError("cross-currency AAD requires ordered LGM currencies and one modeled foreign/reporting FX factor per foreign currency")
        spots=tuple(self.spots)
        if any(not isinstance(spot,FxSpotQuote) for spot in spots):
            raise TypeError("each spot must be an explicitly oriented native FxSpotQuote")
        expected=tuple((factor.base_currency,factor.quote_currency) for factor in self.model.fx_factors)
        supplied=tuple((spot.base_currency,spot.quote_currency) for spot in spots)
        if supplied!=expected:
            raise ValueError("spot quotes must match the modeled foreign/reporting orientation and order")
        object.__setattr__(self,"spots",spots)
        if (self.context.asof!=self.market.asof or any(spot.asof!=self.context.asof for spot in spots)
                or self.scenario.observation_dates[0]!=self.context.asof):
            raise ValueError("cross-currency source dates must share exact as-of")
        if (self.settings.include_settlement_date_flows or self.settings.use_at_par_coupons_trades):
            raise UnsupportedAnalyticsError("cross-currency native LGM supports indexed term coupons and ex-payment marks only")
        if any(not isinstance(c,DatedCurve) for c in self.market.curves):
            raise UnsupportedAnalyticsError("cross-currency AAD requires explicit dated curves; no quote recalibration")
        curves={c.curve_id:c for c in self.market.curves}
        discounts=dict(self.market_configuration.discount_curves)
        projections=dict(self.market_configuration.projection_curves)
        if set(discounts)!=set(codes) or discounts!=dict(self.model.model_discount_curves):
            raise ValueError("pricing and model discount roles must match all currencies exactly")
        for code,ref in discounts.items():
            if ref not in curves or curves[ref].currency!=code:
                raise ValueError("discount curve currency/source differs from model")
        for name,ref in projections.items():
            if ref not in curves or not name.startswith(curves[ref].currency+"-") or curves[ref].currency not in codes:
                raise ValueError("named index projection curve currency differs")
        for trade in self.portfolio.trades:
            if isinstance(trade,Swap):
                local={leg.currency for leg in trade.legs}
                if len(local)!=1 or not local<=set(codes):
                    raise UnsupportedAnalyticsError("only local-currency vanilla swaps, not CCS, are supported")
                for leg in trade.legs:
                    if leg.leg_type=="float" and (leg.index not in projections or
                            not leg.index.startswith(leg.currency+"-")):
                        raise ValueError("swap named index must use its exact local projection curve")
            elif isinstance(trade,FXForward):
                if not {trade.bought_currency,trade.sold_currency}<=set(codes):
                    raise UnsupportedAnalyticsError("deliverable FX legs must use modeled currencies")
            else:
                raise UnsupportedAnalyticsError("only local swaps and plain deliverable FX forwards are supported")


def resolve_cross_currency_source(request: CrossCurrencyLgmRequest):
    """Generate native exact paths from the typed source; no oracle input."""
    if not isinstance(request,CrossCurrencyLgmRequest):
        raise TypeError("typed CrossCurrencyLgmRequest required")
    swaps=tuple(t for t in request.portfolio.trades if isinstance(t,Swap))
    forwards=tuple(t for t in request.portfolio.trades if isinstance(t,FXForward))
    flows=compile_native_swap_cashflows(swaps,request.settings)
    asof=request.context.asof
    if (not any(f.pay_date>asof for f in flows) and not any(t.maturity>asof for t in forwards)):
        raise UnsupportedAnalyticsError("cross-currency LGM requires live contractual payments")
    if request.settings.today_fixing=="projected" and any(
            f.index is not None and f.fixing_date==asof and f.pay_date>asof for f in flows):
        raise UnsupportedAnalyticsError("cross-currency AAD requires observed today fixing or strictly future fixing")
    curves={c.curve_id:c.resolve(asof) for c in request.market.curves}
    market,samples=build_native_lgm_market(request,flows,curves,
        initial_fx_spots={factor.pair:spot.rate for factor,spot in
                          zip(request.model.fx_factors,request.spots,strict=True)},
        additional_payment_dates=tuple(t.maturity for t in forwards))
    bindings=_bindings(request,flows,market) if flows else None
    return market,samples,bindings,forwards


def run_cross_currency_lgm(request: CrossCurrencyLgmRequest):
    """Independent NumPy native swap/FX kernel and static-credit oracle."""
    market,_samples,bindings,forwards=resolve_cross_currency_source(request)
    marks=dict(price_lgm_swap_path_marks(bindings).marks) if bindings is not None else {}
    for trade in forwards:
        marks[trade.trade_id]=price_lgm_fx_forward(trade,trade.maturity,market)
    exposure=native_exposure_from_marks(request,market.paths,marks)
    return market.paths,exposure,_xva(request,exposure)
