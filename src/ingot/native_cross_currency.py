"""Explicit multicurrency native LGM source for opt-in frozen-model risk.

This does not relax the ordinary AnalyticsRequest/run product scope.
"""
from __future__ import annotations

from dataclasses import dataclass

from ingot.cashflows.native_path_book import NativeSwapPathBook, compile_native_swap_path_book
from ingot.domain.analytics_request import ModelConfiguration, Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeScenarioConfiguration
from ingot.domain.trades import Swap, FXForward
from ingot.domain.native_lgm_validation import (
    validate_native_lgm_configuration, validate_native_lgm_derivatives,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.native_scenarios import (
    _bindings, _xva, prepare_native_lgm_market, native_exposure_from_marks,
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
        spots = validate_native_lgm_configuration(context=self.context, market=self.market,
            market_configuration=self.market_configuration, model=self.model,
            scenario=self.scenario, spots=self.spots, settings=self.settings, minimum_currencies=2)
        object.__setattr__(self, "spots", spots)
        validate_native_lgm_derivatives(trades=self.portfolio.trades, currencies=self.model.currencies,
            projection_curves=self.market_configuration.projection_curves)


def prepare_cross_currency_source(request: CrossCurrencyLgmRequest, *, allow_overnight: bool = False):
    """Compile the complete source ledger and exact grid/role plan without simulation."""
    if not isinstance(request,CrossCurrencyLgmRequest):
        raise TypeError("typed CrossCurrencyLgmRequest required")
    swaps=tuple(t for t in request.portfolio.trades if isinstance(t,Swap))
    book=compile_native_swap_path_book(swaps,request.settings,request.market.index_conventions,
                                      allow_overnight=allow_overnight)
    prepared,forwards=_prepare_cross_currency_market_from_book(request,book)
    return prepared,book,forwards


def _prepare_cross_currency_market_from_book(request: CrossCurrencyLgmRequest, book: NativeSwapPathBook):
    """Shared source plan from a complete, producer-compiled native ledger.

    Incremental callers must first prove unchanged contractual terms, source
    conventions and runtime. The cold route supplies freshly compiled rows.
    """
    if not isinstance(request,CrossCurrencyLgmRequest) or not isinstance(book,NativeSwapPathBook):
        raise TypeError("typed native cross-currency source and compiled swap book required")
    forwards=tuple(t for t in request.portfolio.trades if isinstance(t,FXForward))
    swap_ids={t.trade_id for t in request.portfolio.trades if isinstance(t,Swap)}
    if {row.trade_id for row in (*book.term_cashflows,*book.overnight_coupons)} != swap_ids:
        raise ValueError("compiled native swap book must cover the complete current swap source")
    flows=book.term_cashflows
    asof=request.context.asof
    if (not any(f.pay_date>asof for f in (*flows,*book.overnight_coupons))
            and not any(t.maturity>asof for t in forwards)):
        raise UnsupportedAnalyticsError("cross-currency LGM requires live contractual payments")
    if request.settings.today_fixing=="projected" and any(
            f.index is not None and f.fixing_date==asof and f.pay_date>asof for f in flows):
        raise UnsupportedAnalyticsError("cross-currency AAD requires observed today fixing or strictly future fixing")
    curves={c.curve_id:c.resolve(asof) for c in request.market.curves}
    prepared=prepare_native_lgm_market(request,flows,curves,
        initial_fx_spots={factor.pair:spot.rate for factor,spot in
                          zip(request.model.fx_factors,request.spots,strict=True)},
        additional_payment_dates=tuple(t.maturity for t in forwards),
        overnight_coupons=book.overnight_coupons)
    return prepared,forwards


def resolve_cross_currency_source(request: CrossCurrencyLgmRequest, *, allow_overnight: bool = False):
    """Generate native exact paths from the typed source; no oracle input."""
    prepared,book,forwards=prepare_cross_currency_source(request,allow_overnight=allow_overnight)
    market,samples=prepared.generate()
    bindings=(_bindings(request,book.term_cashflows,market,overnight_coupons=book.overnight_coupons)
              if book.term_cashflows or book.overnight_coupons else None)
    return market,samples,bindings,forwards


def run_cross_currency_lgm(request: CrossCurrencyLgmRequest):
    """Independent NumPy native swap/FX kernel and static-credit oracle."""
    market,_samples,bindings,forwards=resolve_cross_currency_source(request,allow_overnight=True)
    marks=dict(price_lgm_swap_path_marks(bindings).marks) if bindings is not None else {}
    for trade in forwards:
        marks[trade.trade_id]=price_lgm_fx_forward(trade,trade.maturity,market)
    exposure=native_exposure_from_marks(request,market.paths,marks)
    return market.paths,exposure,_xva(request,exposure)
