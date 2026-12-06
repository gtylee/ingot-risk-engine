"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.domain import EvaluatedFXForward, FXForward, PricingResult, RunRequest
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurClosure,
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.adapters.report_inputs.fx_forward_additional_results import (populate_fx_forward_additional_results)
from ingot.reports.additional_result_events import (AdditionalResultsEventContext)
from ingot.reports.additional_result_schema import (AdditionalTradeResults)
from ingot.reports.additional_result_values import (AdditionalCashflowResult)
from ingot.adapters.report_inputs.exposure_fx_market import _validate_selected_market, _validate_source_engine
from ingot.adapters.report_inputs.exposure_fx_source import _built_market, _market_fx_to_base, _source_fx_options, _source_fx_volatility, _validate_source_portfolio
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, ExposureFxOptionEvaluation, ExposureFxOptionPopulation

def populate_exposure_fx_option_additional_results(
    request: RunRequest,
) -> ExposureFxOptionPopulation:
    """Price the three pinned FX options with QL and emit native result rows.

    This source adapter reads the original option contracts from
    ``portfolio_fx.xml``; the typed INGOT request must have an empty portfolio
    because FXOption is not part of the general domain model. It supports the
    two live long cash-settled European options and the source option expiring
    exactly on the valuation date. The ATM curve, curve roles, dates, and
    result fields are pinned to the original Exposure input and ORE source.
    """
    if not isinstance(request, RunRequest):
        raise ExposureFxAdditionalResultsError("request must be a typed RunRequest")
    if request.portfolio:
        raise ExposureFxAdditionalResultsError(
            "FX option source adapter requires an empty typed portfolio; source option terms are read from XML"
        )
    if request.context.base_currency != "EUR":
        raise ExposureFxAdditionalResultsError("the original Exposure FX option slice requires EUR base currency")

    _, portfolio_digest = _validate_source_portfolio(request)
    ore_digest, engine_digest = _validate_source_engine(request)
    option_terms, _ = _source_fx_options(request)
    source = ExposureUsdInEurSources(
        request.curve_config_file,
        request.conventions_file,
        request.market_data_file,
        request.context.asof,
    )
    try:
        closure = build_exposure_usd_in_eur_closure(source)
    except ValueError as exc:
        raise ExposureFxAdditionalResultsError(f"source-bound FX curves could not be built: {exc}") from exc
    market = _built_market(closure)
    _validate_selected_market(request, market)
    volatility = _source_fx_volatility(request)
    source_sha256 = tuple(sorted((*closure.source_sha256,
                                  ("portfolio", portfolio_digest),
                                  ("ore_fx", ore_digest),
                                  ("pricingengine", engine_digest))))

    try:
        eur_curve, usd_curve = market.discount_curves["EUR"], market.discount_curves["USD"]
    except KeyError as exc:
        raise ExposureFxAdditionalResultsError("FX option source curves must include EUR1D and USD-IN-EUR") from exc
    if (eur_curve.referenceDate().to_date() != market.asof
            or usd_curve.referenceDate().to_date() != market.asof):
        raise ExposureFxAdditionalResultsError("FX option curve reference dates must match valuation date")
    spot_value = market.fx_spots_asof.get(("EUR", "USD"))
    if spot_value is None or not isfinite(spot_value) or spot_value <= 0:
        raise ExposureFxAdditionalResultsError("FX option valuation requires the source EUR/USD spot")

    ql_asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    spot = ql.QuoteHandle(ql.SimpleQuote(float(spot_value)))
    process = ql.BlackScholesMertonProcess(
        spot,
        ql.YieldTermStructureHandle(eur_curve),
        ql.YieldTermStructureHandle(usd_curve),
        ql.BlackVolTermStructureHandle(volatility),
    )
    settings = ql.Settings.instance()
    previous_eval_date = settings.evaluationDate
    previous_reference_date_events = settings.includeReferenceDateEvents
    previous_today_cashflows = settings.includeTodaysCashFlows
    settings.evaluationDate = ql_asof
    settings.includeReferenceDateEvents = False
    # Match the QuantLib default used by pinned ORE for event-date cashflows.
    settings.includeTodaysCashFlows = None
    evaluations: list[ExposureFxOptionEvaluation] = []
    rows: list[AdditionalTradeResults] = []
    try:
        for terms in option_terms:
            expiry = ql.Date(terms.expiry.day, terms.expiry.month, terms.expiry.year)
            payoff_type = ql.Option.Call if terms.call_put == "Call" else ql.Option.Put
            instrument = ql.VanillaOption(
                ql.PlainVanillaPayoff(payoff_type, terms.strike),
                ql.EuropeanExercise(expiry),
            )
            instrument.setPricingEngine(ql.AnalyticEuropeanEngine(process))
            unit_npv = float(instrument.NPV())
            is_expired = terms.expiry <= request.context.asof
            if is_expired:
                # QuantLib setupExpired() returns zero and no additional map
                # when the exercise date has occurred under these settings.
                unit_npv = 0.0
                instrument_results: dict[str, object] = {}
                multiplier = terms.bought_amount
            else:
                ql_vol = float(volatility.blackVol(expiry, terms.strike))
                tte = float(volatility.timeFromReference(expiry))
                variance = float(volatility.blackVariance(expiry, terms.strike))
                dividend_discount = float(eur_curve.discount(expiry))
                risk_free_discount = float(usd_curve.discount(expiry))
                discount_factor = float(usd_curve.discount(expiry))
                if (not isfinite(tte) or tte <= 0 or not isfinite(variance) or variance < 0
                        or not isfinite(ql_vol) or ql_vol <= 0
                        or not isfinite(unit_npv) or unit_npv < 0):
                    raise ExposureFxAdditionalResultsError(f"QL produced invalid option results for {terms.trade_id}")
                forward = float(spot_value) * dividend_discount / risk_free_discount
                instrument_results = {
                    "spot": float(spot_value),
                    "dividendDiscount": dividend_discount,
                    "riskFreeDiscount": risk_free_discount,
                    "forward": forward,
                    "strike": terms.strike,
                    "volatility": sqrt(variance / tte),
                    "timeToExpiry": tte,
                    "discountFactor": discount_factor,
                    "cashFlowResults": (
                        AdditionalCashflowResult(unit_npv / discount_factor, "", terms.expiry),
                    ),
                }
                multiplier = terms.bought_amount

            signed_multiplier = multiplier  # All pinned source options are Long.
            npv_local = unit_npv * signed_multiplier
            npv_base = npv_local * _market_fx_to_base(market, terms.sold_currency)
            evaluations.append(ExposureFxOptionEvaluation(
                terms.trade_id, terms.expiry, terms.strike, terms.sold_currency,
                npv_local, npv_base, is_expired,
            ))
            trade_data = {
                "isdaAssetClass": "Foreign Exchange",
                "isdaBaseProduct": "Vanilla Option",
                "isdaSubProduct": "",
                "isdaTransaction": "",
                "boughtCurrency": terms.bought_currency,
                "boughtAmount": terms.bought_amount,
                "soldCurrency": terms.sold_currency,
                "soldAmount": terms.sold_amount,
            }
            event_context = None
            if is_expired:
                event_context = AdditionalResultsEventContext.bind(
                    trade_id=terms.trade_id,
                    product="FxOption",
                    event_status="expired",
                    event_date=terms.expiry,
                    valuation_date=request.context.asof,
                    source_sha256=source_sha256,
                    trade_data=trade_data,
                )
            rows.append(AdditionalTradeResults(
                terms.trade_id,
                "FxOption",
                "AnalyticEuropeanEngine",
                trade_data,
                instrument_results,
                signed_multiplier,
                event_context,
            ))
    finally:
        settings.evaluationDate = previous_eval_date
        settings.includeReferenceDateEvents = previous_reference_date_events
        settings.includeTodaysCashFlows = previous_today_cashflows

    return ExposureFxOptionPopulation(
        source_sha256,
        market, tuple(evaluations), tuple(rows),
    )
