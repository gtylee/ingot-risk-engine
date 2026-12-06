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
from ingot.adapters.report_inputs.exposure_fx_market import _evaluations, _validate_selected_market, _validate_source_engine
from ingot.adapters.report_inputs.exposure_fx_source import (
    _built_market, _require_supported_base_currency, _validate_source_portfolio,
)
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, ExposureFxAdditionalResultsPopulation

def populate_exposure_fx_forward_additional_results(
    request: RunRequest,
    *,
    multiplier: float = 1.0,
) -> ExposureFxAdditionalResultsPopulation:
    """Build report rows and base NPVs for the supported raw FX-forward subset.

    The request must contain only physical EUR/USD forwards settling today or
    later. The source-bound curve builder rejects any market snapshot other
    than the pinned Exposure inputs. Callers can render ``population.rows``
    with the existing parsed NPV report configuration.
    """
    if not isinstance(request, RunRequest):
        raise ExposureFxAdditionalResultsError("request must be a typed RunRequest")
    _require_supported_base_currency(request.context.base_currency)
    if not request.portfolio:
        raise ExposureFxAdditionalResultsError("FX additional-results request must not be empty")
    if any(not isinstance(trade, FXForward) for trade in request.portfolio):
        unsupported = tuple(trade.trade_id for trade in request.portfolio
                            if not isinstance(trade, FXForward))
        raise ExposureFxAdditionalResultsError(
            f"unsupported non-FxForward trade(s) in raw FX report request: {unsupported}"
        )
    _, portfolio_digest = _validate_source_portfolio(request)
    ore_digest, engine_digest = _validate_source_engine(request)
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
    market = _built_market(closure, request.context.base_currency)
    _validate_selected_market(request, market)
    evaluations = _evaluations(request, market)
    pricing = price(request.context, request.portfolio, evaluations, market)
    settled_ids = {item.trade_id for item in evaluations if item.maturity == request.context.asof}
    if settled_ids:
        # The generic FX-forward kernel values the two date-today amounts as
        # present cashflows. ORE's instrument event has already occurred on
        # that date, so its native trade NPV is zero.
        npvs = dict(pricing.npvs)
        for trade_id in settled_ids:
            npvs[trade_id] = 0.0
        valuations = tuple(
            replace(value, npv_local=0.0, npv_base=0.0)
            if value.trade_id in settled_ids else value
            for value in pricing.valuations
        )
        pricing = PricingResult(
            pricing.context, pricing.trades, pricing.cashflows, npvs, valuations,
        )
    source_sha256 = tuple(sorted((*closure.source_sha256,
                                  ("portfolio", portfolio_digest),
                                  ("ore_fx", ore_digest),
                                  ("pricingengine", engine_digest))))
    rows = tuple(
        populate_fx_forward_additional_results(
            trade, evaluated, market, multiplier=multiplier, source_sha256=source_sha256,
        )
        for trade, evaluated in zip(request.portfolio, evaluations, strict=True)
    )
    return ExposureFxAdditionalResultsPopulation(
        source_sha256,
        market, evaluations, pricing, rows,
    )
