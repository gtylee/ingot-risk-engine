"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from dataclasses import replace
from ingot.domain import FXForward, PricingResult, RunRequest
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.model_inputs.rates_fx_marginal import resolve_rates_fx_marginal
from ingot.adapters.report_inputs.exposure_linear_xva_controls import read_linear_xva_source_controls
from ingot.adapters.scenario_inputs.exposure_linear_fx_scope import ordinary_fx_forward_option_scope
from ingot.pricing import price
from ingot.adapters.report_inputs.fx_forward_additional_results import populate_fx_forward_additional_results
from ingot.adapters.report_inputs.exposure_fx_market import (
    _evaluations, _resolve_selected_market, _validate_source_engine,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _FORWARD_SOURCE_PAIR, _require_supported_base_currency, _validate_source_portfolio,
)
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, ExposureFxAdditionalResultsPopulation

def populate_exposure_fx_forward_additional_results(
    request: RunRequest,
    *,
    multiplier: float = 1.0,
    assembly: ExposureMarketAssembly | None = None,
) -> ExposureFxAdditionalResultsPopulation:
    """Build report rows and base NPVs for the supported raw FX-forward subset.

    Existing forwards retain their source settlement scope. The reciprocal
    physical orientation is enabled only against the same already-selected
    pair in the ordinary forwards-and-options book. Callers can render
    ``population.rows``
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
    assembly, market, volatility_by_pair = _resolve_selected_market(request, assembly)
    if (portfolio_digest != assembly.source_sha256.get("portfolioFile")
            or ore_digest != assembly.source_sha256.get("oreXml")
            or engine_digest != assembly.source_sha256.get("pricingEnginesFile")):
        raise ExposureFxAdditionalResultsError("FX report source hashes differ from the market assembly")
    # The ordinary options lane binds the original quote orientation. A
    # reversed forward is a different cashflow position on that same market,
    # not an instruction to load an inverse market quote or invert an option.
    source_pair = _FORWARD_SOURCE_PAIR
    reciprocal_source_pair = None
    if any((trade.bought_currency, trade.sold_currency) == source_pair[::-1]
           for trade in request.portfolio):
        process = resolve_rates_fx_marginal(
            assembly.simulation_source.path.read_bytes()).model.process
        if (not ordinary_fx_forward_option_scope(assembly, process)
                or "".join(source_pair) not in volatility_by_pair
                or source_pair not in market.fx_spots_raw):
            raise ExposureFxAdditionalResultsError(
                "reverse physical FX forward requires the verified ordinary FX forward/option source scope")
        controls = read_linear_xva_source_controls(assembly.entrypoint, allow_one_sided_funding=True,
                                                   paths=getattr(assembly, "run_paths", None))
        if any(flag != "false" for flag in controls.csa_active_flags.values()):
            raise ExposureFxAdditionalResultsError(
                "reverse physical FX forward requires inactive source collateral agreements")
        reciprocal_source_pair = source_pair
    evaluations = _evaluations(request, market, reciprocal_source_pair=reciprocal_source_pair)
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
    source_sha256 = tuple(sorted((*market.provenance["discount:USD"]["source_sha256"],
                                  ("portfolio", portfolio_digest),
                                  ("ore_fx", ore_digest),
                                  ("pricingengine", engine_digest))))
    rows = tuple(
        populate_fx_forward_additional_results(
            trade, evaluated, market, multiplier=multiplier, source_sha256=source_sha256,
            reciprocal_source_pair=(reciprocal_source_pair if (
                trade.bought_currency, trade.sold_currency) == source_pair[::-1] else None),
        )
        for trade, evaluated in zip(request.portfolio, evaluations, strict=True)
    )
    assembly.assert_sources_unchanged()
    return ExposureFxAdditionalResultsPopulation(
        source_sha256,
        market, evaluations, pricing, rows,
    )
