"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from math import isfinite, sqrt
import QuantLib as ql
from ingot.domain import RunRequest
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.reports.additional_result_events import AdditionalResultsEventContext
from ingot.reports.additional_result_schema import AdditionalTradeResults
from ingot.reports.additional_result_values import AdditionalCashflowResult
from ingot.adapters.report_inputs.exposure_fx_market import (
    _resolve_selected_market, _validate_source_engine,
)
from ingot.adapters.report_inputs.exposure_fx_source import (
    _market_fx_to_base, _require_supported_base_currency, _source_fx_options,
)
from ingot.market.fx import fx_spot_conversion_factor
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.market.ql_conventions import fx_value_date
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, ExposureFxOptionEvaluation, ExposureFxOptionPopulation

def populate_exposure_fx_option_additional_results(
    request: RunRequest,
    *,
    assembly: ExposureMarketAssembly | None = None,
) -> ExposureFxOptionPopulation:
    """Price source FX options with QL and emit native result rows.

    The source adapter supports European cash-settled options, long or short,
    with at most one premium in the sold currency. Unsupported exercise or
    settlement semantics fail closed in the source-term adapter.
    """
    if not isinstance(request, RunRequest):
        raise ExposureFxAdditionalResultsError("request must be a typed RunRequest")
    if request.portfolio:
        raise ExposureFxAdditionalResultsError(
            "FX option source adapter requires an empty typed portfolio; source option terms are read from XML"
        )
    _require_supported_base_currency(request.context.base_currency)
    ore_digest, engine_digest = _validate_source_engine(request)
    option_terms, portfolio_digest = _source_fx_options(request)
    assembly, market, fx_volatility = _resolve_selected_market(request, assembly)
    if (portfolio_digest != assembly.source_sha256.get("portfolioFile")
            or ore_digest != assembly.source_sha256.get("oreXml")
            or engine_digest != assembly.source_sha256.get("pricingEnginesFile")):
        raise ExposureFxAdditionalResultsError("FX option source hashes differ from the market assembly")
    source_sha256 = tuple(sorted((("curveconfig", assembly.source_sha256["curveConfigFile"]),
                                  ("conventions", assembly.source_sha256["conventionsFile"]),
                                  ("market", assembly.source_sha256["marketDataFile"]),
                                  ("portfolio", portfolio_digest),
                                  ("ore_fx", ore_digest),
                                  ("pricingengine", engine_digest))))

    ql_asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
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
            pair = terms.bought_currency + terms.sold_currency
            volatility = fx_volatility.get(pair)
            spot_value = market.fx_spots_raw.get((terms.bought_currency, terms.sold_currency))
            try:
                bought_curve = market.discount_curves[terms.bought_currency]
                sold_curve = market.discount_curves[terms.sold_currency]
            except KeyError as exc:
                raise ExposureFxAdditionalResultsError(
                    f"FX option {terms.trade_id} is missing a selected currency discount curve"
                ) from exc
            if volatility is None or spot_value is None or not isfinite(spot_value) or spot_value <= 0:
                raise ExposureFxAdditionalResultsError(
                    f"FX option {terms.trade_id} requires a selected {pair} spot and volatility surface"
                )
            if (bought_curve.referenceDate().to_date() != market.asof
                    or sold_curve.referenceDate().to_date() != market.asof):
                raise ExposureFxAdditionalResultsError("FX option curve reference dates must match valuation date")
            expiry = ql.Date(terms.expiry.day, terms.expiry.month, terms.expiry.year)
            payoff_type = ql.Option.Call if terms.call_put == "Call" else ql.Option.Put
            is_expired = terms.expiry <= request.context.asof
            if not is_expired:
                payment = ql.Date.from_date(terms.settlement_date or terms.expiry)
                # ORE's analytic European engine forecasts the FX rate at
                # expiry's spot-delivery date, but discounts the payoff on
                # its actual payment date. The raw market spot is adjusted
                # by the reference spot-date discount ratio.
                convention = resolve_fx_spot_convention(
                    request.conventions_file, (terms.bought_currency, terms.sold_currency))
                expiry_spot = (ql.Date.from_date(fx_value_date(terms.expiry, convention))
                               if convention.spot_days else expiry)
                asof_spot = (ql.Date.from_date(fx_value_date(market.asof, convention))
                             if convention.spot_days else ql_asof)
                forward = (float(spot_value) * float(sold_curve.discount(asof_spot))
                           / float(bought_curve.discount(asof_spot))
                           * float(bought_curve.discount(expiry_spot))
                           / float(sold_curve.discount(expiry_spot)))
                variance = float(volatility.black_variance(terms.expiry, terms.strike))
                if variance < 0 or not isfinite(variance):
                    raise ExposureFxAdditionalResultsError(
                        f"selected FX volatility produced invalid variance for {terms.trade_id}"
                    )
                payoff = ql.PlainVanillaPayoff(payoff_type, terms.strike)
                unit_npv = float(ql.BlackCalculator(
                    payoff, forward, sqrt(variance), float(sold_curve.discount(payment)),
                ).value())
            else:
                unit_npv = 0.0
            if is_expired:
                # QuantLib setupExpired() returns zero and no additional map
                # when the exercise date has occurred under these settings.
                unit_npv = 0.0
                instrument_results: dict[str, object] = {}
                multiplier = terms.bought_amount * terms.position
            else:
                ql_vol = float(volatility.black_vol(terms.expiry, terms.strike))
                tte = float(volatility.time_from_reference(terms.expiry))
                variance = float(volatility.black_variance(terms.expiry, terms.strike))
                dividend_discount = float(bought_curve.discount(expiry_spot))
                risk_free_discount = float(sold_curve.discount(expiry_spot))
                payment = ql.Date.from_date(terms.settlement_date or terms.expiry)
                discount_factor = float(sold_curve.discount(payment))
                if (not isfinite(tte) or tte <= 0 or not isfinite(variance) or variance < 0
                        or not isfinite(ql_vol) or ql_vol <= 0
                        or not isfinite(unit_npv) or unit_npv < 0):
                    raise ExposureFxAdditionalResultsError(f"QL produced invalid option results for {terms.trade_id}")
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
                multiplier = terms.bought_amount * terms.position

            signed_multiplier = multiplier
            premium_pv = 0.0
            if terms.premium_amount and terms.premium_pay_date is not None:
                if terms.premium_pay_date > request.context.asof:
                    premium_qdate = ql.Date(
                        terms.premium_pay_date.day, terms.premium_pay_date.month,
                        terms.premium_pay_date.year,
                    )
                    premium_pv = terms.premium_amount * float(
                        market.discount_curves[terms.premium_currency].discount(premium_qdate)
                    )
            if (premium_pv and terms.premium_currency is not None
                    and terms.premium_currency != terms.sold_currency):
                try:
                    premium_pv *= fx_spot_conversion_factor(
                        market.fx_spots_asof, terms.premium_currency, terms.sold_currency,
                    )
                except ValueError as exc:
                    raise ExposureFxAdditionalResultsError(
                        f"source FX spot from premium currency {terms.premium_currency} "
                        f"to sold currency {terms.sold_currency} is unavailable: {exc}"
                    ) from exc
            npv_local = unit_npv * signed_multiplier - premium_pv * terms.position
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

    assembly.assert_sources_unchanged()
    return ExposureFxOptionPopulation(
        source_sha256,
        market, tuple(evaluations), tuple(rows),
    )
