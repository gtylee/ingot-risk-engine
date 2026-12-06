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
from ingot.market.fx import fx_spot_conversion_factor
from ingot.pricing import price
from ingot.adapters.report_inputs.fx_forward_additional_results import (populate_fx_forward_additional_results)
from ingot.reports.additional_result_events import (AdditionalResultsEventContext)
from ingot.reports.additional_result_schema import (AdditionalTradeResults)
from ingot.reports.additional_result_values import (AdditionalCashflowResult)
from ingot.adapters.report_inputs.exposure_fx_source import _market_fx_to_base, _required_text, _source_pay_date
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, _EXPOSURE_FX_SOURCE_SHA256

def _validate_source_engine(request: RunRequest) -> tuple[str, str]:
    ore_path = request.input_dir / "ore_fx.xml"
    try:
        ore_raw = ore_path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("pinned original ore_fx.xml is unavailable") from exc
    ore_digest = sha256(ore_raw).hexdigest()
    if ore_digest != _EXPOSURE_FX_SOURCE_SHA256["ore_fx"]:
        raise ExposureFxAdditionalResultsError("ore_fx.xml differs from pinned original Exposure FX input")
    try:
        ore_root = ET.fromstring(ore_raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("pinned original ore_fx.xml is invalid") from exc
    setup = ore_root.find("./Setup")
    if setup is None:
        raise ExposureFxAdditionalResultsError("pinned ore_fx.xml is missing Setup")
    configured = _required_text(setup, "./Parameter[@name='pricingEnginesFile']", "pricing engine path")
    engine_path = (request.input_dir / configured).resolve()
    expected_path = (request.market_config_file.parent / "pricingengine.xml").resolve()
    if engine_path != expected_path:
        raise ExposureFxAdditionalResultsError("request pricing engine path differs from pinned ore_fx.xml")
    try:
        engine_raw = engine_path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("pinned pricingengine.xml is unavailable") from exc
    engine_digest = sha256(engine_raw).hexdigest()
    if engine_digest != _EXPOSURE_FX_SOURCE_SHA256["pricingengine"]:
        raise ExposureFxAdditionalResultsError("pricingengine.xml differs from pinned original Exposure FX engine config")
    try:
        engine_root = ET.fromstring(engine_raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("pinned pricingengine.xml is invalid") from exc
    for product_type, model, engine in (
        ("FxForward", "DiscountedCashflows", "DiscountingFxForwardEngine"),
        ("FxOption", "GarmanKohlhagen", "AnalyticEuropeanEngine"),
    ):
        products = [node for node in engine_root.findall("./Product") if node.get("type") == product_type]
        if len(products) != 1:
            raise ExposureFxAdditionalResultsError(f"pinned pricingengine.xml must select one {product_type} engine")
        product = products[0]
        if (product.attrib != {"type": product_type}
                or [child.tag for child in product] != ["Model", "ModelParameters", "Engine", "EngineParameters"]
                or product.findtext("./Model", "").strip() != model
                or product.findtext("./Engine", "").strip() != engine
                or any(list(product.find(tag)) or (product.findtext(tag) or "").strip()
                       for tag in ("./ModelParameters", "./EngineParameters"))):
            raise ExposureFxAdditionalResultsError(
                f"{product_type} pricing engine differs from pinned {model}/{engine} source config"
            )
    return ore_digest, engine_digest

def _evaluations(request: RunRequest, market: BuiltMarket) -> tuple[EvaluatedFXForward, ...]:
    result = []
    for trade in request.portfolio:
        assert isinstance(trade, FXForward)
        if (trade.bought_currency, trade.sold_currency) != ("EUR", "USD"):
            raise ExposureFxAdditionalResultsError(
                "only source-oriented EUR-bought/USD-sold physical forwards are supported"
            )
        pay_date = _source_pay_date(trade.maturity, request.conventions_file)
        if pay_date < trade.maturity:
            raise ExposureFxAdditionalResultsError("source FX pay date precedes contract value date")
        if pay_date < request.context.asof:
            raise ExposureFxAdditionalResultsError(
                f"FX forward {trade.trade_id} settled before the valuation date; historical settlement is unsupported"
            )
        ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
        bought_df = float(market.discount_curves[trade.bought_currency].discount(ql_pay))
        sold_df = float(market.discount_curves[trade.sold_currency].discount(ql_pay))
        notional_currency = min(trade.bought_currency, trade.sold_currency)
        notional = trade.bought_amount if trade.bought_currency == notional_currency else trade.sold_amount
        result.append(EvaluatedFXForward(
            trade.trade_id,
            bought_df,
            sold_df,
            _market_fx_to_base(market, trade.bought_currency),
            _market_fx_to_base(market, trade.sold_currency),
            trade.sold_currency,
            notional_currency,
            notional,
            pay_date,
        ))
    return tuple(result)

def _validate_selected_market(request: RunRequest, market: BuiltMarket) -> None:
    if request.context.base_currency != market.base_currency:
        raise ExposureFxAdditionalResultsError(
            "FX report base currency differs between the typed request and bound market"
        )
    if market.base_currency not in {"EUR", "USD"}:
        raise ExposureFxAdditionalResultsError(
            f"the pinned EUR/USD market supports EUR or USD report bases, not {market.base_currency!r}"
        )
    if request.context.asof != market.asof:
        raise ExposureFxAdditionalResultsError("source market and request as-of dates differ")
    role = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    if (role.requested_configuration != "xois_eur"
            or role.selected_configuration != "xois_eur"):
        raise ExposureFxAdditionalResultsError(
            "selected Exposure pricing configuration must be xois_eur without fallback"
        )
    discounts: Mapping[str, str] = role.objects["DiscountingCurves"].values
    expected = {"EUR": "Yield/EUR/EUR1D", "USD": "Yield/USD/USD-IN-EUR"}
    for currency, reference in expected.items():
        if discounts.get(currency) != reference:
            raise ExposureFxAdditionalResultsError(
                f"selected Exposure pricing configuration must use {currency} curve {reference}"
            )
        metadata = market.provenance.get(f"discount:{currency}")
        if metadata is None or metadata.get("curve_id") != reference.rsplit("/", 1)[-1]:
            raise ExposureFxAdditionalResultsError(
                f"built {currency} curve does not match selected source curve {reference}"
            )
    if role.objects["FxSpots"].values.get("EURUSD") != "FX/EUR/USD":
        raise ExposureFxAdditionalResultsError("selected pricing configuration has no FX/EUR/USD source spot")
    spot = market.fx_spots_asof.get(("EUR", "USD"))
    spot_metadata = market.provenance.get("fxspot:EUR/USD")
    if (spot is None or spot_metadata is None
            or spot_metadata.get("source_quote_id") != "FX/RATE/EUR/USD"
            or spot_metadata.get("source_value") != spot):
        raise ExposureFxAdditionalResultsError("built EUR/USD spot is not bound to its raw source quote")
    try:
        for currency in ("EUR", "USD"):
            fx_spot_conversion_factor(market.fx_spots_asof, currency, market.base_currency)
    except ValueError as exc:
        raise ExposureFxAdditionalResultsError(
            f"selected source market cannot convert EUR/USD values to base {market.base_currency}: {exc}"
        ) from exc
    source_hashes = dict(market.provenance["discount:USD"].get("source_sha256", ()))
    for key in ("discount:EUR", "discount:USD", "fxspot:EUR/USD"):
        metadata_hashes = dict(market.provenance[key].get("source_sha256", ()))
        if metadata_hashes != source_hashes:
            raise ExposureFxAdditionalResultsError("built curves and spot do not share one raw source snapshot")
    for field, path in (("curveconfig", request.curve_config_file),
                        ("conventions", request.conventions_file),
                        ("market", request.market_data_file)):
        try:
            actual = sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureFxAdditionalResultsError(f"raw {field} source is unavailable") from exc
        if source_hashes.get(field) != actual:
            raise ExposureFxAdditionalResultsError(
                f"request {field} source differs from the source-built market"
            )
