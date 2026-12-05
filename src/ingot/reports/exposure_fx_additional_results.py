"""Bounded source-backed additional results for Exposure EUR/USD forwards.

This is a report adapter for the deliverable EUR/USD forward subset. It uses
the pinned EUR-collateralized USD market closure and does not accept FX options
or forwards that are already settled at the valuation date.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.domain import EvaluatedFXForward, FXForward, PricingResult, RunRequest
from ingot.market_builders.exposure_usd_in_eur import (
    ExposureUsdInEurClosure,
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.reports.additional_results import (
    AdditionalTradeResults,
    populate_fx_forward_additional_results,
)

_EXPOSURE_FX_SOURCE_SHA256 = {
    "portfolio": "c0003e6b9d4f4701a0a39a6bd0a6aab30f89b6dddc1059ab55eee0762f9e0660",
    "ore_fx": "762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3",
    "pricingengine": "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d",
}


class ExposureFxAdditionalResultsError(ValueError):
    """The raw Exposure FX report request is outside the supported slice."""


@dataclass(frozen=True, slots=True)
class ExposureFxAdditionalResultsPopulation:
    """Source, valuation and report rows produced from one bounded request."""

    source_sha256: tuple[tuple[str, str], ...]
    market: BuiltMarket
    evaluations: tuple[EvaluatedFXForward, ...]
    pricing: PricingResult
    rows: tuple[AdditionalTradeResults, ...]

    def __post_init__(self) -> None:
        source_sha256 = tuple(tuple(item) for item in self.source_sha256)
        evaluations, rows = tuple(self.evaluations), tuple(self.rows)
        if not isinstance(self.market, BuiltMarket) or not isinstance(self.pricing, PricingResult):
            raise ExposureFxAdditionalResultsError("population requires BuiltMarket and PricingResult")
        if not source_sha256 or any(len(item) != 2 for item in source_sha256):
            raise ExposureFxAdditionalResultsError("population must retain source SHA-256 provenance")
        if not evaluations or len(evaluations) != len(rows):
            raise ExposureFxAdditionalResultsError("population evaluations and report rows must be nonempty and aligned")
        ids = tuple(item.trade_id for item in evaluations)
        if (len(set(ids)) != len(ids) or tuple(row.trade_id for row in rows) != ids
                or tuple(trade.trade_id for trade in self.pricing.trades) != ids):
            raise ExposureFxAdditionalResultsError("population must preserve one-to-one request trade ordering")
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "rows", rows)


def _built_market(closure: ExposureUsdInEurClosure) -> BuiltMarket:
    if not isinstance(closure, ExposureUsdInEurClosure):
        raise ExposureFxAdditionalResultsError("expected source-built USD-IN-EUR closure")
    if closure.asof != date(2016, 2, 5):
        raise ExposureFxAdditionalResultsError("only the pinned 2016-02-05 Exposure market is supported")
    if not isfinite(closure.spot_eur_usd) or closure.spot_eur_usd <= 0:
        raise ExposureFxAdditionalResultsError("source EUR/USD spot must be positive and finite")
    source_hashes = dict(closure.source_sha256)
    if set(source_hashes) != {"curveconfig", "conventions", "market"}:
        raise ExposureFxAdditionalResultsError("source closure is missing raw market file hashes")
    provenance = {
        "discount:EUR": {
            "curve_id": "EUR1D",
            "source_sha256": closure.source_sha256,
            "quote_key_sha256": closure.quote_key_sha256,
        },
        "discount:USD": {
            "curve_id": "USD-IN-EUR",
            "source_sha256": closure.source_sha256,
            "quote_key_sha256": closure.quote_key_sha256,
        },
        "fxspot:EUR/USD": {
            "source_quote_id": "FX/RATE/EUR/USD",
            "source_value": closure.spot_eur_usd,
            "source_sha256": closure.source_sha256,
            "quote_key_sha256": closure.quote_key_sha256,
        },
    }
    return BuiltMarket(
        closure.asof,
        "EUR",
        {"EUR": closure.eur1d, "USD": closure.usd_in_eur},
        {},
        {("EUR", "USD"): closure.spot_eur_usd},
        {},
        provenance,
    )


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _source_pay_date(value_date: date, conventions_file: Path) -> date:
    """Apply the pinned ORE EUR/USD FX convention selected for FxForward."""
    try:
        root = ET.parse(conventions_file).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ExposureFxAdditionalResultsError("cannot read raw FX conventions") from exc
    matches = [node for node in root.findall("./FX")
               if {node.findtext("./SourceCurrency", "").strip().upper(),
                   node.findtext("./TargetCurrency", "").strip().upper()} == {"EUR", "USD"}]
    # ORE's Conventions store is ordered by ID and getFxConvention returns the
    # first matching currency-pair convention after generic index lookup.
    matches.sort(key=lambda node: (node.findtext("./Id") or "").strip())
    if not matches:
        raise ExposureFxAdditionalResultsError("raw market has no EUR/USD FX convention")
    convention = matches[0]
    children = list(convention)
    if (convention.attrib or any(child.attrib or list(child) for child in children)
            or len({child.tag for child in children}) != len(children)):
        raise ExposureFxAdditionalResultsError("EUR/USD FX convention has unsupported or duplicate fields")
    fields = {child.tag: (child.text or "").strip() for child in convention}
    expected = {
        "Id": "EUR-USD-FX-CONVENTIONS",
        "SpotDays": "0",
        "SourceCurrency": "EUR",
        "TargetCurrency": "USD",
        "PointsFactor": "10000",
        "AdvanceCalendar": "TARGET,US, UK",
        "SpotRelative": "true",
    }
    if fields != expected:
        raise ExposureFxAdditionalResultsError(
            "EUR/USD settlement convention differs from the pinned zero-day convention"
        )
    calendar = ql.JointCalendar(
        ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement),
        ql.UnitedKingdom(),
        ql.JoinHolidays,
    )
    ql_value = ql.Date(value_date.day, value_date.month, value_date.year)
    return _date(calendar.advance(ql_value, 0, ql.Days, ql.Following))


def _market_fx_to_base(market: BuiltMarket, currency: str) -> float:
    if currency == market.base_currency:
        return 1.0
    pair = (market.base_currency, currency)
    reverse = (currency, market.base_currency)
    if pair in market.fx_spots_asof:
        return 1.0 / market.fx_spots_asof[pair]
    if reverse in market.fx_spots_asof:
        return market.fx_spots_asof[reverse]
    raise ExposureFxAdditionalResultsError(
        f"source FX spot from {currency} to EUR is missing"
    )


def _required_text(node: ET.Element, path: str, label: str) -> str:
    value = node.findtext(path)
    if value is None or not value.strip():
        raise ExposureFxAdditionalResultsError(f"pinned FX portfolio is missing {label}")
    return value.strip()


def _validate_source_portfolio(request: RunRequest) -> tuple[dict[str, FXForward], str]:
    path = request.input_dir / "portfolio_fx.xml"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("pinned original portfolio_fx.xml is unavailable") from exc
    digest = sha256(raw).hexdigest()
    if digest != _EXPOSURE_FX_SOURCE_SHA256["portfolio"]:
        raise ExposureFxAdditionalResultsError("portfolio_fx.xml differs from pinned original Exposure FX input")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("pinned original portfolio_fx.xml is invalid") from exc
    if root.tag != "Portfolio":
        raise ExposureFxAdditionalResultsError("pinned original FX portfolio must have a Portfolio root")
    source_trades: dict[str, FXForward] = {}
    for node in root.findall("./Trade"):
        kind = (node.findtext("./TradeType") or "").strip().lower()
        if kind != "fxforward":
            continue
        trade_id = node.get("id", "").strip()
        envelope = node.find("./Envelope")
        data = node.find("./FxForwardData")
        if not trade_id or envelope is None or data is None:
            raise ExposureFxAdditionalResultsError("pinned FX forward has incomplete source terms")
        counterparty = _required_text(envelope, "./CounterParty", "counterparty")
        netting_set = (envelope.findtext("./NettingSetId") or counterparty).strip()
        try:
            value_date = date.fromisoformat(_required_text(data, "./ValueDate", "value date"))
            trade = FXForward(
                trade_id,
                counterparty,
                netting_set,
                value_date,
                _required_text(data, "./BoughtCurrency", "bought currency"),
                float(_required_text(data, "./BoughtAmount", "bought amount")),
                _required_text(data, "./SoldCurrency", "sold currency"),
                float(_required_text(data, "./SoldAmount", "sold amount")),
            )
        except (TypeError, ValueError) as exc:
            raise ExposureFxAdditionalResultsError(f"invalid pinned FX forward terms for {trade_id}") from exc
        if trade_id in source_trades:
            raise ExposureFxAdditionalResultsError(f"duplicate pinned FX trade id {trade_id}")
        source_trades[trade_id] = trade
    if tuple(source_trades) != ("FXFWD_EURUSD_10Y", "FXFWD_MATURING"):
        raise ExposureFxAdditionalResultsError("pinned source portfolio FX-forward membership changed")
    for trade in request.portfolio:
        if source_trades.get(trade.trade_id) != trade:
            raise ExposureFxAdditionalResultsError(
                f"request FX forward {trade.trade_id} does not exactly match portfolio_fx.xml"
            )
    return source_trades, digest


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
    products = [node for node in engine_root.findall("./Product") if node.get("type") == "FxForward"]
    if len(products) != 1:
        raise ExposureFxAdditionalResultsError("pinned pricingengine.xml must select one FxForward engine")
    product = products[0]
    if (product.attrib != {"type": "FxForward"}
            or [child.tag for child in product] != ["Model", "ModelParameters", "Engine", "EngineParameters"]
            or product.findtext("./Model", "").strip() != "DiscountedCashflows"
            or product.findtext("./Engine", "").strip() != "DiscountingFxForwardEngine"
            or any(list(product.find(tag)) or (product.findtext(tag) or "").strip()
                   for tag in ("./ModelParameters", "./EngineParameters"))):
        raise ExposureFxAdditionalResultsError("FxForward pricing engine differs from DiscountingFxForwardEngine source config")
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
        if pay_date <= request.context.asof:
            raise ExposureFxAdditionalResultsError(
                f"FX forward {trade.trade_id} is settled at the valuation date; expired-trade results are unsupported"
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
    if request.context.base_currency != "EUR" or market.base_currency != "EUR":
        raise ExposureFxAdditionalResultsError("the original Exposure FX slice requires EUR base currency")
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


def populate_exposure_fx_forward_additional_results(
    request: RunRequest,
    *,
    multiplier: float = 1.0,
) -> ExposureFxAdditionalResultsPopulation:
    """Build report rows and base NPVs for the supported raw FX-forward subset.

    The request must contain only unsettled physical EUR/USD forwards. The
    source-bound curve builder rejects any market snapshot other than the
    pinned Exposure inputs. Callers can render ``population.rows`` with the
    existing parsed NPV report configuration.
    """
    if not isinstance(request, RunRequest):
        raise ExposureFxAdditionalResultsError("request must be a typed RunRequest")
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
    market = _built_market(closure)
    _validate_selected_market(request, market)
    evaluations = _evaluations(request, market)
    pricing = price(request.context, request.portfolio, evaluations, market)
    rows = tuple(
        populate_fx_forward_additional_results(trade, evaluated, market, multiplier=multiplier)
        for trade, evaluated in zip(request.portfolio, evaluations, strict=True)
    )
    return ExposureFxAdditionalResultsPopulation(
        tuple(sorted((*closure.source_sha256,
                      ("portfolio", portfolio_digest),
                      ("ore_fx", ore_digest),
                      ("pricingengine", engine_digest)))),
        market, evaluations, pricing, rows,
    )
