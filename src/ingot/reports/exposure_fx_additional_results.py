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
from ingot.market_builders.exposure_usd_in_eur import (
    ExposureUsdInEurClosure,
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.reports.additional_results import (
    AdditionalCashflowResult,
    AdditionalResultsEventContext,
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


@dataclass(frozen=True, slots=True)
class ExposureFxOptionEvaluation:
    """One raw-source FX option NPV in sold and base currencies."""

    trade_id: str
    expiry: date
    strike: float
    npv_currency: str
    npv_local: float
    npv_base: float
    expired: bool

    def __post_init__(self) -> None:
        if (not isinstance(self.trade_id, str) or not self.trade_id.strip()
                or self.npv_currency != "USD" or type(self.expired) is not bool):
            raise ExposureFxAdditionalResultsError("invalid source FX option evaluation identity")
        if (not isinstance(self.expiry, date) or isinstance(self.strike, bool)
                or not isinstance(self.strike, (int, float))
                or not isfinite(self.strike) or self.strike <= 0):
            raise ExposureFxAdditionalResultsError("FX option expiry and strike must be valid")
        if (isinstance(self.npv_local, bool) or isinstance(self.npv_base, bool)
                or not isinstance(self.npv_local, (int, float))
                or not isinstance(self.npv_base, (int, float))
                or not isfinite(self.npv_local) or not isfinite(self.npv_base)):
            raise ExposureFxAdditionalResultsError("FX option NPVs must be finite")


@dataclass(frozen=True, slots=True)
class ExposureFxOptionPopulation:
    """Raw source, QL prices, and native additional-result rows for three options."""

    source_sha256: tuple[tuple[str, str], ...]
    market: BuiltMarket
    evaluations: tuple[ExposureFxOptionEvaluation, ...]
    rows: tuple[AdditionalTradeResults, ...]

    def __post_init__(self) -> None:
        source_sha256 = tuple(tuple(item) for item in self.source_sha256)
        evaluations, rows = tuple(self.evaluations), tuple(self.rows)
        ids = tuple(item.trade_id for item in evaluations)
        if (not isinstance(self.market, BuiltMarket) or self.market.base_currency != "EUR"
                or not source_sha256 or any(len(item) != 2 for item in source_sha256)
                or not ids or len(ids) != len(set(ids))
                or tuple(row.trade_id for row in rows) != ids
                or any(row.product != "FxOption" for row in rows)):
            raise ExposureFxAdditionalResultsError("FX option population must preserve source ordering and provenance")
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "rows", rows)


@dataclass(frozen=True, slots=True)
class _ExposureFxOptionTerms:
    trade_id: str
    counterparty: str
    netting_set: str
    expiry: date
    call_put: str
    bought_currency: str
    bought_amount: float
    sold_currency: str
    sold_amount: float

    @property
    def strike(self) -> float:
        return self.sold_amount / self.bought_amount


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


def _source_fx_options(request: RunRequest) -> tuple[tuple[_ExposureFxOptionTerms, ...], str]:
    """Read the three bounded option terms from the exact original portfolio."""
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
        raise ExposureFxAdditionalResultsError("pinned original FX portfolio is invalid") from exc
    expected_ids = (
        "FX_CALL_OPTION_EURUSD_10Y", "FX_PUT_OPTION_EURUSD_10Y", "FX_CALL_MATURING",
    )
    result: list[_ExposureFxOptionTerms] = []
    for node in root.findall("./Trade"):
        if (node.findtext("./TradeType") or "").strip().lower() != "fxoption":
            continue
        trade_id = (node.get("id") or "").strip()
        envelope, data = node.find("./Envelope"), node.find("./FxOptionData")
        if not trade_id or envelope is None or data is None:
            raise ExposureFxAdditionalResultsError("pinned FX option has incomplete source terms")
        if (node.attrib != {"id": trade_id}
                or [child.tag for child in node] != ["TradeType", "Envelope", "FxOptionData"]
                or [child.tag for child in envelope] != ["CounterParty", "NettingSetId", "AdditionalFields"]
                or list(envelope.attrib) or list(data.attrib)):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} contains unsupported source fields")
        option_data = data.find("./OptionData")
        if option_data is None or [child.tag for child in data] != [
            "OptionData", "BoughtCurrency", "BoughtAmount", "SoldCurrency", "SoldAmount",
        ]:
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} has unsupported FxOptionData")
        if (option_data.attrib or [child.tag for child in option_data] != [
                "LongShort", "OptionType", "Style", "Settlement", "PayOffAtExpiry", "ExerciseDates",
        ]):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} has unsupported OptionData")
        dates = option_data.find("./ExerciseDates")
        if dates is None or dates.attrib or [child.tag for child in dates] != ["ExerciseDate"]:
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} must have one European exercise date")
        if any(list(child) or child.attrib for child in option_data if child.tag != "ExerciseDates"):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} contains nested option parameters")
        if (option_data.findtext("./LongShort", "").strip() != "Long"
                or option_data.findtext("./OptionType", "").strip() not in {"Call", "Put"}
                or option_data.findtext("./Style", "").strip() != "European"
                or option_data.findtext("./Settlement", "").strip() != "Cash"
                or option_data.findtext("./PayOffAtExpiry", "").strip() != "false"):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} differs from supported long cash European terms")
        counterparty = _required_text(envelope, "./CounterParty", "counterparty")
        netting_set = _required_text(envelope, "./NettingSetId", "netting set")
        try:
            terms = _ExposureFxOptionTerms(
                trade_id, counterparty, netting_set,
                date.fromisoformat(_required_text(dates, "./ExerciseDate", "exercise date")),
                option_data.findtext("./OptionType", "").strip(),
                _required_text(data, "./BoughtCurrency", "bought currency"),
                float(_required_text(data, "./BoughtAmount", "bought amount")),
                _required_text(data, "./SoldCurrency", "sold currency"),
                float(_required_text(data, "./SoldAmount", "sold amount")),
            )
        except (TypeError, ValueError) as exc:
            raise ExposureFxAdditionalResultsError(f"invalid FX option source terms for {trade_id}") from exc
        if ((terms.bought_currency, terms.sold_currency) != ("EUR", "USD")
                or terms.bought_amount <= 0 or terms.sold_amount <= 0):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} is not a positive EUR/USD option")
        result.append(terms)
    if tuple(item.trade_id for item in result) != expected_ids:
        raise ExposureFxAdditionalResultsError("pinned source FX option membership or ordering changed")
    return tuple(result), digest


def _source_fx_volatility(request: RunRequest) -> ql.BlackVolTermStructure:
    """Build the source-configured EUR/USD ATM variance curve with QuantLib."""
    try:
        root = ET.parse(request.curve_config_file).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ExposureFxAdditionalResultsError("cannot read source FX volatility curve configuration") from exc
    candidates = [node for node in root.findall("./FXVolatilities/FXVolatility")
                  if node.findtext("./CurveId", "").strip() == "EURUSD"]
    if len(candidates) != 1:
        raise ExposureFxAdditionalResultsError("raw curve configuration must contain one EURUSD FX volatility curve")
    node = candidates[0]
    fields = {child.tag: (child.text or "").strip() for child in node}
    expected = {
        "CurveId": "EURUSD", "CurveDescription": "", "Dimension": "ATM",
        "Expiries": "1M,3M,6M,1Y,2Y,3Y,10Y", "FXSpotID": "FX/EUR/USD",
        "FXForeignCurveID": "Yield/USD/USD1D", "FXDomesticCurveID": "Yield/EUR/EUR1D",
    }
    if fields != expected or any(child.attrib or list(child) for child in node):
        raise ExposureFxAdditionalResultsError("EURUSD FX volatility configuration differs from pinned ATM source conventions")
    tenors = tuple(value.strip() for value in fields["Expiries"].split(","))
    expected_keys = {f"FX_OPTION/RATE_LNVOL/EUR/USD/{tenor}/ATM" for tenor in tenors}
    found: dict[str, float] = {}
    try:
        lines = request.market_data_file.read_text().splitlines()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("raw FX volatility quotes are unavailable") from exc
    for line in lines:
        fields = line.split()
        if len(fields) != 3 or fields[1] not in expected_keys:
            continue
        if fields[0] != "20160205" or fields[1] in found:
            raise ExposureFxAdditionalResultsError("EURUSD ATM quotes have duplicate or non-source dates")
        try:
            quote = float(fields[2])
        except ValueError as exc:
            raise ExposureFxAdditionalResultsError(f"invalid source volatility quote {fields[1]}") from exc
        if not isfinite(quote) or quote <= 0:
            raise ExposureFxAdditionalResultsError(f"source volatility quote {fields[1]} must be positive and finite")
        found[fields[1]] = quote
    if set(found) != expected_keys:
        raise ExposureFxAdditionalResultsError("raw market is missing one or more configured EURUSD ATM quotes")

    asof = ql.Date(request.context.asof.day, request.context.asof.month, request.context.asof.year)
    calendar = ql.JointCalendar(
        ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement), ql.JoinHolidays,
    )
    dates = [calendar.advance(asof, ql.Period(tenor), ql.Following) for tenor in tenors]
    vols = [found[f"FX_OPTION/RATE_LNVOL/EUR/USD/{tenor}/ATM"] for tenor in tenors]
    surface = ql.BlackVarianceCurve(asof, dates, vols, ql.Actual365Fixed(), False)
    surface.enableExtrapolation()
    return surface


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

    The request must contain only physical EUR/USD forwards settling today or
    later. The source-bound curve builder rejects any market snapshot other
    than the pinned Exposure inputs. Callers can render ``population.rows``
    with the existing parsed NPV report configuration.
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
