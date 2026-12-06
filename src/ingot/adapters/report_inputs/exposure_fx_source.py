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
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, _EXPOSURE_FX_SOURCE_SHA256, _ExposureFxOptionTerms

def _require_supported_base_currency(base_currency: str) -> None:
    if base_currency not in {"EUR", "USD"}:
        raise ExposureFxAdditionalResultsError(
            f"the pinned EUR/USD market supports EUR or USD report bases, not {base_currency!r}"
        )


def _built_market(
    closure: ExposureUsdInEurClosure,
    base_currency: str,
) -> BuiltMarket:
    if not isinstance(closure, ExposureUsdInEurClosure):
        raise ExposureFxAdditionalResultsError("expected source-built USD-IN-EUR closure")
    _require_supported_base_currency(base_currency)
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
        base_currency,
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
    try:
        return fx_spot_conversion_factor(
            market.fx_spots_asof, currency, market.base_currency,
        )
    except ValueError as exc:
        raise ExposureFxAdditionalResultsError(
            f"source FX spot from {currency} to base {market.base_currency} is unavailable: {exc}"
        ) from exc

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
