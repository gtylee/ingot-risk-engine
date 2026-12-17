"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.domain import FXForward, RunRequest
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_types import BuiltMarket
from ingot.market.ql_conventions import _bday, _source_calendar
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError, _ExposureFxOptionTerms
from ingot.adapters.ore_trade_validation import UnsupportedTradeTerm, validate_fx_forward
from ingot.adapters.product_inputs.ore_fx_forward import parse_fx_forward_data
from ingot.errors import UnsupportedInputError
from ingot.products.fx_option import FxOptionContract

# This legacy report family already requires this selected source market.
_FORWARD_SOURCE_PAIR = ("EUR", "USD")


def _require_supported_base_currency(base_currency: str) -> None:
    if base_currency not in {"EUR", "USD"}:
        raise ExposureFxAdditionalResultsError(
            f"the pinned EUR/USD market supports EUR or USD report bases, not {base_currency!r}"
        )


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())

def _source_pay_date(value_date: date, conventions_file: Path) -> date:
    """Resolve the default native physical FX payment date from its value/fixing date."""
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
    allowed = {"Id", "SpotDays", "SourceCurrency", "TargetCurrency", "PointsFactor",
               "AdvanceCalendar", "SpotRelative", "Convention"}
    if (set(fields) - allowed or not {"SpotDays", "SourceCurrency", "TargetCurrency",
                                     "PointsFactor", "AdvanceCalendar"} <= fields.keys()):
        raise ExposureFxAdditionalResultsError(
            "EUR/USD FX convention has unsupported or missing settlement fields"
        )
    try:
        spot_days = int(fields["SpotDays"])
        points_factor = float(fields["PointsFactor"])
        calendar = _source_calendar(fields["AdvanceCalendar"])
        convention = _bday(fields.get("Convention", "F"))
    except (ValueError, TypeError) as exc:
        raise ExposureFxAdditionalResultsError("EUR/USD FX settlement convention is invalid") from exc
    if (spot_days < 0 or not points_factor > 0 or calendar is None
            or {fields["SourceCurrency"].upper(), fields["TargetCurrency"].upper()}
            != {"EUR", "USD"}
            or fields.get("SpotRelative", "true").casefold() not in {"true", "false"}):
        raise ExposureFxAdditionalResultsError("EUR/USD FX settlement convention is unsupported")
    ql_value = ql.Date(value_date.day, value_date.month, value_date.year)
    # FxForward::build uses the convention's lag when no explicit payment
    # data is supplied; explicit SettlementData is resolved separately.
    return _date(calendar.advance(ql_value, spot_days, ql.Days, convention))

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


def _portfolio_path(request: RunRequest) -> Path:
    configured = request.source_files.get("portfolioFile") if request.source_files else None
    if configured is not None:
        return Path(configured)
    # Directly constructed requests remain supported; locate the source by
    # its XML role rather than assuming a particular portfolio filename.
    candidates = []
    for candidate in request.input_dir.glob("*.xml"):
        try:
            root = ET.parse(candidate).getroot()
        except (OSError, ET.ParseError):
            continue
        if root.tag != "Portfolio":
            continue
        nodes = root.findall("./Trade")
        if request.portfolio:
            wanted = {trade.trade_id for trade in request.portfolio}
            available = {(node.get("id") or "").strip() for node in nodes
                         if (node.findtext("./TradeType") or "").strip().casefold() == "fxforward"}
            if wanted and wanted.issubset(available):
                candidates.append(candidate)
        elif any((node.findtext("./TradeType") or "").strip().casefold() == "fxoption"
                 for node in nodes):
            candidates.append(candidate)
    if len(candidates) != 1:
        raise ExposureFxAdditionalResultsError("one configured Portfolio source is required")
    return candidates[0]

def _validate_source_portfolio(request: RunRequest) -> tuple[dict[str, FXForward], str]:
    path = _portfolio_path(request)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("configured FX portfolio source is unavailable") from exc
    digest = sha256(raw).hexdigest()
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("configured FX portfolio source is invalid") from exc
    if root.tag != "Portfolio":
        raise ExposureFxAdditionalResultsError("configured FX portfolio source must have a Portfolio root")
    source_trades: dict[str, FXForward] = {}
    for node in root.findall("./Trade"):
        kind = (node.findtext("./TradeType") or "").strip().lower()
        if kind != "fxforward":
            continue
        trade_id = node.get("id", "").strip()
        envelope = node.find("./Envelope")
        data = node.find("./FxForwardData")
        if (not trade_id or node.attrib != {"id": trade_id}
                or [child.tag for child in node] != ["TradeType", "Envelope", "FxForwardData"]
                or envelope is None or data is None
                or envelope.attrib
                or [child.tag for child in envelope] != ["CounterParty", "NettingSetId", "AdditionalFields"]
                or any(child.attrib for child in envelope)):
            raise ExposureFxAdditionalResultsError("source FX forward has incomplete or unaccounted fields")
        try:
            validate_fx_forward(data)
        except UnsupportedTradeTerm as exc:
            raise ExposureFxAdditionalResultsError(str(exc)) from exc
        counterparty = _required_text(envelope, "./CounterParty", "counterparty")
        netting_set = (envelope.findtext("./NettingSetId") or counterparty).strip()
        try:
            trade = parse_fx_forward_data(
                data, trade_id=trade_id, counterparty=counterparty, netting_set=netting_set,
                conventions_file=request.conventions_file,
            )
        except (TypeError, ValueError, UnsupportedInputError) as exc:
            raise ExposureFxAdditionalResultsError(f"invalid source FX forward terms for {trade_id}: {exc}") from exc
        if (trade.bought_currency, trade.sold_currency) == _FORWARD_SOURCE_PAIR[::-1]:
            fields = envelope.find("AdditionalFields")
            if (trade.settlement != "Physical" or data.find("SettlementData") is not None
                    or fields.attrib or len(fields) or (fields.text or "").strip()):
                raise ExposureFxAdditionalResultsError(
                    "reverse physical FX forward requires the regular source payment convention "
                    "without settlement or discount overrides")
        if trade_id in source_trades:
            raise ExposureFxAdditionalResultsError(f"duplicate source FX trade id {trade_id}")
        source_trades[trade_id] = trade
    if not source_trades:
        raise ExposureFxAdditionalResultsError("source portfolio has no supported FX forwards")
    requested_forwards = {trade.trade_id for trade in request.portfolio if isinstance(trade, FXForward)}
    if not requested_forwards.issubset(source_trades):
        raise ExposureFxAdditionalResultsError("request FX-forward membership differs from source portfolio")
    for trade in request.portfolio:
        if isinstance(trade, FXForward) and source_trades.get(trade.trade_id) != trade:
            raise ExposureFxAdditionalResultsError(
                f"request FX forward {trade.trade_id} does not exactly match the configured portfolio source"
            )
    return source_trades, digest

def _source_fx_options(
    request: RunRequest, *, trade_ids: tuple[str, ...] | None = None,
) -> tuple[tuple[FxOptionContract, ...], str]:
    """Read supported European cash-settled FX option terms from configured XML."""
    path = _portfolio_path(request)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("configured FX portfolio source is unavailable") from exc
    digest = sha256(raw).hexdigest()
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("configured FX portfolio source is invalid") from exc
    if root.tag != "Portfolio":
        raise ExposureFxAdditionalResultsError("configured FX portfolio source must have a Portfolio root")
    result: list[FxOptionContract] = []
    if trade_ids is not None and (not trade_ids or len(set(trade_ids)) != len(trade_ids)):
        raise ExposureFxAdditionalResultsError("FX option selection requires unique IDs")
    for node in root.findall("./Trade"):
        if trade_ids is not None and node.get("id") not in trade_ids:
            continue
        if (node.findtext("./TradeType") or "").strip().casefold() != "fxoption":
            continue
        trade_id = (node.get("id") or "").strip()
        envelope, data = node.find("./Envelope"), node.find("./FxOptionData")
        if not trade_id or envelope is None or data is None:
            raise ExposureFxAdditionalResultsError("source FX option has incomplete terms")
        if (node.attrib != {"id": trade_id}
                or [child.tag for child in node] != ["TradeType", "Envelope", "FxOptionData"]
                or [child.tag for child in envelope] != ["CounterParty", "NettingSetId", "AdditionalFields"]
                or envelope.attrib or any(child.attrib or list(child) for child in envelope)
                or data.attrib):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} contains unsupported source fields")
        option_data = data.find("./OptionData")
        if option_data is None or [child.tag for child in data] != [
                "OptionData", "BoughtCurrency", "BoughtAmount", "SoldCurrency", "SoldAmount"]:
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} has unsupported FxOptionData")
        option_tags = [child.tag for child in option_data]
        allowed = {"LongShort", "OptionType", "Style", "Settlement", "SettlementMethod",
                   "PayOffAtExpiry", "ExerciseDates", "PaymentData", "Premiums", "PremiumAmount",
                   "PremiumCurrency", "PremiumPayDate"}
        if option_data.attrib or len(option_tags) != len(set(option_tags)) or set(option_tags) - allowed:
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} has unsupported OptionData")
        dates = option_data.find("./ExerciseDates")
        if dates is None or dates.attrib or not dates.findall("./ExerciseDate") or any(
                child.tag != "ExerciseDate" or child.attrib or list(child) for child in dates):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} needs valid exercise dates")
        if any(list(child) or child.attrib for child in option_data
               if child.tag not in {"ExerciseDates", "Premiums", "PaymentData"}):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} contains nested option parameters")
        style = option_data.findtext("./Style", "European").strip()
        settlement = option_data.findtext("./Settlement", "Cash").strip()
        if (option_data.findtext("./LongShort", "").strip() not in {"Long", "Short"}
                or option_data.findtext("./OptionType", "").strip() not in {"Call", "Put"}
                or style not in {"European", "Bermudan", "American"}
                or settlement not in {"Cash", "Physical"}
                or option_data.findtext("./PayOffAtExpiry", "").strip() != "false"):
            raise ExposureFxAdditionalResultsError(f"FX option {trade_id} has unsupported option terms")
        counterparty = _required_text(envelope, "./CounterParty", "counterparty")
        netting_set = _required_text(envelope, "./NettingSetId", "netting set")
        try:
            exercise_dates = tuple(date.fromisoformat((item.text or "").strip())
                                   for item in dates.findall("./ExerciseDate"))
            premium_groups = option_data.findall("./Premiums")
            if len(premium_groups) > 1 or any(
                    group.attrib or (group.text or "").strip()
                    or any(item.tag != "Premium" for item in group) for group in premium_groups):
                raise ValueError("unsupported Premiums structure")
            premiums = option_data.findall("./Premiums/Premium")
            legacy_amount = option_data.findtext("./PremiumAmount", "").strip()
            if len(premiums) > 1 or (premiums and legacy_amount):
                raise ValueError("multiple or mixed premium formats are unsupported")
            if premiums:
                premium = premiums[0]
                if (premium.attrib or {child.tag for child in premium} != {"Amount", "Currency", "PayDate"}
                        or len(premium) != 3 or any(child.attrib or list(child) for child in premium)):
                    raise ValueError("unsupported premium fields")
                premium_amount = float(_required_text(premium, "./Amount", "premium amount"))
                premium_currency = _required_text(premium, "./Currency", "premium currency")
                premium_date = date.fromisoformat(_required_text(premium, "./PayDate", "premium pay date"))
            elif legacy_amount:
                premium_amount = float(legacy_amount)
                premium_currency = _required_text(option_data, "./PremiumCurrency", "premium currency")
                premium_date = date.fromisoformat(_required_text(option_data, "./PremiumPayDate", "premium pay date"))
            else:
                premium_amount, premium_currency, premium_date = 0.0, None, None
            payment_nodes = option_data.findall("./PaymentData")
            if len(payment_nodes) > 1:
                raise ValueError("duplicate option PaymentData")
            settlement_date = None
            if payment_nodes:
                payment = payment_nodes[0]
                if payment.attrib or len(payment) != 1 or payment[0].tag != "Dates" or payment[0].attrib:
                    raise ValueError("only explicit option PaymentData dates are supported")
                dates_node = payment[0]
                if dates_node is None or len(dates_node) == 0 or any(
                        item.tag != "Date" or item.attrib or list(item) for item in dates_node):
                    raise ValueError("invalid option payment dates")
                settlement_date = date.fromisoformat(_required_text(dates_node, "./Date", "settlement date"))
            terms = FxOptionContract(
                trade_id=trade_id,
                expiry=exercise_dates[-1],
                option_type=option_data.findtext("./OptionType", "").strip(),
                bought_currency=_required_text(data, "./BoughtCurrency", "bought currency"),
                bought_amount=float(_required_text(data, "./BoughtAmount", "bought amount")),
                sold_currency=_required_text(data, "./SoldCurrency", "sold currency"),
                sold_amount=float(_required_text(data, "./SoldAmount", "sold amount")),
                position=1 if option_data.findtext("./LongShort", "").strip() == "Long" else -1,
                counterparty=counterparty,
                netting_set=netting_set,
                style=style,
                settlement=settlement,
                settlement_method=(option_data.findtext("./SettlementMethod") or "").strip() or None,
                settlement_date=settlement_date,
                exercise_dates=exercise_dates,
                premium_amount=premium_amount,
                premium_currency=premium_currency,
                premium_pay_date=premium_date,
            )
        except (TypeError, ValueError) as exc:
            raise ExposureFxAdditionalResultsError(f"invalid FX option source terms for {trade_id}") from exc
        try:
            terms.require_cash_at_expiry()
        except ValueError as exc:
            raise ExposureFxAdditionalResultsError(
                f"FX option {trade_id} is outside the supported European cash-at-expiry settlement/premium scope: {exc}") from exc
        if len(terms.exercise_dates) != 1:
            raise ExposureFxAdditionalResultsError(
                f"FX option {trade_id} is outside the supported European cash-at-expiry settlement/premium scope")
        result.append(terms)
    if not result or (trade_ids is not None and (
            len(result) != len(trade_ids)
            or {terms.trade_id for terms in result} != set(trade_ids))):
        raise ExposureFxAdditionalResultsError("selected FX options differ from source portfolio")
    return tuple(result), digest
