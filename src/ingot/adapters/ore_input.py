"""Strict adapter for the supported raw-input ORE-compatible pricing slice.

The adapter deliberately supports a small, explicit subset: fixed/float
vanilla swaps, deliverable FX forwards, quote-based curve files, and NPV
analytics (plus swap cashflows). It never
reads native ORE output and rejects unsupported active features before the
engine can publish reports.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.domain import FXForward, RunRequest, Swap, SwapLeg, Trade, ValuationContext


class UnsupportedInputError(ValueError):
    """The requested ORE file uses a feature outside the validated subset."""


def _xml(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"cannot read XML input {path}: {exc}") from exc


def _param(parent: ET.Element, name: str, default: str | None = None) -> str:
    node = parent.find(f"./Parameter[@name='{name}']")
    if node is None or node.text is None or not node.text.strip():
        if default is not None:
            return default
        raise ValueError(f"missing ORE parameter {name!r}")
    return node.text.strip()


def _single_text(parent: ET.Element, path: str, label: str) -> str:
    node = parent.find(path)
    if node is None or node.text is None or not node.text.strip():
        raise ValueError(f"missing {label}")
    return node.text.strip()


def _date_ore(value: str, label: str) -> date:
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass
    raise ValueError(f"unsupported {label} date {value!r}")


def _resolve(root: Path, configured: str) -> Path:
    path = Path(configured)
    return (path if path.is_absolute() else root / path).resolve()


def _active(node: ET.Element) -> bool:
    value = _param(node, "active", "N").upper()
    if value not in {"Y", "N"}:
        raise ValueError(f"analytic active flag must be Y or N, got {value!r}")
    return value == "Y"


def _parse_leg(node: ET.Element) -> SwapLeg:
    kind = _single_text(node, "./LegType", "leg type").lower()
    if kind not in {"fixed", "floating"}:
        raise UnsupportedInputError(f"unsupported swap leg type {kind!r}")
    if _single_text(node, "./Payer", "payer flag").lower() not in {"true", "false"}:
        raise ValueError("Payer must be true or false")
    payer = _single_text(node, "./Payer", "payer flag").lower() == "true"
    currency = _single_text(node, "./Currency", "currency").upper()
    if currency != "EUR":
        raise UnsupportedInputError(f"initial acceptance slice only supports EUR, got {currency}")

    notionals = node.findall("./Notionals/Notional")
    if len(notionals) != 1 or not notionals[0].text:
        raise UnsupportedInputError("only a single constant notional per leg is supported")
    notional = float(notionals[0].text)

    schedule = node.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("only rule-based schedules are supported")
    rule = _single_text(schedule, "./Rule", "schedule rule")
    if rule.lower() != "forward":
        raise UnsupportedInputError(f"unsupported schedule rule {rule!r}")
    if schedule.find("./FirstDate") is not None and (schedule.findtext("./FirstDate") or "").strip():
        raise UnsupportedInputError("stub first dates are not supported")
    if schedule.find("./LastDate") is not None and (schedule.findtext("./LastDate") or "").strip():
        raise UnsupportedInputError("stub last dates are not supported")
    if schedule.find("./EndOfMonth") is not None and (schedule.findtext("./EndOfMonth") or "").strip().lower() in {"true", "y", "1"}:
        raise UnsupportedInputError("end-of-month schedules are not supported in the initial slice")

    start = _date_ore(_single_text(schedule, "./StartDate", "schedule start"), "schedule start")
    end = _date_ore(_single_text(schedule, "./EndDate", "schedule end"), "schedule end")
    tenor = _single_text(schedule, "./Tenor", "schedule tenor")
    calendar = _single_text(schedule, "./Calendar", "schedule calendar")
    convention = _single_text(schedule, "./Convention", "schedule convention")
    term_convention = _single_text(schedule, "./TermConvention", "schedule term convention")
    day_count = _single_text(node, "./DayCounter", "day counter")
    payment_convention = _single_text(node, "./PaymentConvention", "payment convention")
    if payment_convention.upper() != convention.upper():
        raise UnsupportedInputError("separate payment-date convention is not represented in the MVP domain model")

    if kind == "fixed":
        rates = node.findall("./FixedLegData/Rates/Rate")
        if len(rates) != 1 or not rates[0].text:
            raise UnsupportedInputError("only a single constant fixed rate per leg is supported")
        rate = float(rates[0].text)
        index, spread = None, 0.0
    else:
        if (node.findtext("./FloatingLegData/IsInArrears") or "false").strip().lower() not in {"false", "n", "0"}:
            raise UnsupportedInputError("in-arrears floating coupons are not supported")
        index = _single_text(node, "./FloatingLegData/Index", "floating index")
        spreads = node.findall("./FloatingLegData/Spreads/Spread")
        if len(spreads) > 1:
            raise UnsupportedInputError("only a single constant spread per leg is supported")
        spread = float(spreads[0].text) if spreads and spreads[0].text else 0.0
        rate = None
    fixing_days_text = node.findtext("./FloatingLegData/FixingDays") or "2"
    if kind == "fixed":
        fixing_days = 2
    else:
        fixing_days = int(fixing_days_text)

    return SwapLeg(payer, currency, notional, "fixed" if kind == "fixed" else "float",
                   start, end, tenor, calendar, convention, term_convention,
                   day_count, fixed_rate=rate, index=index, spread=spread,
                   fixing_days=fixing_days)


def _parse_portfolio(path: Path) -> tuple[Swap, ...]:
    root = _xml(path)
    if root.tag != "Portfolio":
        raise UnsupportedInputError("portfolio root must be <Portfolio>")
    trades: list[Trade] = []
    for trade in root.findall("./Trade"):
        envelope = trade.find("./Envelope")
        cp = _single_text(envelope, "./CounterParty", "counterparty") if envelope is not None else "UNKNOWN"
        ns = (envelope.findtext("./NettingSetId") or cp).strip() if envelope is not None else "UNKNOWN"
        trade_id = trade.attrib.get("id", "")
        kind = _single_text(trade, "./TradeType", "trade type").lower()
        if kind == "swap":
            data = trade.find("./SwapData")
            if data is None:
                raise ValueError("Swap trade is missing SwapData")
            legs = tuple(_parse_leg(leg) for leg in data.findall("./LegData"))
            if len(legs) != 2 or {leg.leg_type for leg in legs} != {"fixed", "float"}:
                raise UnsupportedInputError("supported Swap requires exactly one fixed and one floating leg")
            if len({(leg.currency, leg.start, leg.end, leg.notional) for leg in legs}) != 1:
                raise UnsupportedInputError("swap legs must share currency, dates, and constant notional")
            trades.append(Swap(trade_id, cp, ns, legs))
        elif kind == "fxforward":
            data = trade.find("./FxForwardData")
            if data is None:
                raise ValueError("FxForward trade is missing FxForwardData")
            trades.append(FXForward(
                trade_id, cp, ns,
                _date_ore(_single_text(data, "./ValueDate", "FX forward value date"), "FX forward value"),
                _single_text(data, "./BoughtCurrency", "bought currency"),
                float(_single_text(data, "./BoughtAmount", "bought amount")),
                _single_text(data, "./SoldCurrency", "sold currency"),
                float(_single_text(data, "./SoldAmount", "sold amount")),
            ))
        else:
            raise UnsupportedInputError(f"unsupported trade type {kind!r}; supported types are Swap and FxForward")
    return tuple(trades)


def read_request(ore_xml: Path) -> RunRequest:
    """Parse an ORE XML file in the standard case-root/Input layout."""
    ore_xml = Path(ore_xml).resolve()
    root = _xml(ore_xml)
    if root.tag != "ORE":
        raise UnsupportedInputError("root element must be <ORE>")
    setup = root.find("./Setup")
    if setup is None:
        raise ValueError("ORE input is missing Setup")

    # ORE examples are normally launched from a case root with ore.xml under
    # Input. Supporting root-level ore.xml too keeps the adapter easy to use.
    case_root = ore_xml.parent.parent if ore_xml.parent.name.lower() == "input" else ore_xml.parent
    input_dir = _resolve(case_root, _param(setup, "inputPath", "Input"))
    output_dir = _resolve(case_root, _param(setup, "outputPath", "Output"))
    market_data = _resolve(input_dir, _param(setup, "marketDataFile"))
    fixing_name = _param(setup, "fixingDataFile", "")
    fixing_data = _resolve(input_dir, fixing_name) if fixing_name else None
    curve_config = _resolve(input_dir, _param(setup, "curveConfigFile"))
    conventions = _resolve(input_dir, _param(setup, "conventionsFile"))
    market_config = _resolve(input_dir, _param(setup, "marketConfigFile"))
    portfolio_file = _resolve(input_dir, _param(setup, "portfolioFile"))

    asof = _date_ore(_param(setup, "asofDate"), "as-of")
    analytics = root.find("./Analytics")
    if analytics is None:
        raise ValueError("ORE input is missing Analytics")
    reports: dict[str, str] = {}
    base_currency = None
    supported = {"npv", "cashflow"}
    for analytic in analytics.findall("./Analytic"):
        if not _active(analytic):
            continue
        kind = analytic.attrib.get("type", "").strip()
        if kind not in supported:
            raise UnsupportedInputError(f"active analytic {kind!r} is outside the initial pricing slice")
        filename = _param(analytic, "outputFileName")
        if Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise UnsupportedInputError(f"report path must remain in output directory: {filename!r}")
        if kind in reports:
            raise ValueError(f"duplicate active analytic {kind!r}")
        reports[kind] = filename
        if kind == "npv":
            base_currency = _param(analytic, "baseCurrency", "EUR").upper()
    if not reports:
        raise ValueError("at least one supported active analytic is required")
    portfolio = _parse_portfolio(portfolio_file)
    if any(isinstance(trade, FXForward) for trade in portfolio) and "cashflow" in reports:
        raise UnsupportedInputError("cashflow analytic is not supported for portfolios containing FX forwards")
    if base_currency is None:
        base_currency = "EUR"
    if base_currency != "EUR":
        raise UnsupportedInputError(f"initial acceptance slice only supports EUR base currency, got {base_currency}")

    cfg = _xml(market_config)
    markets = root.find("./Markets")
    if markets is None:
        raise ValueError("ORE input is missing Markets configuration")
    configured_market = _param(markets, "pricing")
    config = cfg.find(f"./Configuration[@id='{configured_market}']")
    if config is None:
        raise UnsupportedInputError(f"selected pricing market configuration {configured_market!r} is not defined")
    market_configuration = configured_market

    return RunRequest(ValuationContext(asof, base_currency),
                      portfolio, input_dir, output_dir,
                      market_data, fixing_data, curve_config, conventions,
                      market_config, market_configuration, reports)
