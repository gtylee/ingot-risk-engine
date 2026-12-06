"""Strict adapter for the supported raw-input ORE-compatible pricing slice.

The adapter deliberately supports a small, explicit subset: fixed/float
vanilla swaps, deliverable FX forwards, quote-based curve files, and NPV
analytics (plus swap cashflows). It never
reads native ORE output and rejects unsupported active features before the
engine can publish reports. It resolves XML and paths into typed domain values;
it does not construct curves or write outputs.
"""
from __future__ import annotations

from datetime import date, datetime
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg, Trade, ValuationContext
from ingot.errors import UnsupportedInputError
from .ore_trade_validation import UnsupportedTradeTerm, validate_fx_forward, validate_leg
from .ore_run_validation import (UnsupportedRunConfiguration,
                                 validate_pricing_engines, validate_run_configuration)
from .ore_market_selection import resolve_pricing_configuration
from .ore_fx_conventions import resolve_fx_trade_settlements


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


def _use_at_par_coupons_trades(setup: ET.Element) -> bool:
    """Resolve ORE's trade-coupon projection setting before engine dispatch."""
    rows = setup.findall("./Parameter[@name='useAtParCouponsTrades']")
    if len(rows) > 1:
        raise ValueError("duplicate useAtParCouponsTrades setting")
    if not rows:
        return True
    value = (rows[0].text or "").strip()
    true_values = {"Y", "YES", "TRUE", "True", "true", "1"}
    false_values = {"N", "NO", "FALSE", "False", "false", "0"}
    if value not in true_values | false_values:
        raise ValueError("unsupported useAtParCouponsTrades setting")
    return value in true_values


def _parse_leg(node: ET.Element) -> SwapLeg:
    try:
        validate_leg(node)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    kind = _single_text(node, "./LegType", "leg type").lower()
    if kind not in {"fixed", "floating"}:
        raise UnsupportedInputError(f"unsupported swap leg type {kind!r}")
    if _single_text(node, "./Payer", "payer flag").lower() not in {"true", "false"}:
        raise ValueError("Payer must be true or false")
    payer = _single_text(node, "./Payer", "payer flag").lower() == "true"
    currency = _single_text(node, "./Currency", "currency").upper()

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
    fixing_days_node = node.find("./FloatingLegData/FixingDays")
    fixing_days_explicit = (fixing_days_node is not None and bool((fixing_days_node.text or "").strip()))
    fixing_days_text = ((fixing_days_node.text or "2").strip()
                        if fixing_days_node is not None else "2")
    if kind == "fixed":
        fixing_days = 2
    else:
        fixing_days = int(fixing_days_text)

    return SwapLeg(payer, currency, notional, "fixed" if kind == "fixed" else "float",
                   start, end, tenor, calendar, convention, term_convention,
                   day_count, fixed_rate=rate, index=index, spread=spread,
                   fixing_days=fixing_days, fixing_days_explicit=fixing_days_explicit)


def _parse_capfloor(trade: ET.Element, trade_id: str, cp: str, ns: str) -> CapFloorTrade:
    data = trade.find("./CapFloorData")
    if data is None:
        raise ValueError("CapFloor trade is missing CapFloorData")
    long_short = _single_text(data, "./LongShort", "cap/floor position").lower()
    if long_short not in {"long", "short"}:
        raise UnsupportedInputError(f"unsupported cap/floor position {long_short!r}")
    leg = data.find("./LegData")
    if leg is None or _single_text(leg, "./LegType", "cap/floor leg type").lower() != "floating":
        raise UnsupportedInputError("only single floating-leg caps and floors are supported")
    try:
        validate_leg(leg, capfloor=True)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    currency = _single_text(leg, "./Currency", "currency").upper()
    if (leg.findtext("./FloatingLegData/IsInArrears") or "false").strip().lower() not in {"false", "n", "0"}:
        raise UnsupportedInputError("in-arrears cap/floor coupons are not supported")
    caps = data.findall("./Caps/Cap")
    floors = data.findall("./Floors/Floor")
    if bool(caps) == bool(floors) or len(caps) + len(floors) != 1:
        raise UnsupportedInputError("a cap/floor trade must contain exactly one cap or floor strike")
    option_node = caps[0] if caps else floors[0]
    if not option_node.text:
        raise ValueError("cap/floor strike is empty")
    notional_nodes = leg.findall("./Notionals/Notional")
    if len(notional_nodes) != 1 or not notional_nodes[0].text:
        raise UnsupportedInputError("only a single constant cap/floor notional is supported")
    schedule = leg.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("cap/floor schedules must use explicit rule-based dates")
    if _single_text(schedule, "./Rule", "schedule rule").lower() != "forward":
        raise UnsupportedInputError("only forward cap/floor schedules are supported")
    if any((schedule.findtext(f"./{name}") or "").strip() for name in ("FirstDate", "LastDate")):
        raise UnsupportedInputError("cap/floor stub dates are not supported")
    if (schedule.findtext("./EndOfMonth") or "false").strip().lower() in {"true", "y", "1"}:
        raise UnsupportedInputError("end-of-month cap/floor schedules are not supported")
    convention = _single_text(schedule, "./Convention", "schedule convention")
    if _single_text(leg, "./PaymentConvention", "payment convention").upper() != convention.upper():
        raise UnsupportedInputError("separate cap/floor payment convention is not supported")
    floating = leg.find("./FloatingLegData")
    assert floating is not None
    spreads = floating.findall("./Spreads/Spread")
    if len(spreads) > 1:
        raise UnsupportedInputError("only a single constant cap/floor spread is supported")
    gearing_nodes = floating.findall("./Gearings/Gearing")
    if len(gearing_nodes) > 1:
        raise UnsupportedInputError("only a single constant cap/floor gearing is supported")
    fixing_days_node = floating.find("./FixingDays")
    fixing_days_explicit = (fixing_days_node is not None and bool((fixing_days_node.text or "").strip()))
    return CapFloorTrade(
        trade_id, cp, ns, currency, _single_text(floating, "./Index", "floating index"),
        "cap" if caps else "floor", 1.0 if long_short == "long" else -1.0,
        float(notional_nodes[0].text), float(option_node.text),
        float(spreads[0].text) if spreads and spreads[0].text else 0.0,
        float(gearing_nodes[0].text) if gearing_nodes and gearing_nodes[0].text else 1.0,
        _date_ore(_single_text(schedule, "./StartDate", "schedule start"), "schedule start"),
        _date_ore(_single_text(schedule, "./EndDate", "schedule end"), "schedule end"),
        _single_text(schedule, "./Tenor", "schedule tenor"),
        _single_text(schedule, "./Calendar", "schedule calendar"), convention,
        _single_text(schedule, "./TermConvention", "term convention"),
        _single_text(leg, "./DayCounter", "coupon day counter"),
        _single_text(leg, "./DayCounter", "index day counter"),
        int((fixing_days_node.text or "2").strip()) if fixing_days_node is not None else 2,
        fixing_days_explicit,
    )


def _parse_portfolio(path: Path) -> tuple[Trade, ...]:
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
            try:
                validate_fx_forward(data)
            except UnsupportedTradeTerm as exc:
                raise UnsupportedInputError(str(exc)) from exc
            trades.append(FXForward(
                trade_id, cp, ns,
                _date_ore(_single_text(data, "./ValueDate", "FX forward value date"), "FX forward value"),
                _single_text(data, "./BoughtCurrency", "bought currency"),
                float(_single_text(data, "./BoughtAmount", "bought amount")),
                _single_text(data, "./SoldCurrency", "sold currency"),
                float(_single_text(data, "./SoldAmount", "sold amount")),
            ))
        elif kind == "capfloor":
            trades.append(_parse_capfloor(trade, trade_id, cp, ns))
        else:
            raise UnsupportedInputError(f"unsupported trade type {kind!r}; supported types are Swap, FxForward and CapFloor")
    return tuple(trades)


def read_request(ore_xml: Path) -> RunRequest:
    """Parse raw ORE inputs and reject unsupported active features early.

    The input layout is resolved relative to a case root (normally with
    ``Input/ore.xml``). Inactive analytics are ignored; every active analytic
    must be supported and its output name must stay inside the output folder.
    """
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
    try:
        validate_run_configuration(root, input_dir, output_dir)
    except UnsupportedRunConfiguration as exc:
        raise UnsupportedInputError(str(exc)) from exc
    market_data = _resolve(input_dir, _param(setup, "marketDataFile"))
    fixing_name = _param(setup, "fixingDataFile", "")
    fixing_path = Path(fixing_name) if fixing_name else None
    if fixing_path is not None and not fixing_path.is_absolute():
        fixing_path = input_dir / fixing_path
    # Keep the final path component lexical so a configured symlink remains
    # visible to the strict raw fixing reader instead of resolving its target.
    fixing_data = Path(os.path.abspath(fixing_path)) if fixing_path is not None else None
    curve_config = _resolve(input_dir, _param(setup, "curveConfigFile"))
    conventions = _resolve(input_dir, _param(setup, "conventionsFile"))
    market_config = _resolve(input_dir, _param(setup, "marketConfigFile"))
    portfolio_file = _resolve(input_dir, _param(setup, "portfolioFile"))

    asof = _date_ore(_param(setup, "asofDate"), "as-of")
    analytics = root.find("./Analytics")
    if analytics is None:
        raise ValueError("ORE input is missing Analytics")
    reports: dict[str, str] = {}
    configured_base_currency: str | None = None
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
            configured_base_currency = _param(analytic, "baseCurrency", "").upper() or None
    if not reports:
        raise ValueError("at least one supported active analytic is required")
    portfolio = _parse_portfolio(portfolio_file)
    try:
        validate_pricing_engines(setup, input_dir,
                                 {"CapFloor" if isinstance(t, CapFloorTrade) else
                                  "FxForward" if isinstance(t, FXForward) else type(t).__name__
                                  for t in portfolio})
    except UnsupportedRunConfiguration as exc:
        raise UnsupportedInputError(str(exc)) from exc
    if any(isinstance(trade, FXForward) for trade in portfolio) and "cashflow" in reports:
        raise UnsupportedInputError("cashflow analytic is not supported for portfolios containing FX forwards")
    rates_currencies = {
        leg.currency
        for trade in portfolio if isinstance(trade, Swap)
        for leg in trade.legs
    } | {
        trade.currency for trade in portfolio if isinstance(trade, CapFloorTrade)
    }
    portfolio_currencies = set(rates_currencies)
    for trade in portfolio:
        if isinstance(trade, FXForward):
            portfolio_currencies.update((trade.bought_currency, trade.sold_currency))
    if configured_base_currency is None:
        if len(portfolio_currencies) != 1:
            raise UnsupportedInputError(
                "NPV baseCurrency is required when portfolio currencies do not identify one base"
            )
        base_currency = next(iter(portfolio_currencies))
    else:
        base_currency = configured_base_currency
        if (len(base_currency) != 3 or not base_currency.isascii()
                or not base_currency.isalpha()):
            raise ValueError(f"invalid NPV baseCurrency {base_currency!r}")
    mismatched_rates = sorted(currency for currency in rates_currencies
                              if currency != base_currency)
    if mismatched_rates:
        raise UnsupportedInputError(
            f"rates trade currency {mismatched_rates[0]} differs from configured base "
            f"{base_currency}; cross-currency rates cashflows are not supported"
        )

    markets = root.find("./Markets")
    if markets is None:
        raise ValueError("ORE input is missing Markets configuration")
    configured_market = _param(markets, "pricing")
    resolve_pricing_configuration(market_config, configured_market)
    market_configuration = configured_market

    imply_today_text = _param(setup, "implyTodaysFixings", "N").strip().upper()
    if imply_today_text not in {"Y", "N"}:
        raise ValueError("implyTodaysFixings must be Y or N")
    use_at_par_coupons_trades = _use_at_par_coupons_trades(setup)
    fx_settlement_dates = resolve_fx_trade_settlements(conventions, portfolio)
    return RunRequest(ValuationContext(asof, base_currency),
                      portfolio, input_dir, output_dir,
                      market_data, fixing_data, curve_config, conventions,
                      market_config, market_configuration, reports,
                      imply_today_text == "Y", fx_settlement_dates,
                      use_at_par_coupons_trades=use_at_par_coupons_trades)
