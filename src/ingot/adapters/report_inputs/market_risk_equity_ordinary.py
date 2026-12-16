"""Terms-selected ordinary equity option rows for mixed ORE MarketRisk books."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_run_validation import _parameters
from ingot.adapters.report_inputs.equity_linear_market import EquityLinearMarket
from ingot.adapters.report_inputs.equity_linear_source import (
    EquityLinearSource, EquityLinearTrade, _fields, _text_fields,
)
from ingot.adapters.report_inputs.exposure_equity_ordinary import (
    EquityOrdinaryReports, price_exposure_equity_ordinary,
)
from ingot.adapters.risk_inputs.ore_equity_risk_curves import build_equity_risk_curves
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import (
    _selected_config, resolve_equity_source_quotes, source_dividend_rate,
)
from ingot.adapters.risk_inputs.ore_equity_risk_source import _terms
from ingot.adapters.risk_inputs.ore_market_risk_equity import _clock
from ingot.adapters.source_binding import bind_source_file
from ingot.domain import RunRequest
from ingot.errors import UnsupportedInputError
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market.native_inputs import DatedCurve
from ingot.market.ql_conventions import _day_counter
from ingot.reports.ore_csv_schema import _maturity_time


@dataclass(frozen=True, slots=True)
class _CurveSource:
    entrypoint: Path
    request: RunRequest


def _option_trade(node: ET.Element, asof: date) -> EquityLinearTrade:
    _fields(node, {"TradeType", "Envelope", "EquityOptionData"}, attributes={"id"})
    _text_fields(node, {"TradeType"})
    envelope = node.find("Envelope")
    _fields(envelope, {"CounterParty"}, {"NettingSetId", "AdditionalFields"})
    _text_fields(envelope, {"CounterParty", "NettingSetId"})
    additional = envelope.find("AdditionalFields")
    if additional is not None and (additional.attrib or len(additional) or (additional.text or "").strip()):
        raise UnsupportedInputError("ordinary equity does not consume additional envelope fields")

    data = node.find("EquityOptionData")
    fields = {"Name", "Currency", "Strike", "Quantity"}
    _fields(data, fields | {"OptionData"})
    _text_fields(data, fields)
    option = data.find("OptionData")
    terms = {"LongShort", "OptionType", "Style", "Settlement"}
    legacy_premium = {"PremiumAmount", "PremiumCurrency", "PremiumPayDate"}
    _fields(option, terms | {"ExerciseDates"}, legacy_premium | {"PayOffAtExpiry", "Premiums"})
    _text_fields(option, terms | legacy_premium | {"PayOffAtExpiry"})
    if (option.findtext("Style") != "European" or option.findtext("Settlement") != "Cash"
            or option.findtext("OptionType") not in {"Call", "Put"}
            or option.findtext("PayOffAtExpiry", "false").lower() not in {"false", "n", "0"}):
        raise UnsupportedInputError("ordinary equity requires European cash exercise without payoff overrides")
    dates = option.find("ExerciseDates")
    _fields(dates, {"ExerciseDate"})
    _text_fields(dates, {"ExerciseDate"})
    parsed = _terms(node)
    expiry = parsed.contract.expiry
    if expiry <= asof or (parsed.premium_date is not None and not asof < parsed.premium_date <= expiry):
        raise UnsupportedInputError("ordinary equity requires future expiry and any premium on or before it")
    return EquityLinearTrade(parsed.contract, parsed.premium, parsed.premium_date)


def _validate_engine(root: ET.Element) -> None:
    entries = root.findall("./Product[@type='EquityOption']")
    if len(entries) != 1:
        raise UnsupportedInputError("ordinary equity requires one explicit EquityOption pricing engine")
    engine = entries[0]
    _fields(engine, {"Model", "Engine"}, {"ModelParameters", "EngineParameters"}, attributes={"type"})
    _text_fields(engine, {"Model", "Engine"})
    model_params, engine_params = engine.find("ModelParameters"), engine.find("EngineParameters")
    if (engine.findtext("Model") != "BlackScholesMerton"
            or engine.findtext("Engine") != "AnalyticEuropeanEngine"
            or (model_params is not None and (len(model_params) or model_params.attrib))
            or (engine_params is not None and (engine_params.attrib or len(engine_params) > 1))
            or any(p.tag != "Parameter" or p.attrib != {"name": "SensitivityTemplate"} or len(p)
                   for p in engine.findall("./EngineParameters/*"))):
        raise UnsupportedInputError("unsupported selected ordinary equity pricing engine")


def _options(root: ET.Element, asof: date, trade_ids: tuple[str, ...] | None):
    if root.tag != "Portfolio" or root.attrib or any(row.tag != "Trade" for row in root):
        raise UnsupportedInputError("ordinary equity requires an ORE Portfolio")
    ids = tuple(row.get("id", "") for row in root)
    if not ids or any(not value or value != value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise UnsupportedInputError("ordinary equity requires unique source trade IDs")
    chosen = ids if trade_ids is None else trade_ids
    if not chosen or len(chosen) != len(set(chosen)) or not set(chosen) <= set(ids):
        raise UnsupportedInputError("ordinary equity partition differs from source trade IDs")
    nodes = dict(zip(ids, root, strict=True))
    if any(nodes[trade_id].findtext("TradeType") != "EquityOption" for trade_id in chosen):
        raise UnsupportedInputError("ordinary equity requires a selected EquityOption-only partition")
    return tuple(_option_trade(nodes[trade_id], asof) for trade_id in sorted(chosen))


def _quoted_config(config, role, contract):
    name, currency = contract.underlying_id, contract.currency
    for section, prefix in (("EquityCurves", "Equity"), ("EquityVolatilities", "EquityVolatility")):
        mapping = role.objects[section]
        if (mapping.values.get(name) != f"{prefix}/{currency}/{name}"
                or mapping.source_ids.get(name) != mapping.selected_id):
            raise UnsupportedInputError(f"ordinary equity requires an explicit matching {section} role")
        row = _selected_config(config, section, "EquityCurve" if prefix == "Equity" else prefix, name)
        common = {"CurveId", "Currency", "CurveDescription"}
        optional = {"DayCounter"}
        if prefix == "Equity":
            required = {"ForecastingCurve", "Type", "SpotQuote", "Quotes"}
            _fields(row, common | required, optional | {"Calendar"})
            _text_fields(row, common | optional | (required - {"Quotes"}) | {"Calendar"})
            quotes = row.find("Quotes")
            _fields(quotes, {"Quote"})
            _text_fields(quotes, {"Quote"})
        else:
            required = {"Dimension", "Expiries"}
            _fields(row, common | required, optional | {"Strikes"})
            _text_fields(row, common | required | optional | {"Strikes"})


def _dated(identifier, currency, asof, dates, curve, provenance):
    if curve.referenceDate() != ql.Date.from_date(asof) or curve.discount(curve.referenceDate()) != 1.0:
        raise UnsupportedInputError("ordinary equity curve reference date differs from the run")
    return DatedCurve(
        curve_id=identifier, currency=currency, day_count=_clock(curve),
        knots=((asof, 1.0), *((day, float(curve.discount(ql.Date.from_date(day)))) for day in dates)),
        provenance=provenance,
    )


def _prepare(entrypoint: Path, trade_ids: tuple[str, ...] | None) -> EquityOrdinaryReports:
    first = bind_source_file(entrypoint, "ordinary equity entrypoint")
    root = ET.fromstring(first.contents)
    setup_node = root.find("./Setup")
    if root.tag != "ORE" or setup_node is None:
        raise UnsupportedInputError("ordinary equity requires ORE Setup")
    setup = _parameters(setup_node, "Setup")
    unsupported = {"dividendDataFile", "referenceDataFile", "referenceDataOverride",
                   "currencyConfiguration", "calendarAdjustment", "iborFallbackConfig",
                   "fixingCutOffDate", "fixingCutoff", "useMarketDataFixings"}
    if any(setup.get(name) for name in unsupported):
        raise UnsupportedInputError("ordinary equity source contains unrepresented market overrides")
    if setup.get("implyTodaysFixings", "N").casefold() not in {"n", "false", "0"}:
        raise UnsupportedInputError("ordinary equity does not imply today's fixings")
    request = read_request(
        entrypoint, analytic_scope=frozenset({"npv"}), trade_ids=(),
        allow_empty_portfolio=True, allow_external_pricing_engines=True,
    )
    files = MappingProxyType({
        "entrypoint": first,
        **{name: bind_source_file(path, name) for name, path in sorted(request.source_files.items())},
    })
    if "pricingEnginesFile" not in files:
        raise UnsupportedInputError("ordinary equity requires an explicit pricing engines file")
    _validate_engine(ET.fromstring(files["pricingEnginesFile"].contents))

    asof, base = request.context.asof, request.context.base_currency
    trades = _options(ET.fromstring(files["portfolioFile"].contents), asof, trade_ids)
    role = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    # Native TodayMarket may bind the requested pricing role through its explicit
    # default Configuration and per-object section selectors.
    config = ET.fromstring(files["curveConfigFile"].contents)
    if config.tag != "CurveConfiguration":
        raise UnsupportedInputError("ordinary equity requires ORE CurveConfiguration")
    groups = defaultdict(list)
    for trade in trades:
        contract = trade.contract
        groups[contract.currency, contract.underlying_id].append(trade)
    specs = {}
    pay_ids = {}
    for key, rows in groups.items():
        currency, _ = key
        contract = rows[0].contract
        _quoted_config(config, role, contract)
        spec = resolve_equity_source_quotes(contract, asof=asof, market=role, config=config)
        if _day_counter(spec.vol_clock).name() != ql.Actual365Fixed().name():
            raise UnsupportedInputError("ordinary equity pricing requires an Actual/365 fixed ATM vol")
        pay = role.objects["DiscountingCurves"].values.get(currency, "").split("/")
        if (len(pay) != 3 or pay[:2] != ["Yield", currency] or not pay[2]
                or pay[2] == spec.forecast_curve):
            raise UnsupportedInputError("ordinary equity requires distinct payment and forecast yield curves")
        forecast = _selected_config(config, "YieldCurves", "YieldCurve", spec.forecast_curve)
        if forecast.findtext("Currency") != currency:
            raise UnsupportedInputError("ordinary equity forecast curve currency differs from the trade")
        pay_ids[currency], specs[key] = pay[2], spec

    provenance = sha256("".join(file.sha256 for file in files.values()).encode()).hexdigest()
    raw = build_equity_risk_curves(
        _CurveSource(entrypoint, request), {base, *pay_ids},
        {spec.forecast_curve for spec in specs.values()},
        equity_quote_ids=set().union(*(spec.quote_ids for spec in specs.values())),
    )

    npv, cashflows = [], []
    q_asof = ql.Date.from_date(asof)
    for (currency, name), rows in groups.items():
        spec = specs[currency, name]
        if any(quote not in raw.raw_quotes or not isfinite(raw.raw_quotes[quote])
               or raw.raw_quotes[quote] <= 0.0 for quote in spec.quote_ids):
            raise UnsupportedInputError("ordinary equity requires positive selected spot, forward and ATM vol quotes")
        expiry_dates = sorted({trade.maturity for trade in rows})
        payment_dates = sorted({*expiry_dates, *(trade.premium_date for trade in rows if trade.premium_date)})
        forecast = raw.source_curves[spec.forecast_curve]
        payment = raw.market.discount_curves[currency]
        dividend = ql.FlatForward(
            q_asof, source_dividend_rate(spec, q_asof, forecast, raw.raw_quotes),
            _day_counter(spec.dividend_clock), ql.Continuous,
        )
        source = EquityLinearSource(
            root=root, files=files, asof=asof, currency=currency, name=name, trades=tuple(rows),
            reports=MappingProxyType({}), analytics=("npv", "cashflow"), threshold=0.0,
            provenance=provenance,
        )
        market = EquityLinearMarket(
            source=source, spot_quote=spec.spot_quote, vol_quote=spec.vol_quote,
            pay_curve=_dated(pay_ids[currency], currency, asof, payment_dates, payment, provenance),
            forecast_curve=_dated(spec.forecast_curve, currency, asof, expiry_dates, forecast, provenance),
            dividend_curve=_dated(f"equity-dividend/{name}", currency, asof, expiry_dates, dividend, provenance),
            spot=raw.raw_quotes[spec.spot_quote], vol=raw.raw_quotes[spec.vol_quote],
        )
        fx = fx_spot_conversion_factor(raw.market.fx_spots_asof, currency, base)
        result = price_exposure_equity_ordinary(
            market, base_currency=base, fx_to_base={currency: fx},
        )
        npv.extend(replace(row, maturity_time=_maturity_time(asof, row.maturity)) for row in result.npv)
        cashflows.extend(result.cashflows)
    return EquityOrdinaryReports(
        tuple(sorted(npv, key=lambda row: row.trade_id)),
        tuple(sorted(cashflows, key=lambda row: row.trade_id)),
    )


def price_market_risk_ordinary_equity_options(
    entrypoint: Path, *, trade_ids: tuple[str, ...] | None = None,
) -> EquityOrdinaryReports:
    """Price the explicit option partition without reading sensitivity inputs.

    Without a partition, every source trade must be an eligible equity option.
    The mixed-book composer owns whole-book status and all report publication.
    """
    try:
        return _prepare(Path(entrypoint), trade_ids)
    except UnsupportedInputError:
        raise
    except (ValueError, KeyError, OSError, RuntimeError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"ordinary equity source is not represented: {exc}") from exc
