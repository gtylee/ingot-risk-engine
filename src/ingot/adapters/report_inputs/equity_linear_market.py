"""Resolve independent source roles and raw equity quotes to typed curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
import re
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_market_selection import resolve_market_roles, resolve_pricing_configuration
from ingot.adapters.ore_xml import _single_text
from ingot.adapters.report_inputs.equity_linear_source import EquityLinearSource, _fields, _text_fields
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import _selected_config
from ingot.errors import UnsupportedInputError
from ingot.market.equity_option import EquitySpotQuote
from ingot.market.native_inputs import DatedCurve

_CLOCK = ql.Actual365Fixed()


@dataclass(frozen=True, slots=True)
class EquityLinearMarket:
    source: EquityLinearSource
    spot_quote: str
    vol_quote: str
    pay_curve: DatedCurve
    forecast_curve: DatedCurve
    dividend_curve: DatedCurve
    spot: float
    vol: float

    def spot_at(self, value: float) -> EquitySpotQuote:
        info = self.source
        return EquitySpotQuote(self.spot_quote, info.name, info.currency, info.asof, value)


def _mapping(roles, section: str, key: str, *, required_roles: tuple[str, ...]) -> str:
    references = []
    for name in required_roles:
        role = roles.get(name)
        if not role or role.requested_configuration != role.selected_configuration:
            raise UnsupportedInputError(f"equity requires explicit {name} market configuration")
        mapping = role.objects[section]
        if mapping.source_ids.get(key) != mapping.selected_id or not mapping.values.get(key):
            raise UnsupportedInputError(f"equity requires an explicit {name} {section}/{key} binding")
        references.append(mapping.values[key])
    if len(set(references)) != 1:
        raise UnsupportedInputError(f"equity market role mismatch for {section}/{key}")
    return references[0]


def _curve_id(reference: str, prefix: str, currency: str) -> str:
    components = reference.split("/")
    if len(components) != 3 or components[:2] != [prefix, currency] or not components[2]:
        raise UnsupportedInputError(f"equity source reference {reference!r} differs from configured role")
    return components[2]


def _tenors(raw: str | None, asof: date, description: str) -> tuple[tuple[str, date], ...]:
    labels = tuple(text.strip() for text in (raw or "").split(","))
    if any(not re.fullmatch(r"[0-9]+[DWMY]", label) for label in labels):
        raise UnsupportedInputError(f"{description} requires explicit unique tenors")
    today = ql.Date.from_date(asof)
    try:
        periods = tuple(ql.Period(label) for label in labels)
        pairs = tuple((str(period), (today + period).to_date()) for period in periods)
    except RuntimeError as exc:
        raise UnsupportedInputError(f"unsupported {description} tenor") from exc
    dates = (asof, *(day for _, day in pairs))
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise UnsupportedInputError(f"{description} dates must strictly increase after asof")
    return pairs


def _index_namespace(name: str) -> bool:
    # Pinned parseIborIndex first requires CCY-INDEX[-TERM]. All default
    # currencies use three ASCII letters and this route rejects custom
    # currency configurations. Reserve the whole syntax rather than infer
    # non-index status from a partial Python registry or absent mappings.
    parts = name.split("-")
    return len(parts) in {2, 3} and re.fullmatch(r"[A-Za-z]{3}", parts[0]) is not None


def read_equity_linear_market(source: EquityLinearSource, *, dynamics: bool = False) -> EquityLinearMarket:
    files = source.files
    name, currency, asof = source.name, source.currency, source.asof
    roles = resolve_market_roles(source.root, files["marketConfigFile"].path)
    role_names = ("pricing", "sensitivity") if "sensitivity" in files else ("pricing",)
    if "simulation" in roles and "sensitivity" in files:
        role_names += ("simulation",)
    if dynamics:
        role_names += ("simulation", "eqcalibration")
    state_roles = dynamics or "sensitivity" in files
    state_scope = "equity XVA" if dynamics else "equity sensitivity"
    role = roles["pricing"]
    config = ET.fromstring(files["curveConfigFile"].contents)
    if config.tag != "CurveConfiguration":
        raise UnsupportedInputError("equity market requires ORE CurveConfiguration")
    equity_id = _curve_id(_mapping(roles, "EquityCurves", name, required_roles=role_names),
                          "Equity", currency)
    vol_id = _curve_id(_mapping(roles, "EquityVolatilities", name, required_roles=role_names),
                       "EquityVolatility", currency)
    # Native scenario dividend lookup goes through MarketImpl::yieldCurve,
    # so the simulated equity name itself must not enter the index namespace.
    if state_roles and _index_namespace(name):
        raise UnsupportedInputError(
            f"{state_scope} underlying {name!r} is in the ORE index namespace")
    # Native scenario construction queries the equity configuration by the
    # simulated name, not its selected physical ID; a miss silently changes carry.
    if state_roles and equity_id != name:
        raise UnsupportedInputError(
            f"{state_scope} requires the equity configuration ID to equal its underlying "
            f"name ({equity_id!r} != {name!r})")
    # Native Today's Market uses the vol configuration ID as the underlying
    # equity lookup key. Besides option pricing this affects active vol report
    # axes even on forward-only sensitivity runs.
    if vol_id != name and (state_roles or
                           any(trade.trade_type == "EquityOption" for trade in source.trades)):
        raise UnsupportedInputError(
            f"equity option pricing or sensitivity requires the volatility configuration ID "
            f"to equal its underlying name ({vol_id!r} != {name!r})")
    eq = _selected_config(config, "EquityCurves", "EquityCurve", equity_id)
    vol = _selected_config(config, "EquityVolatilities", "EquityVolatility", vol_id)
    _fields(eq, {"CurveId", "Currency", "Calendar", "ForecastingCurve", "Type",
                 "SpotQuote", "Quotes", "DayCounter", "Extrapolation"},
            {"CurveDescription", "DividendInterpolation"})
    _fields(vol, {"CurveId", "Currency", "Calendar", "Dimension", "Expiries", "DayCounter"},
            {"CurveDescription"})
    _text_fields(eq, {"CurveId", "Currency", "Calendar", "ForecastingCurve", "Type",
                      "SpotQuote", "DayCounter", "Extrapolation"})
    _text_fields(vol, {"CurveId", "Currency", "Calendar", "Dimension", "Expiries", "DayCounter"})
    if (eq.findtext("Currency") != currency or vol.findtext("Currency") != currency
            or eq.findtext("Type") != "DividendYield" or vol.findtext("Dimension") != "ATM"
            or any(node.findtext("Calendar") != "NullCalendar" or node.findtext("DayCounter") != "A365"
                   for node in (eq, vol))
            or eq.findtext("Extrapolation") != "true"):
        raise UnsupportedInputError("equity market requires flat A365 dividend yield and ATM lognormal vol")
    quotes = eq.find("Quotes")
    _fields(quotes, {"Quote"})
    _text_fields(quotes, {"Quote"})
    interpolation = eq.find("DividendInterpolation")
    if interpolation is not None:
        _fields(interpolation, {"InterpolationVariable", "InterpolationMethod"})
        if (interpolation.findtext("InterpolationVariable"),
                interpolation.findtext("InterpolationMethod")) != ("Zero", "Linear"):
            raise UnsupportedInputError("unsupported dividend interpolation")
    expiry = _tenors(vol.findtext("Expiries"), asof, "equity source volatility")
    if len(expiry) != 1 or vol.findtext("Expiries") != expiry[0][0]:
        raise UnsupportedInputError("equity source must contain one flat ATM volatility quote")
    spot_id = _single_text(eq, "SpotQuote", "equity spot quote")
    div_id = _single_text(quotes, "Quote", "equity dividend quote")
    div_prefix = f"EQUITY_DIVIDEND/RATE/{equity_id}/{currency}/"
    if spot_id != f"EQUITY/PRICE/{equity_id}/{currency}" or not div_id.startswith(div_prefix):
        raise UnsupportedInputError("equity quote identity does not match selected source")
    div_tenor = div_id.removeprefix(div_prefix)
    div_expiry = _tenors(div_tenor, asof, "equity source dividend")
    if len(div_expiry) != 1 or div_tenor != div_expiry[0][0]:
        raise UnsupportedInputError("equity dividend source requires one quoted tenor")
    vol_key = f"EQUITY_OPTION/RATE_LNVOL/{vol_id}/{currency}/{expiry[0][0]}/ATMF"
    raw, duplicates = read_ore_market_quotes(files["marketDataFile"].path, asof, {spot_id, div_id, vol_key})
    if duplicates or not all(isfinite(value) for value in raw.values()) or min(raw[spot_id], raw[vol_key]) <= 0:
        raise UnsupportedInputError("equity quotes must be unique, finite and positive for spot/vol")

    forecast = _single_text(eq, "ForecastingCurve", "equity forecast role")
    carry = _mapping(roles, "YieldCurves", forecast, required_roles=role_names)
    payment = _mapping(roles, "DiscountingCurves", currency, required_roles=role_names)
    if any(any(key.casefold() == forecast.casefold()
               for key in roles[role_name].objects["IndexForwardingCurves"].values)
           for role_name in role_names):
        raise UnsupportedInputError("equity benchmark has an ambiguous index forwarding alias")
    if state_roles:
        # MarketImpl::yieldCurve tries index parsing even for an unmapped
        # benchmark name; the ordinary equity builder uses the physical ID.
        if _index_namespace(forecast):
            raise UnsupportedInputError(
                "equity sensitivity benchmark is in the ORE index namespace; "
                "use a distinct yield-curve name or run ordinary pricing only")
        selected_roles = tuple(roles[role_name] for role_name in role_names)
        if not any(selected.selected_configuration == "default" for selected in selected_roles):
            selected_roles += (resolve_pricing_configuration(files["marketConfigFile"].path, "default"),)
        # ScenarioSimMarket::getYieldCurve tries IndexCurve mappings by
        # physical spec ID first, including in the native default config.
        if any(carry in selected.objects["IndexForwardingCurves"].values.values()
               for selected in selected_roles):
            raise UnsupportedInputError(f"{state_scope} forecast physical curve is also mapped as an index")
        # The same native lookup walks YieldCurve aliases by physical spec
        # in map order. The scenario market may contain only the benchmark
        # name, so even a currently benign second alias is outside this slice.
        for selected in selected_roles:
            aliases = tuple(key for key, reference in selected.objects["YieldCurves"].values.items()
                            if reference == carry)
            if aliases != (forecast,):
                raise UnsupportedInputError(
                    f"{state_scope} requires one yield alias for the forecast physical curve "
                    f"in configuration {selected.selected_configuration!r}: "
                    f"expected only {forecast!r}, found {sorted(aliases)!r}")
    # The native equity curve specification names a physical forecast curve;
    # the scenario benchmark's named role must resolve to that same curve.
    if (_curve_id(carry, "Yield", currency) != forecast
            or _curve_id(payment, "Yield", currency) == forecast):
        raise UnsupportedInputError("equity requires separate confirmed forecast and payment roles")

    def build(section: str, key: str) -> DatedCurve:
        raw_curve = build_selected_direct_zero_curve(
            asof=asof, market_role=role, object_section=section, market_key=key,
            curve_config_file=files["curveConfigFile"].path, conventions_file=files["conventionsFile"].path,
            market_file=files["marketDataFile"].path,
        )
        expected = {"curveconfig.xml": files["curveConfigFile"].sha256,
                    "conventions.xml": files["conventionsFile"].sha256,
                    files["marketDataFile"].path.name: files["marketDataFile"].sha256}
        if dict(raw_curve.source_sha256) != expected:
            raise UnsupportedInputError("selected equity curve input receipt changed")
        result = raw_curve.result
        if result.curve.dayCounter().name() != _CLOCK.name():
            raise UnsupportedInputError("equity direct-zero curves must use A365 Fixed")
        return DatedCurve(raw_curve.curve_id, currency,
                          ((asof, 1.0), *zip(result.pillar_dates, result.discount_factors, strict=True)),
                          extrapolate=dynamics and result.curve.allowsExtrapolation(),
                          provenance=source.provenance)

    pay = build("DiscountingCurves", currency)
    carry_curve = build("YieldCurves", forecast)
    horizon = max(trade.maturity for trade in source.trades)
    # A one-quote DividendYield source is a flat continuous curve in ORE.
    flat = ql.FlatForward(ql.Date.from_date(asof), raw[div_id], _CLOCK, ql.Continuous, ql.Annual)
    dates = {trade.maturity for trade in source.trades}
    if "simulation" in files:
        sim = ET.fromstring(files["simulation"].contents)
        dates |= {d for _, d in _tenors(sim.findtext("./Market/Equities/DividendTenors"), asof, "dividend simulation")}
    dividend = DatedCurve(f"equity-dividend/{equity_id}", currency,
                          ((asof, 1.0), *((d, flat.discount(ql.Date.from_date(d))) for d in sorted(dates))),
                          provenance=source.provenance)
    if horizon > min(pay.knots[-1][0], carry_curve.knots[-1][0]):
        raise UnsupportedInputError("equity maturity exceeds selected yield-curve horizon")
    return EquityLinearMarket(source, spot_id, vol_key, pay, carry_curve, dividend, raw[spot_id], raw[vol_key])
