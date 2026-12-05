"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
import csv
import io
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import QuantLib as ql
from ingot.market_builders.exposure_assembly import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, ExposureEuropeanSwaptionError, _PINNED_SHA256, _SUPPORTED_EUROPEAN_IDS

def _read_setup_paths(ore_xml: Path) -> tuple[ET.Element, dict[str, Path]]:
    try:
        raw = ore_xml.read_bytes()
        root = ET.fromstring(raw)
    except (OSError, ET.ParseError) as exc:
        raise ExposureEuropeanSwaptionError("cannot read source ORE entrypoint") from exc
    if root.tag != "ORE":
        raise ExposureEuropeanSwaptionError("pinned ORE root is required")
    setup = root.find("Setup")
    if setup is None:
        raise ExposureEuropeanSwaptionError("ORE Setup is missing")
    paths: dict[str, Path] = {}
    for name in _PINNED_SHA256:
        if name == "oreXml":
            paths[name] = ore_xml.resolve()
            continue
        matches = setup.findall(f"./Parameter[@name='{name}']")
        if len(matches) != 1 or not (matches[0].text or "").strip():
            raise ExposureEuropeanSwaptionError(f"ORE Setup {name} is missing")
        paths[name] = (ore_xml.parent / matches[0].text.strip()).resolve()
    return root, paths

def _check_source_identities(paths: Mapping[str, Path]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for key, expected in _PINNED_SHA256.items():
        try:
            digest = sha256(paths[key].read_bytes()).hexdigest()
        except OSError as exc:
            raise ExposureEuropeanSwaptionError(f"pinned source {key} is unavailable") from exc
        if digest != expected:
            raise ExposureEuropeanSwaptionError(f"source {key} differs from the pinned Exposure fixture")
        digests[key] = digest
    return digests

def _text(node: ET.Element, path: str, label: str) -> str:
    value = node.findtext(path)
    if value is None or not value.strip():
        raise ExposureEuropeanSwaptionError(f"missing source field {label}")
    return value.strip()

def _date(node: ET.Element, path: str, label: str) -> date:
    try:
        return date.fromisoformat(_text(node, path, label))
    except ValueError as exc:
        raise ExposureEuropeanSwaptionError(f"invalid source date {label}") from exc

def _number(node: ET.Element, path: str, label: str) -> float:
    try:
        value = float(_text(node, path, label))
    except ValueError as exc:
        raise ExposureEuropeanSwaptionError(f"invalid source number {label}") from exc
    if not math.isfinite(value):
        raise ExposureEuropeanSwaptionError(f"nonfinite source number {label}")
    return value

def _rules(leg: ET.Element, kind: str) -> tuple[date, date, str, str, str, str, str]:
    rules = leg.find("./ScheduleData/Rules")
    if rules is None:
        raise ExposureEuropeanSwaptionError(f"{kind} schedule rules are missing")
    start = _date(rules, "./StartDate", f"{kind} schedule start")
    end = _date(rules, "./EndDate", f"{kind} schedule end")
    tenor = _text(rules, "./Tenor", f"{kind} schedule tenor")
    calendar = _text(rules, "./Calendar", f"{kind} schedule calendar")
    convention = _text(rules, "./Convention", f"{kind} schedule convention")
    payment_convention = _text(leg, "./PaymentConvention", f"{kind} payment convention")
    rule = _text(rules, "./Rule", f"{kind} schedule rule")
    end_of_month = rules.find("./EndOfMonth")
    end_of_month_value = (end_of_month.text or "").strip().lower() if end_of_month is not None else ""
    if (_text(rules, "./TermConvention", f"{kind} terminal convention") != convention
            or rules.findtext("./FirstDate", "").strip()
            or rules.findtext("./LastDate", "").strip()
            or end_of_month_value not in {"", "false", "n"}):
        raise ExposureEuropeanSwaptionError(f"unsupported {kind} schedule boundary convention")
    if end <= start:
        raise ExposureEuropeanSwaptionError(f"{kind} schedule end must follow start")
    return start, end, tenor, calendar, convention, payment_convention, rule

def _parse_trade(node: ET.Element, asof: date) -> EuropeanSwaptionContract:
    trade_id = node.get("id", "").strip()
    option = node.find("./SwaptionData/OptionData")
    envelope = node.find("./Envelope")
    legs = node.findall("./SwaptionData/LegData")
    if not trade_id or option is None or envelope is None or len(legs) != 2:
        raise ExposureEuropeanSwaptionError("incomplete pinned European swaption")
    if (_text(option, "./Style", "option style") != "European"
            or _text(option, "./OptionType", "option type") != "Call"
            or _text(option, "./PayOffAtExpiry", "payoff-at-expiry") != "false"
            or len(option.findall("./ExerciseDates/ExerciseDate")) != 1):
        raise ExposureEuropeanSwaptionError(f"unsupported option terms for {trade_id}")
    exercise_date = _date(option, "./ExerciseDates/ExerciseDate", "exercise date")
    position = _text(option, "./LongShort", "long-short")
    if position not in {"Long", "Short"}:
        raise ExposureEuropeanSwaptionError(f"unsupported option position for {trade_id}")
    settlement = _text(option, "./Settlement", "settlement")
    if settlement not in {"Cash", "Physical"}:
        raise ExposureEuropeanSwaptionError(f"unsupported settlement for {trade_id}")
    method = (option.findtext("./SettlementMethod") or "").strip()
    if not method:
        method = "ParYieldCurve" if settlement == "Cash" else "PhysicalOTC"
    if ((settlement, method) not in {("Cash", "ParYieldCurve"), ("Physical", "PhysicalOTC")}
            or (option.findtext("./NoticePeriod") or "").strip()
            or option.find("./MidCouponExercise") is not None
            or option.find("./SettlementDate") is not None):
        raise ExposureEuropeanSwaptionError(f"unsupported settlement timing for {trade_id}")
    counterparty = _text(envelope, "./CounterParty", "counterparty")
    netting_set = (envelope.findtext("./NettingSetId") or counterparty).strip()
    fixed = [leg for leg in legs if _text(leg, "./LegType", "leg type") == "Fixed"]
    floating = [leg for leg in legs if _text(leg, "./LegType", "leg type") == "Floating"]
    if len(fixed) != 1 or len(floating) != 1:
        raise ExposureEuropeanSwaptionError(f"{trade_id} must have one fixed and one floating leg")
    fixed_leg, float_leg = fixed[0], floating[0]
    currencies = {_text(leg, "./Currency", "leg currency") for leg in legs}
    notionals = [tuple(float((n.text or "").strip()) for n in leg.findall("./Notionals/Notional")) for leg in legs]
    if (currencies != {"EUR"} or any(len(values) != 1 for values in notionals)
            or notionals[0][0] != notionals[1][0] or notionals[0][0] <= 0):
        raise ExposureEuropeanSwaptionError(f"{trade_id} requires equal constant EUR notionals")
    fixed_start, fixed_end, fixed_tenor, fixed_cal, fixed_bdc, fixed_pay_bdc, fixed_rule = _rules(fixed_leg, "fixed")
    float_start, float_end, float_tenor, float_cal, float_bdc, float_pay_bdc, float_rule = _rules(float_leg, "floating")
    if (fixed_start, fixed_end) != (float_start, float_end) or exercise_date > fixed_start:
        raise ExposureEuropeanSwaptionError(f"{trade_id} schedule periods must align with exercise")
    fixed_day_count = _text(fixed_leg, "./DayCounter", "fixed day counter")
    float_day_count = _text(float_leg, "./DayCounter", "floating day counter")
    index = _text(float_leg, "./FloatingLegData/Index", "floating index")
    spread_values = tuple(_number(float_leg, f"./FloatingLegData/Spreads/Spread", "floating spread")
                          for _ in [0])
    fixed_rates = tuple(_number(fixed_leg, "./FixedLegData/Rates/Rate", "fixed rate") for _ in [0])
    if (len(fixed_leg.findall("./FixedLegData/Rates/Rate")) != 1
            or len(float_leg.findall("./FloatingLegData/Spreads/Spread")) != 1
            or len(fixed_leg.findall("./Notionals/Notional")) != 1
            or len(float_leg.findall("./Notionals/Notional")) != 1):
        raise ExposureEuropeanSwaptionError(f"{trade_id} has stepped or changing coupon terms")
    floating_payer = _text(float_leg, "./Payer", "floating payer flag").lower()
    fixed_payer = _text(fixed_leg, "./Payer", "fixed payer flag").lower()
    if floating_payer not in {"true", "false"} or fixed_payer not in {"true", "false"}:
        raise ExposureEuropeanSwaptionError(f"invalid leg payer flag for {trade_id}")
    premium_amounts = option.findall("./PremiumAmount")
    premium_currencies = option.findall("./PremiumCurrency")
    premium_dates = option.findall("./PremiumPayDate")
    if len(premium_amounts) != len(premium_currencies) or len(premium_amounts) != len(premium_dates) or len(premium_amounts) > 1:
        raise ExposureEuropeanSwaptionError(f"unsupported premium structure for {trade_id}")
    if premium_amounts:
        premium_amount = _number(option, "./PremiumAmount", "premium amount")
        premium_currency = _text(option, "./PremiumCurrency", "premium currency")
        premium_pay_date = _date(option, "./PremiumPayDate", "premium pay date")
    else:
        premium_amount, premium_currency, premium_pay_date = 0.0, "EUR", None
    if (premium_amount < 0 or premium_currency != "EUR"
            or (premium_amount == 0 and premium_pay_date is not None)):
        raise ExposureEuropeanSwaptionError(f"unsupported premium amount or currency for {trade_id}")
    if fixed_day_count != "ACT/ACT" or float_day_count != "A360" or index != "EUR-EURIBOR-3M":
        raise ExposureEuropeanSwaptionError(f"unsupported source day counter or index for {trade_id}")
    if fixed_cal != "TARGET" or float_cal != "TARGET" or fixed_rule != "Forward" or float_rule != "Forward":
        raise ExposureEuropeanSwaptionError(f"unsupported source calendar or date generation for {trade_id}")
    # ORE's currency parser maps ACT/ACT to ActualActual(ISDA), see pinned
    # OREData/ored/utilities/parsers.cpp; A360 maps to Actual360.
    return EuropeanSwaptionContract(
        trade_id=trade_id,
        counterparty=counterparty,
        netting_set=netting_set,
        position_sign=1.0 if position == "Long" else -1.0,
        currency="EUR",
        notional=notionals[0][0],
        exercise_date=exercise_date,
        settlement=settlement,
        settlement_method=method,
        fixed_start=fixed_start,
        fixed_end=fixed_end,
        fixed_tenor=fixed_tenor,
        fixed_calendar=fixed_cal,
        fixed_convention=fixed_bdc,
        fixed_payment_convention=fixed_pay_bdc,
        fixed_rule=fixed_rule,
        fixed_rate=fixed_rates[0],
        fixed_day_counter=fixed_day_count,
        float_start=float_start,
        float_end=float_end,
        float_tenor=float_tenor,
        float_calendar=float_cal,
        float_convention=float_bdc,
        float_payment_convention=float_pay_bdc,
        float_rule=float_rule,
        float_index=index,
        float_day_counter=float_day_count,
        float_spread=spread_values[0],
        floating_payer=floating_payer == "true",
        fixed_payer=fixed_payer == "true",
        premium_amount=premium_amount,
        premium_currency=premium_currency,
        premium_pay_date=premium_pay_date,
    )

def _contracts(portfolio_path: Path, asof: date) -> tuple[tuple[EuropeanSwaptionContract, ...], tuple[str, ...]]:
    root = ET.parse(portfolio_path).getroot()
    if root.tag != "Portfolio":
        raise ExposureEuropeanSwaptionError("Portfolio root is required")
    contracts: list[EuropeanSwaptionContract] = []
    excluded: list[str] = []
    all_ids: list[str] = []
    for node in root.findall("./Trade"):
        trade_id = node.get("id", "").strip()
        if not trade_id or trade_id in all_ids:
            raise ExposureEuropeanSwaptionError("portfolio trade ids must be present and unique")
        all_ids.append(trade_id)
        if ((node.findtext("./TradeType") or "").strip() == "Swaption"
                and (node.findtext("./SwaptionData/OptionData/Style") or "").strip() == "European"):
            contracts.append(_parse_trade(node, asof))
        else:
            excluded.append(trade_id)
    if (tuple(contract.trade_id for contract in contracts) != _SUPPORTED_EUROPEAN_IDS
            or len(all_ids) != 13):
        raise ExposureEuropeanSwaptionError("pinned portfolio European trade subset differs")
    return tuple(contracts), tuple(excluded)

def _surface(curve_config: Path, market_data: Path, asof: date,
             selected_curve_id: str) -> tuple[ql.SwaptionVolatilityMatrix, str, int]:
    config = ET.parse(curve_config).getroot()
    matches = [node for node in config.findall("./SwaptionVolatilities/SwaptionVolatility")
               if (node.findtext("./CurveId") or "").strip() == selected_curve_id]
    if len(matches) != 1:
        raise ExposureEuropeanSwaptionError("selected swaption surface configuration is missing or duplicated")
    node = matches[0]
    expected = {
        "Dimension": "ATM", "VolatilityType": "Normal", "Extrapolation": "Flat",
        "DayCounter": "Actual/365 (Fixed)", "Calendar": "TARGET",
        "BusinessDayConvention": "Following",
    }
    for key, value in expected.items():
        if (node.findtext(f"./{key}") or "").strip() != value:
            raise ExposureEuropeanSwaptionError(f"unsupported swaption surface setting {key}")
    option_tenors = tuple(part.strip() for part in _text(node, "./OptionTenors", "option tenors").split(","))
    swap_tenors = tuple(part.strip() for part in _text(node, "./SwapTenors", "swap tenors").split(","))
    if not option_tenors or not swap_tenors or any(not x for x in option_tenors + swap_tenors):
        raise ExposureEuropeanSwaptionError("swaption surface tenors are empty")
    raw_quotes: dict[str, float] = {}
    quote_re = re.compile(r"SWAPTION/RATE_NVOL/EUR/([^/]+)/([^/]+)/ATM")
    try:
        lines = market_data.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ExposureEuropeanSwaptionError("raw normal volatility quotes are unavailable") from exc
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    market_date = asof.strftime("%Y%m%d")
    for line in lines:
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) != 3:
            continue
        match = quote_re.fullmatch(fields[1])
        if match is None:
            continue
        if fields[0] != market_date:
            continue
        quote_id = fields[1]
        if quote_id in raw_quotes:
            raise ExposureEuropeanSwaptionError(f"duplicate selected normal volatility quote {quote_id}")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise ExposureEuropeanSwaptionError(f"invalid selected normal volatility quote {quote_id}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ExposureEuropeanSwaptionError(f"normal volatility must be positive and finite: {quote_id}")
        raw_quotes[quote_id] = value
    points: list[tuple[str, float]] = []
    option_periods = ql.PeriodVector()
    swap_periods = ql.PeriodVector()
    quote_matrix = ql.QuoteHandleVectorVector()
    try:
        for tenor in option_tenors:
            option_periods.push_back(ql.Period(tenor))
        for tenor in swap_tenors:
            swap_periods.push_back(ql.Period(tenor))
        for option_tenor in option_tenors:
            row = ql.QuoteHandleVector()
            for swap_tenor in swap_tenors:
                quote_id = f"SWAPTION/RATE_NVOL/EUR/{option_tenor}/{swap_tenor}/ATM"
                try:
                    value = raw_quotes[quote_id]
                except KeyError as exc:
                    raise ExposureEuropeanSwaptionError(f"configured surface quote is missing: {quote_id}") from exc
                points.append((quote_id, value))
                row.push_back(ql.QuoteHandle(ql.SimpleQuote(value)))
            quote_matrix.push_back(row)
        matrix = ql.SwaptionVolatilityMatrix(
            ql_asof,
            ql.TARGET(),
            ql.Following,
            option_periods,
            swap_periods,
            quote_matrix,
            ql.Actual365Fixed(),
            True,
            ql.Normal,
        )
    except (RuntimeError, TypeError) as exc:
        if isinstance(exc, ExposureEuropeanSwaptionError):
            raise
        raise ExposureEuropeanSwaptionError("cannot compile the configured normal volatility matrix") from exc
    payload = "\n".join(f"{key}={value:.17g}" for key, value in points).encode()
    return matrix, sha256(payload).hexdigest(), len(points)
