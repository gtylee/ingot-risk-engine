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
from ingot.reports.additional_results import (
    NativeAdditionalResult,
    NativeAdditionalResultSet,
    render_native_additional_results,
)
from ingot.reports.ore_csv import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time


class ExposureEuropeanSwaptionError(ValueError):
    """The pinned Exposure European swaption slice cannot be represented."""


_PINNED_SHA256 = {
    "oreXml": "32b42ea8f6b9ac8cdb3be6aa83132f55912f9d975dd91c89561b178227787ad4",
    "portfolioFile": "fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66",
    "marketConfigFile": "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433",
    "fixingDataFile": "3278d52f4fc1d8befe98273c20bc5b89f2f5684b593cf96b95ea47f6cd11b9f7",
    "pricingEnginesFile": "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d",
    "curveConfigFile": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
    "conventionsFile": "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef",
    "marketDataFile": "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa",
}
_SUPPORTED_EUROPEAN_IDS = (
    "EuropeanSwaptionCash",
    "EuropeanSwaptionPhysical",
    "EuropeanSwaptionCashPremium",
    "EuropeanSwaptionPhysicalPremium",
    "Swaption",
)


@dataclass(frozen=True, slots=True)
class EuropeanSwaptionContract:
    trade_id: str
    counterparty: str
    netting_set: str
    position_sign: float
    currency: str
    notional: float
    exercise_date: date
    settlement: str
    settlement_method: str
    fixed_start: date
    fixed_end: date
    fixed_tenor: str
    fixed_calendar: str
    fixed_convention: str
    fixed_payment_convention: str
    fixed_rule: str
    fixed_rate: float
    fixed_day_counter: str
    float_start: date
    float_end: date
    float_tenor: str
    float_calendar: str
    float_convention: str
    float_payment_convention: str
    float_rule: str
    float_index: str
    float_day_counter: str
    float_spread: float
    floating_payer: bool
    fixed_payer: bool
    premium_amount: float
    premium_currency: str
    premium_pay_date: date | None


@dataclass(frozen=True, slots=True)
class EuropeanSwaptionPrice:
    trade_id: str
    option_pv: float
    premium_pv: float
    npv: float
    currency: str
    maturity: date
    forward: float
    strike: float
    std_dev: float
    annuity: float
    underlying_npv: float
    additional_results: Mapping[str, float]
    cashflow_rows: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        vals = (self.option_pv, self.premium_pv, self.npv, self.forward,
                self.strike, self.std_dev, self.annuity, self.underlying_npv)
        if any(not math.isfinite(float(value)) for value in vals):
            raise ExposureEuropeanSwaptionError("priced swaption contains a nonfinite result")
        object.__setattr__(self, "additional_results", MappingProxyType(dict(self.additional_results)))
        object.__setattr__(self, "cashflow_rows", tuple(MappingProxyType(dict(x)) for x in self.cashflow_rows))


@dataclass(frozen=True, slots=True)
class ExposureEuropeanSwaptionReport:
    asof: date
    prices: tuple[EuropeanSwaptionPrice, ...]
    unsupported_trade_ids: tuple[str, ...]
    blocked_analytics: tuple[tuple[str, str], ...]
    source_sha256: Mapping[str, str]
    pricing_configuration: str
    discount_curve_reference: str
    projection_curve_reference: str
    volatility_curve_reference: str
    volatility_quote_count: int
    quote_key_sha256: str
    npv_csv: str
    cashflows_csv: str
    additional_results_csv: str
    scope: str = (
        "deterministic European swaption subset only; five of thirteen portfolio "
        "trades; no stochastic exposure, XVA, or native ORE report parity claimed"
    )

    def __post_init__(self) -> None:
        prices = tuple(self.prices)
        if tuple(row.trade_id for row in prices) != _SUPPORTED_EUROPEAN_IDS:
            raise ExposureEuropeanSwaptionError("report must preserve the five pinned European trade ids")
        object.__setattr__(self, "prices", prices)
        object.__setattr__(self, "source_sha256", MappingProxyType(dict(self.source_sha256)))
        if (self.pricing_configuration != "xois_eur"
                or self.discount_curve_reference != "Yield/EUR/EUR1D"
                or self.projection_curve_reference != "Yield/EUR/EUR3M"
                or self.volatility_curve_reference != "SwaptionVolatility/EUR/EUR_SW_N"
                or self.volatility_quote_count != 154
                or len(self.quote_key_sha256) != 64):
            raise ExposureEuropeanSwaptionError("source curve and volatility binding is incomplete")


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


def _calendar(name: str) -> ql.Calendar:
    if name != "TARGET":
        raise ExposureEuropeanSwaptionError(f"unsupported calendar {name!r}")
    return ql.TARGET()


def _business_day_convention(name: str) -> int:
    values = {"Following": ql.Following, "ModifiedFollowing": ql.ModifiedFollowing,
              "Preceding": ql.Preceding, "Unadjusted": ql.Unadjusted}
    try:
        return values[name]
    except KeyError as exc:
        raise ExposureEuropeanSwaptionError(f"unsupported business day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    if name == "ACT/ACT":
        return ql.ActualActual(ql.ActualActual.ISDA)
    if name == "A360":
        return ql.Actual360()
    raise ExposureEuropeanSwaptionError(f"unsupported day counter {name!r}")


def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _py_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _schedule(start: date, end: date, tenor: str, calendar: str,
              convention: str, rule: str) -> ql.Schedule:
    if rule != "Forward":
        raise ExposureEuropeanSwaptionError("only source Forward schedules are supported")
    try:
        return ql.Schedule(
            _ql_date(start), _ql_date(end), ql.Period(tenor), _calendar(calendar),
            _business_day_convention(convention), _business_day_convention(convention),
            ql.DateGeneration.Forward, False,
        )
    except RuntimeError as exc:
        raise ExposureEuropeanSwaptionError("cannot compile source swap schedule") from exc


def _source_swap_length(start: ql.Date, end: ql.Date) -> tuple[float, ql.Period]:
    if end <= start:
        raise ExposureEuropeanSwaptionError("swaption volatility tenor must be positive")
    # QuantLib 1.44 SwaptionVolatilityStructure::swapLength(Date, Date):
    # nearest whole month from actual date difference / 365.25.
    months = math.floor((end - start) / 365.25 * 12.0 + 0.5)
    months = max(months, 1)
    return months / 12.0, ql.Period(months, ql.Months)


def _price_contract(
    contract: EuropeanSwaptionContract,
    *,
    asof: date,
    discount: ql.YieldTermStructureHandle,
    projection: ql.YieldTermStructureHandle,
    volatility: ql.SwaptionVolatilityMatrix,
) -> EuropeanSwaptionPrice:
    fixed_schedule = _schedule(contract.fixed_start, contract.fixed_end, contract.fixed_tenor,
                               contract.fixed_calendar, contract.fixed_convention, contract.fixed_rule)
    float_schedule = _schedule(contract.float_start, contract.float_end, contract.float_tenor,
                               contract.float_calendar, contract.float_convention, contract.float_rule)
    fixed_day_count = _day_counter(contract.fixed_day_counter)
    float_day_count = _day_counter(contract.float_day_counter)
    fixed_leg = ql.FixedRateLeg(
        fixed_schedule, fixed_day_count, [contract.notional], [contract.fixed_rate],
        _business_day_convention(contract.fixed_payment_convention),
    )
    index = ql.Euribor(ql.Period(contract.float_tenor), projection)
    floating_leg = ql.IborLeg(
        [contract.notional], float_schedule, index, float_day_count,
        _business_day_convention(contract.float_payment_convention),
        [], [1.0], [contract.float_spread],
        withIndexedCoupons=False,
    )
    fixed_sign = -1.0 if contract.fixed_payer else 1.0
    float_sign = -1.0 if contract.floating_payer else 1.0
    exercise = _ql_date(contract.exercise_date)
    asof_ql = _ql_date(asof)

    fixed_npv = fixed_bps = 0.0
    floating_npv = floating_bps = 0.0
    fixed_coupons: list[ql.Coupon] = []
    floating_coupons: list[ql.FloatingRateCoupon] = []
    for flow in fixed_leg:
        coupon = ql.as_coupon(flow)
        if flow.date() <= exercise:
            continue
        fixed_coupons.append(coupon)
        discount_factor = float(discount.discount(flow.date()))
        fixed_npv += fixed_sign * float(flow.amount()) * discount_factor
        fixed_bps += fixed_sign * float(coupon.nominal()) * float(coupon.accrualPeriod()) * discount_factor
    for flow in floating_leg:
        coupon = ql.as_floating_rate_coupon(flow)
        if flow.date() <= exercise:
            continue
        floating_coupons.append(coupon)
        discount_factor = float(discount.discount(flow.date()))
        floating_npv += float_sign * float(flow.amount()) * discount_factor
        floating_bps += float_sign * float(coupon.nominal()) * float(coupon.accrualPeriod()) * discount_factor
    if not fixed_coupons or not floating_coupons or abs(fixed_bps) <= 1e-16:
        raise ExposureEuropeanSwaptionError(f"{contract.trade_id} has no priced fixed and floating coupons")

    weighted_fixed_rate = fixed_npv / fixed_bps
    weighted_floating_spread = 0.0 if abs(floating_bps) <= 1e-16 else sum(
        float(coupon.spread()) * float(coupon.nominal()) * float(coupon.accrualPeriod())
        * float(discount.discount(coupon.date())) * float_sign
        for coupon in floating_coupons
    ) / floating_bps
    spread_correction = weighted_floating_spread * abs(floating_bps / fixed_bps)
    simple_cf_npv = 0.0
    simple_cf_correction = 0.0
    forward = -floating_npv / fixed_bps - spread_correction
    strike = weighted_fixed_rate - spread_correction + simple_cf_correction
    underlying_npv = fixed_npv + floating_npv + simple_cf_npv
    if contract.fixed_payer == contract.floating_payer:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} must have opposite fixed and floating payer flags"
        )
    underlying_is_payer = contract.fixed_payer
    expected_fixed_bps_sign = -1.0 if underlying_is_payer else 1.0
    if fixed_bps * expected_fixed_bps_sign <= 0:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} fixed-leg sign does not match its source swap direction"
        )
    first_accrual_start = min(c.accrualStartDate() for c in fixed_coupons)
    last_accrual_end = max(c.accrualEndDate() for c in floating_coupons)
    swap_length, swap_period = _source_swap_length(first_accrual_start, last_accrual_end)
    variance = float(volatility.blackVariance(exercise, swap_period, strike))
    time_to_expiry = float(volatility.timeFromReference(exercise))
    if variance < 0.0 or not math.isfinite(variance) or time_to_expiry <= 0:
        raise ExposureEuropeanSwaptionError(f"invalid variance or time for {contract.trade_id}")
    std_dev = math.sqrt(variance)
    option_type = ql.Option.Call if underlying_is_payer else ql.Option.Put
    if contract.settlement == "Physical":
        annuity = abs(fixed_bps)
    else:
        if 1.0 + forward <= 0:
            raise ExposureEuropeanSwaptionError("par-yield cash annuity requires 1 + forward > 0")
        par_rate = ql.InterestRate(forward, fixed_day_count, ql.Compounded, ql.Annual)
        par_annuity = sum(
            abs(float(c.nominal())) * float(c.accrualPeriod())
            * float(par_rate.discountFactor(min(first_accrual_start, c.date()), c.date()))
            for c in fixed_coupons
        )
        annuity = par_annuity * float(discount.discount(first_accrual_start))
    unsigned_option_pv = float(ql.bachelierBlackFormula(option_type, strike, forward, std_dev, annuity))
    option_pv = contract.position_sign * unsigned_option_pv
    premium_pv = 0.0
    if contract.premium_pay_date is not None and contract.premium_pay_date >= asof:
        premium_pv = (-contract.position_sign * contract.premium_amount
                      * float(discount.discount(_ql_date(contract.premium_pay_date))))
    npv = option_pv + premium_pv
    if contract.settlement == "Physical":
        maturity = max(_py_date(fixed_leg[-1].date()), _py_date(floating_leg[-1].date()))
    else:
        maturity = max(contract.exercise_date, contract.premium_pay_date or contract.exercise_date)

    # The pinned ORE source reports derivatives of its Bachelier price.  These
    # closed forms match its forward delta and normal-vol vega fields.
    d = 0.0 if std_dev == 0 else (forward - strike) / std_dev
    cdf_d = 0.5 * math.erfc(-d / math.sqrt(2.0))
    pdf_d = math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
    delta = annuity * (cdf_d if option_type == ql.Option.Call else cdf_d - 1.0)
    vega = math.sqrt(time_to_expiry) * annuity * pdf_d
    implied_vol = 0.0 if time_to_expiry <= 0 else std_dev / math.sqrt(time_to_expiry)
    instrument_results = {
        "spreadCorrection": spread_correction,
        "simpleCashflowCorrection": simple_cf_correction,
        "strike": strike,
        "atmForward": forward,
        "underlyingNPV": underlying_npv,
        "annuity": annuity,
        "timeToExpiry": time_to_expiry,
        "impliedVolatility": implied_vol,
        "swapLength": swap_length,
        "stdDev": std_dev,
        "delta": delta,
        "vega": vega,
        "fixedNpv": fixed_npv,
        "fixedBps": fixed_bps,
        "weightedFixedRate": weighted_fixed_rate,
        "floatingNpv": floating_npv,
        "floatingBps": floating_bps,
        "weightedFloatingSpread": weighted_floating_spread,
        "simpleCfNpv": simple_cf_npv,
        "underlyingNpv": underlying_npv,
    }
    premium_pv = float(premium_pv)
    rows = _cashflow_rows(contract, asof_ql, discount, fixed_leg, floating_leg)
    return EuropeanSwaptionPrice(
        contract.trade_id, option_pv, premium_pv, npv, contract.currency, maturity,
        forward, strike, std_dev, annuity, underlying_npv,
        instrument_results, rows,
    )


def _cashflow_rows(
    contract: EuropeanSwaptionContract,
    asof: ql.Date,
    discount: ql.YieldTermStructureHandle,
    fixed_leg: ql.Leg,
    floating_leg: ql.Leg,
) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    multiplier = contract.position_sign
    for leg_no, leg, payer, floating in (
        (0, floating_leg, contract.floating_payer, True),
        (1, fixed_leg, contract.fixed_payer, False),
    ):
        for flow_no, flow in enumerate(leg, start=1):
            if flow.hasOccurred(asof):
                continue
            if floating:
                coupon = ql.as_floating_rate_coupon(flow)
                fixing_date = coupon.fixingDate()
                fixing_value = float(coupon.rate())
                flow_type = "InterestProjected" if fixing_date > asof else "Interest"
            else:
                coupon = ql.as_coupon(flow)
                fixing_date = None
                fixing_value = None
                flow_type = "Interest"
            payer_sign = -1.0 if payer else 1.0
            amount = payer_sign * multiplier * float(flow.amount())
            df = 0.0 if flow.date() < asof else float(discount.discount(flow.date()))
            amount_currency = contract.currency
            row = {
                "#TradeId": contract.trade_id,
                "Type": "Swaption",
                "CashflowNo": flow_no,
                "LegNo": leg_no,
                "PayDate": _py_date(flow.date()).isoformat(),
                "FlowType": flow_type,
                "Amount": amount,
                "Currency": amount_currency,
                "Coupon": float(coupon.rate()),
                "Accrual": float(coupon.accrualPeriod()),
                "AccrualStartDate": _py_date(coupon.accrualStartDate()).isoformat(),
                "AccrualEndDate": _py_date(coupon.accrualEndDate()).isoformat(),
                "AccruedAmount": 0.0,
                "fixingDate": _py_date(fixing_date).isoformat() if fixing_date is not None else NA,
                "fixingValue": fixing_value if fixing_value is not None else NA,
                "Notional": float(coupon.nominal()) * multiplier,
                "DiscountFactor": df,
                "PresentValue": amount * df,
                "FXRate(Local-Base)": 1.0,
                "PresentValue(Base)": amount * df,
                "BaseCurrency": "EUR",
                "FloorStrike": NA,
                "CapStrike": NA,
                "FloorVolatility": NA,
                "CapVolatility": NA,
                "EffectiveFloorVolatility": NA,
                "EffectiveCapVolatility": NA,
            }
            rows.append(row)
    if contract.premium_pay_date is not None and contract.premium_amount:
        pay_date = _ql_date(contract.premium_pay_date)
        amount = -contract.position_sign * contract.premium_amount
        df = 0.0 if pay_date < asof else float(discount.discount(pay_date))
        pv = amount * df
        rows.append({
            "#TradeId": contract.trade_id,
            "Type": "Swaption",
            "CashflowNo": 1,
            "LegNo": 2,
            "PayDate": contract.premium_pay_date.isoformat(),
            "FlowType": "Premium",
            "Amount": amount,
            "Currency": contract.premium_currency,
            "Coupon": NA,
            "Accrual": NA,
            "AccrualStartDate": NA,
            "AccrualEndDate": NA,
            "AccruedAmount": NA,
            "fixingDate": NA,
            "fixingValue": NA,
            "Notional": NA,
            "DiscountFactor": df,
            "PresentValue": pv,
            "FXRate(Local-Base)": 1.0,
            "PresentValue(Base)": pv,
            "BaseCurrency": "EUR",
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    return tuple(rows)


def _result_sets(
    contracts: tuple[EuropeanSwaptionContract, ...],
    prices: tuple[EuropeanSwaptionPrice, ...],
    *,
    asof: date,
) -> tuple[NativeAdditionalResultSet, ...]:
    by_id = {price.trade_id: price for price in prices}
    result_sets = []
    for contract in contracts:
        price = by_id[contract.trade_id]
        floating_schedule = _schedule(contract.float_start, contract.float_end, contract.float_tenor,
                                      contract.float_calendar, contract.float_convention, contract.float_rule)
        fixed_schedule = _schedule(contract.fixed_start, contract.fixed_end, contract.fixed_tenor,
                                   contract.fixed_calendar, contract.fixed_convention, contract.fixed_rule)
        # The first future source coupon is the first coupon whose accrual end
        # exceeds the ORE evaluation date (Swaption::additionalData()).
        first_float = None
        for i in range(len(floating_schedule) - 1):
            accrual_start, accrual_end = floating_schedule[i], floating_schedule[i + 1]
            payment = _business_day_convention(contract.float_payment_convention)
            pay_date = _calendar(contract.float_calendar).adjust(accrual_end, payment)
            if _py_date(accrual_end) > asof:
                first_float = (accrual_start, accrual_end, pay_date)
                break
        first_fixed = None
        for i in range(len(fixed_schedule) - 1):
            accrual_start, accrual_end = fixed_schedule[i], fixed_schedule[i + 1]
            payment = _business_day_convention(contract.fixed_payment_convention)
            pay_date = _calendar(contract.fixed_calendar).adjust(accrual_end, payment)
            if _py_date(accrual_end) > asof:
                first_fixed = (accrual_start, accrual_end, pay_date)
                break
        if first_float is None or first_fixed is None:
            raise ExposureEuropeanSwaptionError(f"cannot find first additional-data coupon for {contract.trade_id}")
        # The actual coupon rates and amount are computed by the same schedule
        # and index projection path in _price_contract; this function fills
        # those source fields from the corresponding first cashflow row.
        rows = price.cashflow_rows
        float_row = next(row for row in rows if row["LegNo"] == 0)
        fixed_row = next(row for row in rows if row["LegNo"] == 1)
        # Swaption::additionalData uses unsigned Coupon::amount() and rate().
        float_amount = abs(float(float_row["Amount"]))
        fixed_amount = abs(float(fixed_row["Amount"]))
        trade_data = {
            "PricingConfigProductType": NativeAdditionalResult(
                "vector_string", ("EuropeanSwaption", "EuropeanSwaption_NonStandard"),
            ),
            "PricingConfigModel": NativeAdditionalResult("string", "BlackBachelier"),
            "PricingConfigEngine": NativeAdditionalResult("string", "BlackBachelierSwaptionEngine"),
            "isdaAssetClass": NativeAdditionalResult("string", "Interest Rate"),
            "isdaBaseProduct": NativeAdditionalResult("string", "Option"),
            "isdaSubProduct": NativeAdditionalResult("string", "Swaption"),
            "isdaTransaction": NativeAdditionalResult("string", ""),
            "legType[1]": NativeAdditionalResult("string", "Floating"),
            "isPayer[1]": NativeAdditionalResult("bool", contract.floating_payer),
            "notionalCurrency[1]": NativeAdditionalResult("string", contract.currency),
            "amount[1]": NativeAdditionalResult("double", float_amount),
            "paymentDate[1]": NativeAdditionalResult("string", _py_date(first_float[2]).isoformat()),
            "currentNotional[1]": NativeAdditionalResult("double", contract.notional),
            "rate[1]": NativeAdditionalResult("double", float(float_row["Coupon"])),
            "index[1]": NativeAdditionalResult("string", "Euribor3M Actual/360"),
            "spread[1]": NativeAdditionalResult("double", contract.float_spread),
            "originalNotional[1]": NativeAdditionalResult("double", contract.notional),
            "legType[2]": NativeAdditionalResult("string", "Fixed"),
            "isPayer[2]": NativeAdditionalResult("bool", contract.fixed_payer),
            "notionalCurrency[2]": NativeAdditionalResult("string", contract.currency),
            "amount[2]": NativeAdditionalResult("double", fixed_amount),
            "paymentDate[2]": NativeAdditionalResult("string", _py_date(first_fixed[2]).isoformat()),
            "currentNotional[2]": NativeAdditionalResult("double", contract.notional),
            "rate[2]": NativeAdditionalResult("double", contract.fixed_rate),
            "originalNotional[2]": NativeAdditionalResult("double", contract.notional),
        }
        instrument = {key: NativeAdditionalResult("double", float(value))
                      for key, value in price.additional_results.items()}
        result_sets.append(NativeAdditionalResultSet(contract.trade_id, trade_data, instrument))
    return tuple(result_sets)


def _render_npv(
    contracts: tuple[EuropeanSwaptionContract, ...],
    prices: tuple[EuropeanSwaptionPrice, ...],
    *,
    asof: date,
) -> str:
    by_id = {price.trade_id: price for price in prices}
    rows: list[tuple[object, ...]] = []
    for contract in contracts:
        value = by_id[contract.trade_id]
        rows.append((
            contract.trade_id,
            "Swaption",
            value.maturity.isoformat(),
            f"{_maturity_time(asof, value.maturity):.6f}",
            f"{value.npv:.6f}",
            "EUR",
            f"{value.npv:.6f}",
            "EUR",
            f"{contract.notional:.2f}",
            "EUR",
            f"{contract.notional:.2f}",
            contract.netting_set,
            contract.counterparty,
        ))
    return _render_csv(NPV_COLUMNS, rows)


def _render_flows(prices: tuple[EuropeanSwaptionPrice, ...]) -> str:
    rows: list[tuple[object, ...]] = []
    for price in prices:
        for item in price.cashflow_rows:
            rows.append(tuple(
                (item[column] if item[column] == NA else f"{float(item[column]):.15g}")
                if column in {"Amount", "Coupon", "Accrual", "AccruedAmount", "Notional",
                              "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
                              "PresentValue(Base)"}
                else item[column]
                for column in FLOW_COLUMNS
            ))
    return _render_csv(FLOW_COLUMNS, rows)


def _render_csv(columns: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    """Write a native CSV header verbatim (including its existing # marker)."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()


def _analytic_scope(root: ET.Element) -> tuple[tuple[str, str], ...]:
    analytics = root.findall("./Analytics/Analytic")
    active: dict[str, dict[str, str]] = {}
    for node in analytics:
        kind = node.get("type", "").strip()
        fields: dict[str, str] = {}
        for p in node.findall("./Parameter"):
            name = p.get("name", "").strip()
            if not name or name in fields:
                raise ExposureEuropeanSwaptionError("duplicate or empty analytic parameter")
            fields[name] = (p.text or "").strip()
        if fields.get("active", "N").upper() == "Y":
            if not kind or kind in active:
                raise ExposureEuropeanSwaptionError("active analytics must have unique types")
            active[kind] = fields
    expected = {"npv", "cashflow", "curves", "calibration", "simulation", "xva"}
    if set(active) != expected:
        raise ExposureEuropeanSwaptionError("pinned active analytic set differs")
    npv = active["npv"]
    if (npv.get("baseCurrency") != "EUR" or npv.get("additionalResults") != "Y"
            or npv.get("additionalResultsReportPrecision") != "12"
            or npv.get("outputFileName") != "npv.csv"
            or active["cashflow"].get("outputFileName") != "flows.csv"):
        raise ExposureEuropeanSwaptionError("pinned NPV/cashflow report request differs")
    return (
        ("curves", "The selected curves report also requests calibration-helper rows; only EUR pricing curves are built here."),
        ("calibration", "Swaption model calibration is not implemented in this deterministic market-volatility report."),
        ("simulation", "Scenario generation and exposure valuation are not implemented in this European subset."),
        ("xva", "Portfolio-wide netting, collateral, credit and XVA analytics are not implemented."),
    )


def _build_exposure_european_swaption_report(ore_xml: Path) -> ExposureEuropeanSwaptionReport:
    """Price the pinned raw European subset and return subset CSVs plus provenance.

    The return values are deliberately named subset reports, not replacements
    for the active whole-portfolio ``npv.csv`` and ``flows.csv`` files.
    """
    ore_xml = Path(ore_xml).resolve()
    root, paths = _read_setup_paths(ore_xml)
    source_sha256 = _check_source_identities(paths)
    # Reuse the independently checked source market builders and resolved
    # pricing role; no curve name is treated as evidence without this closure.
    market = assemble_exposure_market(ore_xml)
    if market.asof != date(2016, 2, 5):
        raise ExposureEuropeanSwaptionError("only the pinned 2016-02-05 Exposure valuation date is supported")
    role = market.roles.get("pricing")
    if role is None or role.selector.selected_configuration != "xois_eur":
        raise ExposureEuropeanSwaptionError("the original xois_eur pricing configuration is required")
    discount_id = role.selector.objects["DiscountingCurves"].values.get("EUR")
    projection_id = role.selector.objects["IndexForwardingCurves"].values.get("EUR-EURIBOR-3M")
    if (discount_id != "Yield/EUR/EUR1D"
            or projection_id != "Yield/EUR/EUR3M"):
        raise ExposureEuropeanSwaptionError("resolved EUR discount or EUR3M projection source differs")
    try:
        discount_curve = role.discount_curves["EUR"]
        projection_curve = role.index_curves["EUR-EURIBOR-3M"]
    except KeyError as exc:
        raise ExposureEuropeanSwaptionError("source-built EUR1D and EUR3M curves are required") from exc
    asof = market.asof
    q_asof = _ql_date(asof)
    discount = ql.YieldTermStructureHandle(discount_curve)
    projection = ql.YieldTermStructureHandle(projection_curve)
    if discount.referenceDate() != q_asof or projection.referenceDate() != q_asof:
        raise ExposureEuropeanSwaptionError("source curve reference dates must equal ORE asof")
    mapping = role.selector.objects["SwaptionVolatilities"].values
    vol_ref = mapping.get("EUR")
    if vol_ref != "SwaptionVolatility/EUR/EUR_SW_N":
        raise ExposureEuropeanSwaptionError("pricing role does not select EUR_SW_N")
    volatility, quote_key_sha256, quote_count = _surface(
        paths["curveConfigFile"], paths["marketDataFile"], asof, "EUR_SW_N",
    )
    if quote_count != 14 * 11:
        raise ExposureEuropeanSwaptionError("the configured 14 by 11 ATM normal quote grid is incomplete")
    contracts, unsupported = _contracts(paths["portfolioFile"], asof)
    settings = ql.Settings.instance()
    original_evaluation_date = settings.evaluationDate
    settings.evaluationDate = q_asof
    try:
        prices = tuple(_price_contract(
            contract,
            asof=asof,
            discount=discount,
            projection=projection,
            volatility=volatility,
        ) for contract in contracts)
    except (RuntimeError, TypeError, StopIteration) as exc:
        raise ExposureEuropeanSwaptionError("QuantLib could not price the supported source swaption subset") from exc
    finally:
        settings.evaluationDate = original_evaluation_date
    return ExposureEuropeanSwaptionReport(
        asof=asof,
        prices=prices,
        unsupported_trade_ids=unsupported,
        blocked_analytics=_analytic_scope(root),
        source_sha256=source_sha256,
        pricing_configuration=role.selector.selected_configuration,
        discount_curve_reference=discount_id,
        projection_curve_reference=projection_id,
        volatility_curve_reference=vol_ref,
        volatility_quote_count=quote_count,
        quote_key_sha256=quote_key_sha256,
        npv_csv=_render_npv(contracts, prices, asof=asof),
        cashflows_csv=_render_flows(prices),
        additional_results_csv=render_native_additional_results(
            _result_sets(contracts, prices, asof=asof), precision=12,
        ),
    )


def build_exposure_european_swaption_report(ore_xml: Path) -> ExposureEuropeanSwaptionReport:
    """Build the pinned report under ORE's source QuantLib coupon convention.

    QuantLib exposes the Ibor coupon convention as process-global state. ORE's
    pinned source uses the legacy at-par convention; hold that setting across
    source market construction and pricing, and restore both it and the caller's
    evaluation date even if report construction fails.
    """
    settings = ql.Settings.instance()
    original_evaluation_date = settings.evaluationDate
    original_at_par_mode = bool(ql.IborCoupon.usingAtParCoupons())
    try:
        ql.IborCoupon.createAtParCoupons()
        return _build_exposure_european_swaption_report(ore_xml)
    finally:
        settings.evaluationDate = original_evaluation_date
        if original_at_par_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


__all__ = [
    "EuropeanSwaptionContract",
    "EuropeanSwaptionPrice",
    "ExposureEuropeanSwaptionError",
    "ExposureEuropeanSwaptionReport",
    "build_exposure_european_swaption_report",
]
