"""Resolve ORE observation-grid exercise contracts and premiums."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Callable
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms
from ingot.lifecycle.exercise import ExerciseLifecycleTerms, ExerciseSettlement, ExerciseStyle, SettlementMethod
from ingot.products.bermudan_swaption import BermudanUnderlying


@dataclass(frozen=True, slots=True)
class ObservationExerciseContract:
    trade_id: str
    counterparty: str
    netting_set: str
    underlying: BermudanUnderlying
    terms: ExerciseLifecycleTerms
    long: bool
    callable_swap: bool
    premium_date: date | None = None
    signed_premium: float = 0.0


@dataclass(frozen=True, slots=True)
class PhysicalExerciseContract(ObservationExerciseContract):
    """Physical delivery of the residual swap."""


@dataclass(frozen=True, slots=True)
class CashObservationExerciseContract(ObservationExerciseContract):
    """Immediate cash settlement on contractual European/Bermudan exercise."""


@dataclass(frozen=True, slots=True)
class AmericanObservationExerciseContract(ObservationExerciseContract):
    """Two-endpoint native observation policy with dense American pricing interval."""


def _resolve_ore_exercise_trade(
    trade: ET.Element, *, asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    day_counter_resolver: Callable[[str], ql.DayCounter],
    index_resolver: Callable[[str], ql.IborIndex],
    contract_type: type[ObservationExerciseContract],
    allow_historical: bool = False,
) -> ObservationExerciseContract:
    trade_id = trade.get("id", "").strip()
    netting_set = (trade.findtext("./Envelope/NettingSetId") or "").strip()
    cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
    if not trade_id or not netting_set or not cp:
        raise ValueError("exercise trade requires explicit identity, netting set and counterparty")
    kind = trade.findtext("./TradeType")
    if kind not in {"Swaption", "CallableSwap"}:
        raise ValueError("exercise source must be a Swaption or CallableSwap")
    data = trade.find(kind + "Data")
    if data is None or any(child.tag not in {"OptionData", "LegData"} for child in data):
        raise ValueError("exercise data requires only represented OptionData and LegData")
    option = data.find("OptionData")
    if option is None or len(data.findall("OptionData")) != 1:
        raise ValueError("exercise source requires exactly one OptionData")
    for field in ("LongShort", "PremiumAmount", "PremiumCurrency", "PremiumPayDate"):
        if len(option.findall(field)) > 1:
            raise ValueError(f"exercise option repeats {field}")
    terms = resolve_ore_exercise_terms(option, asof=asof, calendar_resolver=calendar_resolver)
    history = terms.historical_exercise
    if history is not None:
        if not allow_historical:
            raise ValueError("recorded exercise is unsupported by this valuation route")
        if (kind != "Swaption" or terms.style != ExerciseStyle.BERMUDAN
                or history.recorded_date > asof or terms.automatic_exercise
                or terms.mid_coupon_exercise):
            raise ValueError("recorded exercise requires a historical whole-coupon Bermudan swaption")
        if contract_type is PhysicalExerciseContract:
            if (terms.settlement is not ExerciseSettlement.PHYSICAL
                    or terms.settlement_method is not SettlementMethod.PHYSICAL_OTC
                    or history.cash_amount is not None):
                raise ValueError("historical physical exercise requires OTC delivery and no cash amount")
        elif contract_type is CashObservationExerciseContract:
            if terms.settlement is not ExerciseSettlement.CASH or history.cash_amount is None:
                raise ValueError("historical cash exercise requires a recorded settlement amount")
            if terms.exercise_fees:
                raise ValueError("historical cash exercise with a separate fee is unsupported")
        else:
            raise ValueError("unsupported recorded exercise contract")
    elif contract_type is AmericanObservationExerciseContract:
        if (kind != "Swaption" or terms.style != ExerciseStyle.AMERICAN or len(terms.notice_dates) != 2
                or terms.notice_period.length or terms.notice_dates != terms.effective_exercise_dates
                or terms.option_payment_dates != terms.notice_dates or terms.exercise_fees):
            raise ValueError("American lane needs future two-endpoint immediate exercise, zero notice and no fees")
        if not (terms.settlement == ExerciseSettlement.PHYSICAL and terms.settlement_method == SettlementMethod.PHYSICAL_OTC
                or terms.settlement == ExerciseSettlement.CASH and terms.settlement_method in {
                    SettlementMethod.PAR_YIELD_CURVE, SettlementMethod.COLLATERALIZED_CASH_PRICE}):
            raise ValueError("unsupported American settlement method")
    elif contract_type is PhysicalExerciseContract:
        if terms.settlement != ExerciseSettlement.PHYSICAL or terms.settlement_method != SettlementMethod.PHYSICAL_OTC:
            raise ValueError("only physical OTC exercise is supported")
        if terms.style not in {ExerciseStyle.EUROPEAN, ExerciseStyle.BERMUDAN}:
            raise ValueError("American/non-European/Bermudan exercise is outside this source slice")
    else:
        if (kind != "Swaption" or terms.style not in {ExerciseStyle.EUROPEAN, ExerciseStyle.BERMUDAN}
                or terms.settlement != ExerciseSettlement.CASH):
            raise ValueError("only cash-settled European/Bermudan swaptions are supported by this source slice")
        if (terms.notice_dates != terms.exercise_dates
                or terms.option_payment_dates != terms.exercise_dates
                or terms.mid_coupon_exercise or terms.exercise_fees):
            raise ValueError("cash delivery requires immediate exercise settlement and no broken coupons or fees")
    if history is None and (terms.automatic_exercise or terms.payoff_at_expiry):
        raise ValueError("automatic or expiry-following exercise is unsupported")
    if history is None and terms.notice_dates[0] <= asof:
        raise ValueError("exercise history is required for notice at or before valuation date")
    long_short = option.findtext("LongShort")
    if long_short not in {"Long", "Short"}:
        raise ValueError("exercise source requires Long or Short position")
    underlying = resolve_fixed_ibor_underlying(
        data, calendar_resolver=calendar_resolver, day_counter_resolver=day_counter_resolver,
        index_resolver=index_resolver, reverse_option_legs_for_long=kind == "CallableSwap")
    if contract_type is AmericanObservationExerciseContract:
        notionals = (*underlying.fixed_notionals, *underlying.floating_notionals)
        rates = underlying.fixed_rates or (underlying.fixed_rate,)
        spreads = underlying.floating_spreads or (0.,)
        gearings = underlying.floating_gearings or (1.,)
        if (len(set(notionals)) != 1 or len(set(rates)) != 1 or len(set(spreads)) != 1
                or any(g != 1. for g in gearings)):
            raise ValueError("American FD lane requires source standard fixed/Ibor legs")
        # ORE can override the pricing product/discount/security spread from
        # the envelope. This slice uses the selected ordinary source engine.
        extras = trade.find("./Envelope/AdditionalFields")
        if extras is not None and len(extras):
            raise ValueError("American envelope pricing overrides are outside this source slice")
    premium = tuple(option.findtext(field) for field in ("PremiumAmount", "PremiumCurrency", "PremiumPayDate"))
    if any(value is not None for value in premium):
        if not all(value is not None and value.strip() for value in premium):
            raise ValueError("premium must supply amount, currency, and payment date")
        amount, currency, payment = premium
        signed = float(amount) * (-1 if long_short == "Long" else 1)
        paydate = date.fromisoformat(payment)
        if not isfinite(signed) or float(amount) < 0 or currency != underlying.currency:
            raise ValueError("exercise premium must be finite nonnegative in underlying currency")
    else:
        paydate, signed = None, 0.0
    if (history is None and terms.settlement == ExerciseSettlement.CASH
            and paydate is not None and paydate > terms.exercise_dates[0]):
        raise ValueError("premium after cash exercise settlement is unsupported")
    return contract_type(trade_id, cp, netting_set, underlying, terms,
                         long_short == "Long", kind == "CallableSwap", paydate, signed)


def resolve_ore_physical_exercise_trade(
    trade: ET.Element, *, asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    day_counter_resolver: Callable[[str], ql.DayCounter],
    index_resolver: Callable[[str], ql.IborIndex],
    allow_historical: bool = False,
) -> PhysicalExerciseContract:
    """Resolve only represented full-physical European/Bermudan source trades."""
    return _resolve_ore_exercise_trade(trade, asof=asof, calendar_resolver=calendar_resolver,
        day_counter_resolver=day_counter_resolver, index_resolver=index_resolver,
        contract_type=PhysicalExerciseContract, allow_historical=allow_historical)


def resolve_ore_cash_exercise_trade(
    trade: ET.Element, *, asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    day_counter_resolver: Callable[[str], ql.DayCounter],
    index_resolver: Callable[[str], ql.IborIndex],
    allow_historical: bool = False,
) -> CashObservationExerciseContract:
    """Resolve represented immediate-cash European/Bermudan exercise terms."""
    return _resolve_ore_exercise_trade(trade, asof=asof, calendar_resolver=calendar_resolver,
        day_counter_resolver=day_counter_resolver, index_resolver=index_resolver,
        contract_type=CashObservationExerciseContract, allow_historical=allow_historical)


def resolve_ore_american_exercise_trade(
    trade: ET.Element, *, asof: date,
    calendar_resolver: Callable[[str], ql.Calendar],
    day_counter_resolver: Callable[[str], ql.DayCounter],
    index_resolver: Callable[[str], ql.IborIndex],
) -> AmericanObservationExerciseContract:
    """Resolve bounded original source American fixed/Ibor swaptions."""
    return _resolve_ore_exercise_trade(trade, asof=asof, calendar_resolver=calendar_resolver,
        day_counter_resolver=day_counter_resolver, index_resolver=index_resolver,
        contract_type=AmericanObservationExerciseContract)
