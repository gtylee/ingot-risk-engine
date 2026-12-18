"""Source-scoped ORE FX forward term resolution.

This adapter owns FxForwardData settlement semantics. XML portfolio dispatch
passes one source node here and receives a fully resolved immutable contract;
curve construction and product valuation remain in their existing owners.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_trade_validation import UnsupportedTradeTerm, validate_fx_forward
from ingot.domain import FXForward
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _calendar, _period
from ingot.adapters.ore_xml import _date_ore, _single_text


def is_eur_usd_deliverable(trade) -> bool:
    return (isinstance(trade, FXForward) and trade.settlement == "Physical"
            and (trade.bought_currency, trade.sold_currency) == ("EUR", "USD"))


def parse_fx_forward_data(node: ET.Element, *, trade_id: str, counterparty: str,
                          netting_set: str, conventions_file: Path | None = None) -> FXForward:
    """Parse one FX forward; explicit SettlementData/Date wins over Rules."""
    try:
        validate_fx_forward(node)
    except UnsupportedTradeTerm as exc:
        raise UnsupportedInputError(str(exc)) from exc
    value_date = _date_ore(_single_text(node, "./ValueDate", "FX forward value date"),
                           "FX forward value")
    bought_currency = _single_text(node, "./BoughtCurrency", "bought currency").upper()
    sold_currency = _single_text(node, "./SoldCurrency", "sold currency").upper()
    bought_amount = float(_single_text(node, "./BoughtAmount", "bought amount"))
    sold_amount = float(_single_text(node, "./SoldAmount", "sold amount"))
    settlement = (node.findtext("./Settlement") or "Physical").strip().title()
    data = node.find("./SettlementData")
    if data is None:
        if settlement == "Cash":
            raise UnsupportedInputError("cash FX forward requires SettlementData with FXIndex")
        return FXForward(trade_id, counterparty, netting_set, value_date, bought_currency,
                         bought_amount, sold_currency, sold_amount)

    currency_text = (data.findtext("./Currency") or "").strip()
    settlement_currency = currency_text.upper() or sold_currency
    index = (data.findtext("./FXIndex") or "").strip().upper()
    if conventions_file is None:
        if settlement == "Cash":
            raise UnsupportedInputError("cash FX contract resolution requires ORE conventions")
        # Physical SettlementData still controls payment date, so it also needs
        # configured settlement conventions if no explicit date is supplied.
        if data.findtext("./Date"):
            payment_date = _date_ore(data.findtext("./Date"), "FX payment date")
        else:
            raise UnsupportedInputError("FX SettlementData rules require ORE conventions")
        return FXForward(trade_id, counterparty, netting_set, value_date, bought_currency,
                         bought_amount, sold_currency, sold_amount,
                         payment_date=payment_date)

    explicit_date = (data.findtext("./Date") or "").strip()
    if not index and settlement == "Cash":
        # ORE permits cash settlement without an index only when payment is at
        # value date and then uses the current spot. That historical fallback
        # is not represented by the typed path contract.
        raise UnsupportedInputError("cash FX settlement without FXIndex is unsupported")
    if not index and settlement == "Physical" and explicit_date:
        payment_date = _date_ore(explicit_date, "FX payment date")
        return FXForward(trade_id, counterparty, netting_set, value_date, bought_currency,
                         bought_amount, sold_currency, sold_amount,
                         payment_date=payment_date)
    convention = resolve_fx_spot_convention(
        conventions_file, (bought_currency, sold_currency), index_name=index or None)
    fixing_calendar = _calendar(convention.advance_calendar)
    fixing_qdate = ql.Date(value_date.day, value_date.month, value_date.year)
    fixing_qdate = fixing_calendar.adjust(fixing_qdate, ql.Preceding)
    fixing_date = date(fixing_qdate.year(), fixing_qdate.month(), fixing_qdate.dayOfMonth())

    if explicit_date:
        # ORE FxForward::fromXML reads Rules only when Date is absent.
        payment_date = _date_ore(explicit_date, "FX payment date")
    else:
        rules = data.find("./Rules")
        payment_lag_text = (rules.findtext("./PaymentLag") or "").strip() if rules is not None else ""
        payment_calendar_text = (rules.findtext("./PaymentCalendar") or "").strip() if rules is not None else ""
        payment_convention_text = (rules.findtext("./PaymentConvention") or "").strip() if rules is not None else ""
        payment_calendar = (_calendar(payment_calendar_text) if payment_calendar_text
                            else fixing_calendar)
        payment_convention = (_bday(payment_convention_text) if payment_convention_text
                              else _bday(convention.business_day_convention))
        if payment_lag_text:
            if re.fullmatch(r"\d+", payment_lag_text):
                lag = ql.Period(int(payment_lag_text), ql.Days)
            else:
                lag = _period(payment_lag_text)
        else:
            # ORE's default PaymentLag is the FX convention's SpotDays.
            lag = ql.Period(convention.spot_days, ql.Days)
        paid = payment_calendar.advance(
            ql.Date(value_date.day, value_date.month, value_date.year), lag,
            payment_convention, False)
        payment_date = date(paid.year(), paid.month(), paid.dayOfMonth())
    if payment_date < value_date:
        raise UnsupportedInputError("FX payment date before value date is unsupported")
    if settlement == "Cash" and fixing_date > payment_date:
        raise UnsupportedInputError("cash FX fixing date after payment date is unsupported")
    return FXForward(trade_id, counterparty, netting_set, value_date, bought_currency,
                     bought_amount, sold_currency, sold_amount, settlement,
                     settlement_currency if settlement == "Cash" else None,
                     index if settlement == "Cash" else None,
                     fixing_date if settlement == "Cash" else None,
                     payment_date if payment_date != value_date or data.findtext("./Date") else None)
