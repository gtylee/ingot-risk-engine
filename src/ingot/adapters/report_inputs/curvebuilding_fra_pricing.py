"""Source-selected curve adapter for deterministic ORE FRA settlement."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_xml import _date_ore
from ingot.adapters.report_inputs.curvebuilding_portfolio_types import (
    CurveBuildingFraValuation,
    CurveBuildingPortfolioError,
)
from ingot.conventions.indices import make_index, resolve_index
from ingot.products.fra import fra_settlement_amount
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


def _date(value: str, label: str) -> date:
    try:
        return _date_ore(value, label)
    except ValueError as exc:
        raise CurveBuildingPortfolioError(str(exc)) from exc


def fra_fields(trade: ET.Element) -> tuple[date, date, str, str, bool, float, float]:
    data = trade.find("./ForwardRateAgreementData")
    if data is None:
        raise CurveBuildingPortfolioError("ForwardRateAgreementData is missing")
    allowed = {"StartDate", "EndDate", "Currency", "Index", "LongShort", "Strike", "Notional"}
    children = list(data)
    if (any(child.tag not in allowed for child in children)
            or {child.tag for child in children} != allowed or len(children) != len(allowed)):
        raise CurveBuildingPortfolioError("FRA fields are unsupported, missing, or duplicated")
    fields = {child.tag: (child.text or "").strip() for child in children}
    if any(not value for value in fields.values()):
        raise CurveBuildingPortfolioError("FRA contains an empty economic field")
    start, end = _date(fields["StartDate"], "FRA start"), _date(fields["EndDate"], "FRA end")
    currency, index_name = fields["Currency"].upper(), fields["Index"]
    long_short = fields["LongShort"].casefold()
    if long_short not in {"long", "short"}:
        raise CurveBuildingPortfolioError("FRA LongShort must be Long or Short")
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise CurveBuildingPortfolioError("FRA currency must be a three-letter code")
    try:
        strike, notional = float(fields["Strike"]), float(fields["Notional"])
    except ValueError as exc:
        raise CurveBuildingPortfolioError("FRA strike and notional must be numeric") from exc
    if not isfinite(strike) or not isfinite(notional) or notional <= 0 or end <= start:
        raise CurveBuildingPortfolioError("FRA strike, notional, or dates are invalid")
    return start, end, currency, index_name, long_short == "long", strike, notional


def price_fra(
    trade: ET.Element, *, asof: date, base_currency: str, role,
    curves: Mapping[str, ql.YieldTermStructure],
    fixings: Mapping[tuple[str, date], float], fx_rates: Mapping[str, float],
) -> CurveBuildingFraValuation:
    trade_id = (trade.get("id") or "").strip()
    start, end, currency, index_name, is_long, strike, notional = fra_fields(trade)
    try:
        convention = resolve_index(index_name)
    except ValueError as exc:
        raise CurveBuildingPortfolioError(f"unsupported FRA index {index_name!r}: {exc}") from exc
    if convention.currency != currency:
        raise CurveBuildingPortfolioError(
            f"FRA currency {currency} differs from named index currency {convention.currency}"
        )
    index_reference = role.objects["IndexForwardingCurves"].values.get(index_name)
    discount_reference = role.objects["DiscountingCurves"].values.get(currency)
    if not index_reference or not discount_reference:
        raise CurveBuildingPortfolioError(
            f"selected pricing market lacks FRA index or discount mapping for {trade_id}"
        )
    if index_reference not in curves or discount_reference not in curves:
        missing = [ref for ref in (index_reference, discount_reference) if ref not in curves]
        raise CurveBuildingPortfolioError(f"source builder did not resolve FRA curves {missing}")
    ql_start, ql_end = ql.Date.from_date(start), ql.Date.from_date(end)
    index = make_index(index_name, forwarding_curve=curves[index_reference])
    fixing = index.fixingDate(ql_start)
    fixing_date = date(fixing.year(), fixing.month(), fixing.dayOfMonth())
    if fixing_date <= asof:
        if (index_name, fixing_date) not in fixings:
            raise CurveBuildingPortfolioError(
                f"required historical FRA fixing {index_name} on {fixing_date} is missing"
            )
        forward = float(fixings[index_name, fixing_date])
    else:
        forward = float(index.fixing(fixing))
    payment = index.fixingCalendar().adjust(ql_end, index.businessDayConvention())
    accrual_end = date(payment.year(), payment.month(), payment.dayOfMonth())
    accrual = float(index.dayCounter().yearFraction(ql_start, payment))
    if not isfinite(forward) or accrual <= 0:
        raise CurveBuildingPortfolioError(f"FRA fixing or accrual is invalid for {trade_id}")
    try:
        amount = fra_settlement_amount(
            notional, strike, forward, accrual,
            long=is_long, settled_in_advance=True,
        )
        discount = float(curves[discount_reference].discount(payment))
        fx_rate = float(fx_rates[currency])
    except (KeyError, RuntimeError, ValueError) as exc:
        raise CurveBuildingPortfolioError(f"FRA valuation failed for {trade_id}: {exc}") from exc
    local_npv, base_npv = amount * discount, amount * discount * fx_rate
    envelope = trade.find("./Envelope")
    counterparty = (envelope.findtext("./CounterParty") or "").strip() if envelope is not None else ""
    netting_set = (envelope.findtext("./NettingSetId") or "").strip() if envelope is not None else ""
    if not netting_set:
        netting_set = counterparty
    row = OreNpvReportRow(
        trade_id, "ForwardRateAgreement", end, _maturity_time(asof, end),
        local_npv, currency, base_npv, base_currency, notional, currency,
        notional * fx_rate, netting_set, counterparty,
    )
    return CurveBuildingFraValuation(
        trade_id=trade_id, index_name=index_name, fixing_date=fixing_date,
        fixing_value=forward, strike=strike, accrual_start=start,
        accrual_end=accrual_end, accrual_fraction=accrual,
        signed_settlement_amount=amount, discount_factor=discount,
        fx_rate_local_to_base=fx_rate, report_row=row,
    )
