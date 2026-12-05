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
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _business_day_convention, _calendar, _py_date, _schedule
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, EuropeanSwaptionPrice, ExposureEuropeanSwaptionError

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
