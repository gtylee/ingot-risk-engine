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
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_cashflow import OreCashflowReportRow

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
    cashflow_rows: tuple[OreCashflowReportRow, ...]

    def __post_init__(self) -> None:
        vals = (self.option_pv, self.premium_pv, self.npv, self.forward,
                self.strike, self.std_dev, self.annuity, self.underlying_npv)
        if any(not math.isfinite(float(value)) for value in vals):
            raise ExposureEuropeanSwaptionError("priced swaption contains a nonfinite result")
        object.__setattr__(self, "additional_results", MappingProxyType(dict(self.additional_results)))
        if any(not isinstance(row, OreCashflowReportRow) for row in self.cashflow_rows):
            raise ExposureEuropeanSwaptionError("swaption cashflows must use the shared typed ORE row")
        object.__setattr__(self, "cashflow_rows", tuple(self.cashflow_rows))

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
