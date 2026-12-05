"""Bounded ORE-format additional NPV result rows from computed values.

This is a serializer, not an additional-results calculation or CLI adapter.
The supported key set is deliberately narrower than native ORE's any map.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.reports.schema import csv_report, name


ADDITIONAL_RESULTS_FILENAME = "additional_results.csv"
ADDITIONAL_RESULTS_COLUMNS = ("TradeId", "ResultId", "ResultType", "ResultValue")

# Native source: Swap::additionalData() and FxForward::build(), together with
# DiscountingFxForwardEngine::calculate(). The first map is trade data; the
# second is instrument output. Key spelling and one-based leg numbering matter.
_SWAP_TRADE = {
    "startDate": "string",
    "legType[1]": "string", "legType[2]": "string",
    "isPayer[1]": "bool", "isPayer[2]": "bool",
    "notionalCurrency[1]": "string", "notionalCurrency[2]": "string",
    "legNPV[1]": "double", "legNPV[2]": "double",
    "PV01[1]": "double", "PV01[2]": "double", "atmForward": "double",
    "isdaAssetClass": "string", "isdaBaseProduct": "string",
    "isdaSubProduct": "string", "isdaTransaction": "string",
}
_FX_TRADE = {
    "soldCurrency": "string", "boughtCurrency": "string",
    "soldAmount": "double", "boughtAmount": "double",
    "valueDate": "date", "payDate": "date", "settlement": "string",
    "fixingDate": "date", "adjustedValueDate": "date",
    "isdaAssetClass": "string", "isdaBaseProduct": "string",
    "isdaSubProduct": "string", "isdaTransaction": "string",
}
_FX_ENGINE = {
    "fairForwardRate": "double", "currency[1]": "string", "currency[2]": "string",
    "fxSpot": "double", "discountFactor[1]": "double", "discountFactor[2]": "double",
    "legNPV[1]": "double", "legNPV[2]": "double",
    "applicableDiscountFactor": "double", "currentNotional": "double",
    "notionalCurrency": "string",
}
_PRODUCTS = {
    "Swap": ("DiscountingSwapEngine", _SWAP_TRADE, {}, frozenset({
        "legType[1]", "legType[2]", "isPayer[1]", "isPayer[2]",
        "notionalCurrency[1]", "notionalCurrency[2]", "legNPV[1]", "legNPV[2]",
    }), frozenset()),
    "FxForward": ("DiscountingFxForwardEngine", _FX_TRADE, _FX_ENGINE, frozenset({
        "soldCurrency", "boughtCurrency", "soldAmount", "boughtAmount",
        "valueDate", "payDate", "settlement",
    }), frozenset({
        "fairForwardRate", "currency[1]", "currency[2]", "fxSpot",
        "discountFactor[1]", "discountFactor[2]", "legNPV[1]", "legNPV[2]",
        "currentNotional", "notionalCurrency",
    })),
}


@dataclass(frozen=True, slots=True)
class AdditionalTradeResults:
    """Already computed, source-separated results for one priced trade."""

    trade_id: str
    product: str
    engine: str
    trade_data: Mapping[str, object]
    instrument_results: Mapping[str, object]
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", name(self.trade_id, "additional-results trade id"))
        if self.product not in _PRODUCTS:
            raise ValueError(f"unsupported additional-results product {self.product!r}")
        expected_engine = _PRODUCTS[self.product][0]
        if self.engine != expected_engine:
            raise ValueError(f"unsupported {self.product} additional-results engine {self.engine!r}")
        if not isinstance(self.trade_data, Mapping) or not isinstance(self.instrument_results, Mapping):
            raise ValueError("additional results require trade and instrument mappings")
        trade = dict(self.trade_data)
        instrument = dict(self.instrument_results)
        _, trade_keys, instrument_keys, required_trade, required_instrument = _PRODUCTS[self.product]
        unknown_trade = set(trade) - set(trade_keys)
        unknown_instrument = set(instrument) - set(instrument_keys)
        if unknown_trade or unknown_instrument:
            raise ValueError(f"unsupported additional result key(s): {sorted(unknown_trade | unknown_instrument)}")
        missing = (required_trade - set(trade)) | (required_instrument - set(instrument))
        if missing:
            raise ValueError(f"missing required additional result key(s): {sorted(missing)}")
        if self.product == "Swap" and trade["notionalCurrency[1]"] != trade["notionalCurrency[2]"]:
            raise ValueError("cross-currency swap additional results are unsupported")
        if self.product == "FxForward" and trade["settlement"] != "Physical":
            raise ValueError("only physical FX forward additional results are supported")
        for key in required_trade:
            if trade_keys[key] == "string" and isinstance(trade[key], str) and not trade[key].strip():
                raise ValueError(f"required additional result {key} must not be empty")
        for key in required_instrument:
            if instrument_keys[key] == "string" and isinstance(instrument[key], str) and not instrument[key].strip():
                raise ValueError(f"required additional result {key} must not be empty")
        if "instMultiplier" in instrument:
            raise ValueError("instMultiplier is generated by the report writer")
        for key, value in trade.items():
            _format(value, trade_keys[key], 6, key)
        for key, value in instrument.items():
            _format(value, instrument_keys[key], 6, key)
        _format(self.multiplier, "double", 6, "instMultiplier")
        object.__setattr__(self, "trade_data", MappingProxyType(trade))
        object.__setattr__(self, "instrument_results", MappingProxyType(instrument))


def _format(value: object, kind: str, precision: int, key: str) -> str:
    if kind == "double":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{key} must be a finite double")
        return format(float(value), f".{precision}f")
    if kind == "bool":
        if type(value) is not bool:
            raise ValueError(f"{key} must be boolean")
        return "true" if value else "false"
    if kind == "date":
        if isinstance(value, datetime) or not isinstance(value, date):
            raise ValueError(f"{key} must be a date")
        return value.isoformat()
    if kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        return value
    raise ValueError(f"unsupported additional result type {kind!r}")


def render_additional_results(trades: Sequence[AdditionalTradeResults], *, precision: int = 6) -> str:
    """Render sorted trade data followed by sorted instrument results per trade.

    Native ORE adds ``instMultiplier`` to a non-empty instrument result map.
    Nested additional instruments and floating-coupon results are not accepted
    through this bounded input contract.
    """
    if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 15:
        raise ValueError("additionalResultsReportPrecision must be an integer from 0 to 15")
    items = tuple(trades)
    if not items or any(not isinstance(item, AdditionalTradeResults) for item in items):
        raise ValueError("additional results require computed AdditionalTradeResults rows")
    ids = [item.trade_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate additional-results trade id")
    rows: list[tuple[str, ...]] = []
    for item in sorted(items, key=lambda x: x.trade_id):
        _, trade_types, instrument_types, _, _ = _PRODUCTS[item.product]
        for key in sorted(item.trade_data):
            rows.append((item.trade_id, key, trade_types[key],
                         _format(item.trade_data[key], trade_types[key], precision, key)))
        instrument = dict(item.instrument_results)
        if instrument:
            instrument["instMultiplier"] = item.multiplier
        for key in sorted(instrument):
            kind = "double" if key == "instMultiplier" else instrument_types[key]
            rows.append((item.trade_id, key, kind, _format(instrument[key], kind, precision, key)))
    return csv_report(ADDITIONAL_RESULTS_COLUMNS, rows)
