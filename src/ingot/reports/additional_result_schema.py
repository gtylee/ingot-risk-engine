"""Reusable typed schemas and product field manifests for NPV addenda."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.reports.schema import name
from ingot.reports.additional_result_values import (
    AdditionalCashflowResult, _format, _format_native_value, _validate_cashflows,
)
from ingot.reports.additional_result_events import (
    AdditionalResultsEventContext, _event_trade_data_digest,
)

_SWAP_TRADE = {
    "startDate": "string",
    "legType[1]": "string", "legType[2]": "string",
    "isPayer[1]": "bool", "isPayer[2]": "bool",
    "notionalCurrency[1]": "string", "notionalCurrency[2]": "string",
    "legNPV[1]": "double", "legNPV[2]": "double",
    "PV01[1]": "double", "PV01[2]": "double", "atmForward": "double",
    "isdaAssetClass": "string", "isdaBaseProduct": "string",
    "isdaSubProduct": "string", "isdaTransaction": "string",
    "amount[1]": "double", "amount[2]": "double",
    "paymentDate[1]": "string", "paymentDate[2]": "string",
    "currentNotional[1]": "double", "currentNotional[2]": "double",
    "rate[1]": "double", "rate[2]": "double",
    "index[1]": "string", "index[2]": "string",
    "spread[1]": "double", "spread[2]": "double",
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
    "notionalCurrency": "string", "cashFlowResults": "vector_cashflows",
}

_FX_ENGINE_MINIMUM = frozenset({"fairForwardRate", "currency[1]", "currency[2]"})

_FX_OPTION_TRADE = {
    "isdaAssetClass": "string", "isdaBaseProduct": "string",
    "isdaSubProduct": "string", "isdaTransaction": "string",
    "boughtCurrency": "string", "boughtAmount": "double",
    "soldCurrency": "string", "soldAmount": "double",
}

_FX_OPTION_ENGINE = {
    "spot": "double", "dividendDiscount": "double", "riskFreeDiscount": "double",
    "forward": "double", "strike": "double", "volatility": "double",
    "timeToExpiry": "double", "discountFactor": "double",
    "cashFlowResults": "vector_cashflows",
}

_PRODUCTS = {
    "Swap": ("DiscountingSwapEngine", _SWAP_TRADE, {}, frozenset({
        "startDate", "isdaAssetClass", "isdaBaseProduct",
        "isdaSubProduct", "isdaTransaction",
        "legType[1]", "legType[2]", "isPayer[1]", "isPayer[2]",
        "notionalCurrency[1]", "notionalCurrency[2]", "legNPV[1]", "legNPV[2]",
        "amount[1]", "amount[2]", "paymentDate[1]", "paymentDate[2]",
        "currentNotional[1]", "currentNotional[2]", "rate[1]", "rate[2]",
    }), frozenset()),
    "FxForward": ("DiscountingFxForwardEngine", _FX_TRADE, _FX_ENGINE, frozenset({
        "isdaAssetClass", "isdaBaseProduct", "isdaSubProduct", "isdaTransaction",
        "soldCurrency", "boughtCurrency", "soldAmount", "boughtAmount",
        "valueDate", "payDate", "settlement",
    }), _FX_ENGINE_MINIMUM),
    "FxOption": ("AnalyticEuropeanEngine", _FX_OPTION_TRADE, _FX_OPTION_ENGINE, frozenset({
        "isdaAssetClass", "isdaBaseProduct", "isdaSubProduct", "isdaTransaction",
        "boughtCurrency", "boughtAmount", "soldCurrency", "soldAmount",
    }), frozenset(_FX_OPTION_ENGINE)),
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
    event_context: AdditionalResultsEventContext | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", name(self.trade_id, "additional-results trade id"))
        if self.product not in _PRODUCTS:
            raise ValueError(f"unsupported additional-results product {self.product!r}")
        expected_engine = _PRODUCTS[self.product][0]
        if self.engine != expected_engine:
            raise ValueError(f"unsupported {self.product} additional-results engine {self.engine!r}")
        if not isinstance(self.trade_data, Mapping) or not isinstance(self.instrument_results, Mapping):
            raise ValueError("additional results require trade and instrument mappings")
        if self.event_context is not None and not isinstance(self.event_context, AdditionalResultsEventContext):
            raise ValueError("event_context must be an AdditionalResultsEventContext")
        trade = dict(self.trade_data)
        instrument = dict(self.instrument_results)
        _, trade_keys, instrument_keys, required_trade, required_instrument = _PRODUCTS[self.product]
        unknown_trade = set(trade) - set(trade_keys)
        unknown_instrument = set(instrument) - set(instrument_keys)
        if unknown_trade or unknown_instrument:
            raise ValueError(f"unsupported additional result key(s): {sorted(unknown_trade | unknown_instrument)}")
        required_instrument_keys = required_instrument
        if self.product == "FxOption" and not instrument:
            # QuantLib's expired option setup returns zero NPV and no engine map.
            required_instrument_keys = frozenset()
        missing = (required_trade - set(trade)) | (required_instrument_keys - set(instrument))
        if missing:
            raise ValueError(f"missing required additional result key(s): {sorted(missing)}")
        if self.product == "Swap" and trade["notionalCurrency[1]"] != trade["notionalCurrency[2]"]:
            raise ValueError("cross-currency swap additional results are unsupported")
        if self.product == "Swap":
            legs = (trade["legType[1]"], trade["legType[2]"])
            if sorted(legs) != ["Fixed", "Floating"]:
                raise ValueError("only one fixed and one floating swap leg are supported")
            floating = legs.index("Floating") + 1
            fixed = legs.index("Fixed") + 1
            required_swap = {f"index[{floating}]", f"spread[{floating}]",
                             f"PV01[{fixed}]", "atmForward"}
            absent = required_swap - set(trade)
            if absent:
                raise ValueError(f"missing required additional result key(s): {sorted(absent)}")
            if {f"index[{fixed}]", f"spread[{fixed}]"} & set(trade):
                raise ValueError("fixed swap leg cannot carry floating index results")
        if self.product == "FxForward":
            if trade["settlement"] not in {"Physical", "Cash"}:
                raise ValueError("unsupported FX forward settlement")
            if trade["settlement"] == "Cash":
                if "fixingDate" not in trade:
                    raise ValueError("cash FX forward additional results require a fixing date")
                if not trade["fixingDate"] <= trade["valueDate"] <= trade["payDate"]:
                    raise ValueError("cash FX forward dates do not match settlement")
        expected_taxonomy = {
            "Swap": ("Interest Rate", "IR Swap"),
            "FxForward": ("Foreign Exchange", "NDF" if trade.get("settlement") == "Cash" else "Forward"),
            "FxOption": ("Foreign Exchange", "Vanilla Option"),
        }[self.product]
        if (trade["isdaAssetClass"], trade["isdaBaseProduct"]) != expected_taxonomy:
            raise ValueError("additional-results ISDA taxonomy does not match the product")
        for key in required_trade:
            if (key not in {"isdaSubProduct", "isdaTransaction"}
                    and trade_keys[key] == "string" and isinstance(trade[key], str)
                    and not trade[key].strip()):
                raise ValueError(f"required additional result {key} must not be empty")
        for key in required_instrument:
            if instrument_keys[key] == "string" and isinstance(instrument[key], str) and not instrument[key].strip():
                raise ValueError(f"required additional result {key} must not be empty")
        if "instMultiplier" in instrument:
            raise ValueError("instMultiplier is generated by the report writer")
        for key, value in trade.items():
            _format(value, trade_keys[key], 6, key)
        for key, value in instrument.items():
            if instrument_keys[key] == "vector_cashflows":
                instrument[key] = _validate_cashflows(value)
            else:
                _format(value, instrument_keys[key], 6, key)
        if self.product == "FxForward":
            keys = set(instrument)
            required_live_keys = set(_FX_ENGINE) - {"applicableDiscountFactor"}
            if keys != _FX_ENGINE_MINIMUM and keys not in (
                    required_live_keys, set(_FX_ENGINE)):
                raise ValueError("FX forward engine results must be complete for live or same-day settlement")
            if keys == _FX_ENGINE_MINIMUM:
                context = self._validated_event_context(trade, "settled")
                if (context.event_date != trade["payDate"]
                        or context.valuation_date != trade["payDate"]
                        or trade["valueDate"] > context.valuation_date):
                    raise ValueError("reduced FX forward results require the source pay date on the valuation date")
            else:
                cashflows = instrument["cashFlowResults"]
                expected_currencies = ({trade["soldCurrency"]} if trade["settlement"] == "Cash" else
                                       {trade["soldCurrency"], trade["boughtCurrency"]})
                if (len(cashflows) != 2
                        or {flow.currency for flow in cashflows} != expected_currencies
                        or any(flow.pay_date != trade["payDate"] for flow in cashflows)):
                    raise ValueError("FX cashFlowResults currencies must match the pay-date settlement")
        if self.product == "FxOption":
            if instrument:
                cashflows = instrument["cashFlowResults"]
                if len(cashflows) != 1 or cashflows[0].currency != "":
                    raise ValueError("live FX option CashFlowResults must match the native unit expected-flow record")
            else:
                context = self._validated_event_context(trade, "expired")
                if context.event_date > context.valuation_date:
                    raise ValueError("an FX option without engine results must have expired by valuation date")
        _format(self.multiplier, "double", 6, "instMultiplier")
        object.__setattr__(self, "trade_data", MappingProxyType(trade))
        object.__setattr__(self, "instrument_results", MappingProxyType(instrument))

    def _validated_event_context(
        self,
        trade_data: Mapping[str, object],
        event_status: str,
    ) -> AdditionalResultsEventContext:
        context = self.event_context
        if not isinstance(context, AdditionalResultsEventContext):
            raise ValueError("reduced FX engine results require a source-bound event context")
        if context.trade_id != self.trade_id or context.product != self.product:
            raise ValueError("reduced FX engine results are bound to a different source trade")
        if context.event_status != event_status:
            raise ValueError("reduced FX engine results have the wrong source event status")
        expected_digest = _event_trade_data_digest(
            self.trade_id, self.product, trade_data, context.event_date, context.valuation_date,
            context.source_sha256,
        )
        if context.trade_data_sha256 != expected_digest:
            raise ValueError("reduced FX engine results do not match the bound source trade data")
        return context

@dataclass(frozen=True, slots=True)
class NativeAdditionalResult:
    """A source-typed result value accepted by the pinned report writer.

    This describes a value already computed by an upstream pricing engine; it
    does not assign product meaning or calculate that value.
    """

    result_type: str
    value: object
    preserve_empty_vector: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.result_type, str):
            raise ValueError("native additional-results type must be a string")
        if self.result_type not in {
            "int", "size", "double", "string", "date", "bool",
            "vector_double", "vector_date", "vector_string", "vector_cashflows",
        }:
            raise ValueError(f"unsupported native additional-results type {self.result_type!r}")
        if type(self.preserve_empty_vector) is not bool:
            raise ValueError("preserve_empty_vector must be boolean")
        if self.result_type.startswith("vector_"):
            if not isinstance(self.value, (tuple, list)):
                raise ValueError(f"{self.result_type} must be a sequence")
            if self.preserve_empty_vector and self.result_type != "vector_double":
                raise ValueError("only an explicitly preserved vector_double may be empty")
            if self.preserve_empty_vector and self.value:
                raise ValueError("preserve_empty_vector applies only to an empty vector")
            if not self.value and not self.preserve_empty_vector:
                raise ValueError(f"{self.result_type} must be a nonempty sequence")
            object.__setattr__(self, "value", tuple(self.value))
        elif self.preserve_empty_vector:
            raise ValueError("preserve_empty_vector requires vector_double")
        _format_native_value(self.value, self.result_type, 6, "additional result")

@dataclass(frozen=True, slots=True)
class NativeAdditionalResultSet:
    """Typed source maps for one native main or additional instrument."""

    trade_id: str
    trade_data: Mapping[str, NativeAdditionalResult]
    instrument_results: Mapping[str, NativeAdditionalResult]
    multiplier: float = 1.0
    coupon_results: Mapping[str, NativeAdditionalResult] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", name(self.trade_id, "additional-results trade id"))
        for field in ("trade_data", "instrument_results", "coupon_results"):
            source = getattr(self, field)
            if not isinstance(source, Mapping):
                raise ValueError(f"{field} must be a mapping")
            copied = dict(source)
            for key, value in copied.items():
                name(key, "additional-results field")
                if not isinstance(value, NativeAdditionalResult):
                    raise ValueError(f"{field}[{key!r}] must be a NativeAdditionalResult")
            if field == "instrument_results" and "instMultiplier" in copied:
                raise ValueError("instMultiplier is generated by the report writer")
            object.__setattr__(self, field, MappingProxyType(copied))
        if not (self.trade_data or self.instrument_results or self.coupon_results):
            raise ValueError("additional result set must contain at least one result")
        _format(self.multiplier, "double", 6, "instMultiplier")
