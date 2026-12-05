"""Bounded ORE-format additional NPV result rows from computed values.

This is a serializer, not an additional-results calculation or CLI adapter.
The supported key set is deliberately narrower than native ORE's any map.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
import json
from math import isclose, isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market_types import BuiltMarket
from ingot.reports.schema import csv_report, name


ADDITIONAL_RESULTS_FILENAME = "additional_results.csv"
ADDITIONAL_RESULTS_COLUMNS = ("TradeId", "ResultId", "ResultType", "ResultValue")
_MAX_REPORT_PRECISION = 1000
# QuantLib null.hpp defines Null<Real>() as numeric_limits<float>::max(),
# including in the pinned double-Real build. Keep the exact binary32 value.
_QL_NULL_REAL = float.fromhex("0x1.fffffep+127")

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
class AdditionalCashflowResult:
    """The fields printed by native CashFlowResults::operator<<."""

    amount: float
    currency: str
    pay_date: date

    def __post_init__(self) -> None:
        if (isinstance(self.amount, bool) or not isinstance(self.amount, (int, float))
                or not isfinite(self.amount)):
            raise ValueError("cashFlowResults amount must be a finite double")
        if (not isinstance(self.currency, str)
                or (self.currency and (len(self.currency) != 3 or not self.currency.isascii()
                                       or not self.currency.isalpha()
                                       or self.currency != self.currency.upper()))):
            raise ValueError("cashFlowResults currency must be empty or a three-letter code")
        if isinstance(self.pay_date, datetime) or not isinstance(self.pay_date, date):
            raise ValueError("cashFlowResults pay_date must be a date")
        object.__setattr__(self, "amount", float(self.amount))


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
        if self.product == "FxForward" and trade["settlement"] != "Physical":
            raise ValueError("only physical FX forward additional results are supported")
        expected_taxonomy = {
            "Swap": ("Interest Rate", "IR Swap"),
            "FxForward": ("Foreign Exchange", "Forward"),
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
                if (len(cashflows) != 2 or {flow.currency for flow in cashflows} !=
                        {trade["soldCurrency"], trade["boughtCurrency"]}
                        or any(flow.pay_date != trade["payDate"] for flow in cashflows)):
                    raise ValueError("physical FX cashFlowResults must contain both pay-date currencies")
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


def _validate_cashflows(value: object) -> tuple[AdditionalCashflowResult, ...]:
    if (not isinstance(value, (tuple, list)) or not value
            or any(not isinstance(item, AdditionalCashflowResult) for item in value)):
        raise ValueError("cashFlowResults must be a nonempty CashFlowResults vector")
    return tuple(value)


def _event_trade_data_digest(
    trade_id: str,
    product: str,
    trade_data: Mapping[str, object],
    event_date: date,
    valuation_date: date,
    source_sha256: Sequence[tuple[str, str]],
) -> str:
    values: dict[str, object] = {}
    for key, value in trade_data.items():
        if isinstance(value, datetime):
            raise ValueError("event-bound trade data cannot contain datetime values")
        if isinstance(value, date):
            values[key] = {"date": value.isoformat()}
        elif type(value) in (str, bool, int, float):
            values[key] = value
        else:
            raise ValueError(f"event-bound trade data has unsupported value for {key!r}")
    payload = {
        "trade_id": trade_id,
        "product": product,
        "event_date": event_date.isoformat(),
        "valuation_date": valuation_date.isoformat(),
        "source_sha256": sorted(tuple(item) for item in source_sha256),
        "trade_data": values,
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class AdditionalResultsEventContext:
    """Source-bound date facts for a native engine that omits expired results."""

    trade_id: str
    product: str
    event_status: str
    event_date: date
    valuation_date: date
    source_sha256: tuple[tuple[str, str], ...]
    trade_data_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", name(self.trade_id, "event-context trade id"))
        if self.product not in {"FxForward", "FxOption"}:
            raise ValueError("event context is only supported for FX forwards and options")
        expected_status = {"FxForward": "settled", "FxOption": "expired"}[self.product]
        if self.event_status != expected_status:
            raise ValueError(f"{self.product} event context must be marked {expected_status}")
        for field_name in ("event_date", "valuation_date"):
            value = getattr(self, field_name)
            if isinstance(value, datetime) or not isinstance(value, date):
                raise ValueError(f"event-context {field_name} must be a date")
        if not isinstance(self.source_sha256, (tuple, list)):
            raise ValueError("event-context source identities must be a sequence")
        source_items = []
        for item in self.source_sha256:
            if (not isinstance(item, (tuple, list)) or len(item) != 2
                    or not isinstance(item[0], str) or not isinstance(item[1], str)):
                raise ValueError("event-context source identities must be name/SHA-256 pairs")
            source_items.append((item[0], item[1]))
        sources = tuple(sorted(source_items))
        required_sources = {"curveconfig", "conventions", "market", "ore_fx", "portfolio", "pricingengine"}
        if (len(sources) != len(required_sources)
                or {item[0] for item in sources} != required_sources
                or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                       for _, digest in sources)):
            raise ValueError("event context must retain all six source SHA-256 identities")
        if (not isinstance(self.trade_data_sha256, str) or len(self.trade_data_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.trade_data_sha256)):
            raise ValueError("event context trade-data digest must be lowercase SHA-256")
        object.__setattr__(self, "source_sha256", sources)

    @classmethod
    def bind(
        cls,
        *,
        trade_id: str,
        product: str,
        event_status: str,
        event_date: date,
        valuation_date: date,
        source_sha256: Sequence[tuple[str, str]],
        trade_data: Mapping[str, object],
    ) -> AdditionalResultsEventContext:
        if (isinstance(event_date, datetime) or not isinstance(event_date, date)
                or isinstance(valuation_date, datetime) or not isinstance(valuation_date, date)):
            raise ValueError("event-context dates must be date values")
        source_items = tuple(tuple(item) for item in source_sha256)
        return cls(
            trade_id, product, event_status, event_date, valuation_date,
            source_items,
            _event_trade_data_digest(
                trade_id, product, trade_data, event_date, valuation_date, source_items,
            ),
        )


def _format(value: object, kind: str, precision: int, key: str) -> str:
    if kind == "double":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{key} must be a finite double")
        numeric = float(value)
        if numeric == _QL_NULL_REAL:
            # parseBoostAny emits an empty ResultValue for scalar Null<Real>.
            return ""
        return format(numeric, f".{precision}f")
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


def _format_cashflow_result(flow: AdditionalCashflowResult, precision: int, key: str) -> str:
    amount = "?" if flow.amount == _QL_NULL_REAL else _format(flow.amount, "double", precision, key)
    return f"{amount} {flow.currency} @ {flow.pay_date.isoformat()}"


def _format_native_value(value: object, kind: str, precision: int, key: str) -> str:
    """Format one native scalar or vector without coercing its result type."""
    if kind == "int":
        if type(value) is not int or not -(2**31) <= value < 2**31:
            raise ValueError(f"{key} must be a native signed int")
        return str(value)
    if kind == "size":
        # parseBoostAny in the pinned source casts Size to int before writing.
        if type(value) is not int or not 0 <= value < 2**31:
            raise ValueError(f"{key} must be a nonnegative native size in the writer's int range")
        return str(value)
    if kind.startswith("vector_"):
        element_kind = kind.removeprefix("vector_")
        values = value
        if not isinstance(values, tuple):
            raise ValueError(f"{key} must be a validated {kind} sequence")
        output: list[str] = []
        for index, item in enumerate(values):
            field = f"{key}[{index}]"
            if element_kind == "cashflows":
                if not isinstance(item, AdditionalCashflowResult):
                    raise ValueError(f"{field} must be an AdditionalCashflowResult")
                rendered = _format_cashflow_result(item, precision, field)
            else:
                rendered = _format(item, element_kind, precision, field)
                if element_kind == "string" and any(c in rendered for c in ',"\r\n'):
                    raise ValueError(f"{field} contains a delimiter altered by native vector splitting")
            output.append(rendered)
        return ", ".join(output)
    return _format(value, kind, precision, key)


def render_additional_results(trades: Sequence[AdditionalTradeResults], *, precision: int = 6) -> str:
    """Render sorted trade data followed by sorted instrument results per trade.

    Native ORE adds ``instMultiplier`` to a non-empty instrument result map.
    Nested additional instruments and floating-coupon results are not accepted
    through this bounded input contract.
    """
    _validate_precision(precision)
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
            if kind == "vector_cashflows":
                for index, flow in enumerate(instrument[key]):
                    value = _format_cashflow_result(flow, precision, key)
                    rows.append((item.trade_id, f"{key}[{index}]", "cashflows", value))
            else:
                rows.append((item.trade_id, key, kind, _format(instrument[key], kind, precision, key)))
    return csv_report(ADDITIONAL_RESULTS_COLUMNS, rows)


def _validate_precision(precision: int) -> None:
    if (isinstance(precision, bool) or not isinstance(precision, int)
            or not 0 <= precision <= _MAX_REPORT_PRECISION):
        raise ValueError(
            f"additionalResultsReportPrecision must be an integer from 0 to {_MAX_REPORT_PRECISION}"
        )


def render_native_additional_results(
    result_sets: Sequence[NativeAdditionalResultSet], *, precision: int = 6,
) -> str:
    """Serialize native typed result maps into the four-column ORE CSV shape.

    Scalar types and vector expansion follow pinned
    ``ReportWriter::writeAdditionalResultsReport`` and ``parseBoostAny``.
    Matrix, array, currency, map-valued, boolean-vector, and unknown values are
    rejected because this bounded Python serializer does not implement their
    native formatting semantics.
    """
    _validate_precision(precision)
    items = tuple(result_sets)
    if not items or any(not isinstance(item, NativeAdditionalResultSet) for item in items):
        raise ValueError("native additional results require typed NativeAdditionalResultSet values")
    ids = [item.trade_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate additional-results trade id")

    rows: list[tuple[str, ...]] = []
    for item in sorted(items, key=lambda x: x.trade_id):
        sections = (
            ("trade", item.trade_data),
            ("instrument", item.instrument_results),
            ("coupon", item.coupon_results),
        )
        for section, result_map in sections:
            values = dict(result_map)
            if section == "instrument" and values:
                values["instMultiplier"] = NativeAdditionalResult("double", item.multiplier)
            for key in sorted(values):
                value = values[key]
                for index, (result_type, result_value) in enumerate(
                    _native_result_rows(value, key, precision)
                ):
                    result_id = f"{key}[{index}]" if value.result_type.startswith("vector_") else key
                    rows.append((item.trade_id, result_id, result_type, result_value))
    return csv_report(ADDITIONAL_RESULTS_COLUMNS, rows)


def _native_result_rows(
    result: NativeAdditionalResult, key: str, precision: int,
) -> tuple[tuple[str, str], ...]:
    kind = result.result_type
    if kind.startswith("vector_"):
        result_type = kind.removeprefix("vector_")
        values = result.value
        if not values:
            if not result.preserve_empty_vector or kind != "vector_double":
                raise ValueError(f"{key} empty vector is not enabled by its typed contract")
            # The pinned writer turns an empty Any vector into an empty string,
            # then emits the first split item as ResultId key[0] with a blank
            # value. Keep this exceptional behavior explicit and type-bounded.
            return ((result_type, ""),)
        rendered = _format_native_value(values, kind, precision, key)
        tokens = rendered.split(", ")
        if len(tokens) != len(values):
            raise ValueError(f"{key} native vector formatting produced an invalid item count")
        return tuple((result_type, item) for item in tokens)
    return ((kind, _format_native_value(result.value, kind, precision, key)),)


def render_configured_additional_results(
    config: object,
    result_sets: Sequence[AdditionalTradeResults | NativeAdditionalResultSet],
) -> str:
    """Render only when the parsed NPV analytic requests an extra report."""
    from ingot.ore_definitions.npv import NpvReportConfig

    if not isinstance(config, NpvReportConfig):
        raise ValueError("config must be a parsed NpvReportConfig")
    if not config.active:
        raise ValueError("NPV analytic is inactive; no additional-results report is produced")
    if not config.additional_results:
        raise ValueError("NPV analytic did not request additionalResults")
    items = tuple(result_sets)
    if items and all(isinstance(item, AdditionalTradeResults) for item in items):
        return render_additional_results(items, precision=config.additional_results_report_precision)
    if items and all(isinstance(item, NativeAdditionalResultSet) for item in items):
        return render_native_additional_results(items, precision=config.additional_results_report_precision)
    raise ValueError("configured additional results require a nonempty, consistently typed result set")


def populate_fx_forward_additional_results(
    trade: FXForward,
    evaluated: EvaluatedFXForward,
    market: BuiltMarket,
    *,
    multiplier: float = 1.0,
    source_sha256: Sequence[tuple[str, str]] | None = None,
) -> AdditionalTradeResults:
    """Build the supported physical FX-forward rows from existing market data.

    ``evaluated`` must be the value-date result from INGOT's market compiler;
    its discount factors are cross-checked against the supplied ``BuiltMarket``.
    The source-backed output fields follow ``FxForward::build`` and
    ``DiscountingFxForwardEngine::calculate`` in pinned Engine bf423b2bf. This
    adapter supports only the physical, default-pay-currency, no-discount-curve
    override represented by INGOT's ``FXForward`` domain type. If payment is
    on the valuation date, callers must also provide the six validated source
    hashes so the reduced native result map can be bound to that exact event.
    """
    if (not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward)
            or not isinstance(market, BuiltMarket)):
        raise ValueError("FX additional results require FXForward, EvaluatedFXForward, and BuiltMarket inputs")
    pay_date = evaluated.maturity
    if (evaluated.trade_id != trade.trade_id or pay_date is None or pay_date < trade.maturity
            or pay_date < market.asof or evaluated.npv_currency != trade.sold_currency):
        raise ValueError("FX forward evaluation must match a physical trade settling today or later and sold-currency NPV")

    bought, sold = trade.bought_currency, trade.sold_currency
    spot_key = (bought, sold)  # Native builder requests forCcy + domCcy.
    if spot_key not in market.fx_spots_asof:
        raise ValueError(f"FX additional results require direct market spot {bought}/{sold}")
    spot = market.fx_spots_asof[spot_key]
    if isinstance(spot, bool) or not isinstance(spot, (int, float)) or not isfinite(spot) or spot <= 0:
        raise ValueError("FX additional-results spot must be positive and finite")

    def market_fx_to_base(currency: str) -> float:
        """Resolve each currency factor from this market's base and FX quotes."""
        base = market.base_currency
        if currency == base:
            return 1.0
        base_per_currency = (base, currency)
        currency_per_base = (currency, base)
        if base_per_currency in market.fx_spots_asof:
            return 1.0 / market.fx_spots_asof[base_per_currency]
        if currency_per_base in market.fx_spots_asof:
            return market.fx_spots_asof[currency_per_base]
        raise ValueError(
            f"FX additional results require source FX from {currency} to market base {base}"
        )

    expected_bought_fx_to_base = market_fx_to_base(bought)
    expected_sold_fx_to_base = market_fx_to_base(sold)
    if not isclose(evaluated.bought_fx_to_base, expected_bought_fx_to_base,
                   rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(
            f"evaluated {bought} FX-to-base factor does not match market base "
            f"{market.base_currency} and source FX"
        )
    if not isclose(evaluated.sold_fx_to_base, expected_sold_fx_to_base,
                   rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(
            f"evaluated {sold} FX-to-base factor does not match market base "
            f"{market.base_currency} and source FX"
        )
    evaluated_spot = evaluated.bought_fx_to_base / evaluated.sold_fx_to_base
    if not isclose(float(spot), evaluated_spot, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError("FX spot does not match the evaluated currency-to-base factors")

    try:
        bought_curve = market.discount_curves[bought]
        sold_curve = market.discount_curves[sold]
    except KeyError as exc:
        raise ValueError(f"FX additional results require both {bought} and {sold} discount curves") from exc
    try:
        import QuantLib as ql
    except ImportError as exc:
        raise ValueError("FX additional-results population requires QuantLib-Python") from exc
    ql_pay_date = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    ql_asof = ql.Date(market.asof.day, market.asof.month, market.asof.year)
    for currency, curve in ((bought, bought_curve), (sold, sold_curve)):
        if curve.referenceDate().to_date() != market.asof:
            raise ValueError(f"{currency} discount curve reference date does not match the market asof")
    trade_data = {
        "isdaAssetClass": "Foreign Exchange",
        "isdaBaseProduct": "Forward",
        "isdaSubProduct": "",
        "isdaTransaction": "",
        "soldCurrency": sold,
        "boughtCurrency": bought,
        "soldAmount": trade.sold_amount,
        "boughtAmount": trade.bought_amount,
        "valueDate": trade.maturity,
        "payDate": pay_date,
        "settlement": "Physical",
    }
    if pay_date == market.asof:
        # The pinned engine sets these before checking its event date. Under
        # its default QuantLib Settings, a same-day payment has occurred.
        event_context = None
        if source_sha256 is not None:
            event_context = AdditionalResultsEventContext.bind(
                trade_id=trade.trade_id,
                product="FxForward",
                event_status="settled",
                event_date=pay_date,
                valuation_date=market.asof,
                source_sha256=source_sha256,
                trade_data=trade_data,
            )
        return AdditionalTradeResults(
            trade.trade_id, "FxForward", "DiscountingFxForwardEngine", trade_data,
            {
                "fairForwardRate": trade.sold_amount / trade.bought_amount,
                "currency[1]": sold,
                "currency[2]": bought,
            }, multiplier, event_context,
        )
    discount_factors = {
        bought: (float(bought_curve.discount(ql_asof)), float(bought_curve.discount(ql_pay_date))),
        sold: (float(sold_curve.discount(ql_asof)), float(sold_curve.discount(ql_pay_date))),
    }
    if any(not isfinite(value) or value <= 0 for pair in discount_factors.values() for value in pair):
        raise ValueError("FX additional-results discount factors must be positive and finite")
    bought_near, bought_far = discount_factors[bought]
    sold_near, sold_far = discount_factors[sold]
    if (not isclose(bought_far, evaluated.bought_discount_factor, rel_tol=1e-12, abs_tol=1e-14)
            or not isclose(sold_far, evaluated.sold_discount_factor, rel_tol=1e-12, abs_tol=1e-14)):
        raise ValueError("FX evaluation discount factors do not match the supplied market curves")

    fair_forward = float(spot) * (sold_near / sold_far) * (bought_far / bought_near)
    settlement_discount = sold_far / sold_near
    if not isfinite(fair_forward) or fair_forward <= 0:
        raise ValueError("FX fair forward rate must be positive and finite")
    if trade.sold_amount > trade.bought_amount * fair_forward:
        current_notional, notional_currency = trade.sold_amount, sold
    else:
        current_notional, notional_currency = trade.bought_amount, bought

    instrument_results = {
        "fairForwardRate": fair_forward,
        "currency[1]": sold,
        "currency[2]": bought,
        "fxSpot": float(spot),
        "discountFactor[1]": sold_far,
        "discountFactor[2]": bought_far,
        "legNPV[1]": -trade.sold_amount * settlement_discount,
        "legNPV[2]": trade.bought_amount * fair_forward * settlement_discount,
        "currentNotional": current_notional,
        "notionalCurrency": notional_currency,
        "cashFlowResults": (
            AdditionalCashflowResult(trade.bought_amount, bought, pay_date),
            AdditionalCashflowResult(-trade.sold_amount, sold, pay_date),
        ),
    }
    return AdditionalTradeResults(
        trade.trade_id, "FxForward", "DiscountingFxForwardEngine",
        trade_data, instrument_results, multiplier,
    )
