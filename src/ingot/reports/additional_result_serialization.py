"""ORE-shaped CSV serialization for already computed additional results."""
from __future__ import annotations

from typing import Sequence

from ingot.reports.schema import csv_report
from ingot.reports.additional_result_schema import (
    AdditionalTradeResults, NativeAdditionalResult, NativeAdditionalResultSet, _PRODUCTS,
)
from ingot.reports.additional_result_values import (
    _MAX_REPORT_PRECISION, _format, _format_cashflow_result, _format_native_value,
)

ADDITIONAL_RESULTS_FILENAME = "additional_results.csv"
ADDITIONAL_RESULTS_COLUMNS = ("TradeId", "ResultId", "ResultType", "ResultValue")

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
