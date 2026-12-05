"""Validated scalar and cashflow value types for additional-results rows."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite

_MAX_REPORT_PRECISION = 1000
# QuantLib null.hpp defines Null<Real>() as numeric_limits<float>::max().
_QL_NULL_REAL = float.fromhex("0x1.fffffep+127")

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

def _validate_cashflows(value: object) -> tuple[AdditionalCashflowResult, ...]:
    if (not isinstance(value, (tuple, list)) or not value
            or any(not isinstance(item, AdditionalCashflowResult) for item in value)):
        raise ValueError("cashFlowResults must be a nonempty CashFlowResults vector")
    return tuple(value)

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
