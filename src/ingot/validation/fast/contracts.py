"""Explicit, versioned report contracts inherited from INGOT's ORE CSV writer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from ingot.reports.ore_csv import FLOW_COLUMNS, NPV_COLUMNS

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NumericField:
    unit: str
    atol: float
    rtol: float = 0.0


@dataclass(frozen=True)
class ReportSchema:
    name: str
    version: int
    columns: tuple[str, ...]
    keys: tuple[str, ...]
    numeric: Mapping[str, NumericField]

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "ordered_columns": list(self.columns),
                "keys": list(self.keys), "numeric_fields": {k: asdict(v) for k, v in self.numeric.items()},
                "exact_fields": [c for c in self.columns if c not in self.keys and c not in self.numeric]}


# These allowlists come from the baseline native report contract in
# scripts/compare_native.py::REPORTS. Every serialized numeric field is named;
# there is no runtime type inference or unknown-field fallback.
NPV_FIELDS = {
    "MaturityTime": NumericField("year", 5e-7),
    "NPV": NumericField("NpvCurrency", 5e-7),
    "NPV(Base)": NumericField("BaseCurrency", 5e-7),
    "Notional": NumericField("NotionalCurrency", 5e-3),
    "Notional(Base)": NumericField("BaseCurrency", 5e-3),
}
FLOW_FIELDS = {
    "Amount": NumericField("Currency", 5e-5),
    "Coupon": NumericField("rate", 5e-11),
    "Accrual": NumericField("year_fraction", 5e-11),
    "AccruedAmount": NumericField("Currency", 5e-5),
    "fixingValue": NumericField("index_rate", 5e-11),
    "Notional": NumericField("Currency", 5e-5),
    "DiscountFactor": NumericField("dimensionless", 5e-11),
    "PresentValue": NumericField("Currency", 1e-8),
    "FXRate(Local-Base)": NumericField("BaseCurrency_per_Currency", 5e-11),
    "PresentValue(Base)": NumericField("BaseCurrency", 1e-8),
    "FloorStrike": NumericField("rate", 5e-11),
    "CapStrike": NumericField("rate", 5e-11),
    "FloorVolatility": NumericField("rate", 5e-11),
    "CapVolatility": NumericField("rate", 5e-11),
    "EffectiveFloorVolatility": NumericField("rate", 5e-11),
    "EffectiveCapVolatility": NumericField("rate", 5e-11),
}

REPORT_SCHEMAS = {
    "npv": ReportSchema("npv", SCHEMA_VERSION, NPV_COLUMNS, ("#TradeId",), NPV_FIELDS),
    "cashflow": ReportSchema("cashflow", SCHEMA_VERSION, FLOW_COLUMNS,
                             ("#TradeId", "LegNo", "CashflowNo"), FLOW_FIELDS),
}

assert set(NPV_FIELDS) <= set(NPV_COLUMNS)
assert set(FLOW_FIELDS) <= set(FLOW_COLUMNS)
