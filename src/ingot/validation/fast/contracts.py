"""Explicit, versioned report contracts inherited from INGOT's ORE CSV writer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS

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
    allow_empty: bool = False
    allow_empty_key_fields: tuple[str, ...] = ()
    typed_value: tuple[str, str] | None = None
    optional_numeric_fields: tuple[str, ...] = ()
    optional_date_fields: tuple[str, ...] = ()
    integer_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        typed_columns = set(self.typed_value or ())
        integer_columns = set(self.integer_fields)
        return {"name": self.name, "version": self.version, "ordered_columns": list(self.columns),
                "keys": list(self.keys), "numeric_fields": {k: asdict(v) for k, v in self.numeric.items()},
                "exact_fields": [c for c in self.columns
                                 if c not in self.keys and c not in self.numeric
                                 and c not in typed_columns and c not in integer_columns],
                "allow_empty": self.allow_empty,
                "allow_empty_key_fields": list(self.allow_empty_key_fields),
                "typed_value": list(self.typed_value) if self.typed_value else None,
                "optional_numeric_fields": list(self.optional_numeric_fields),
                "optional_date_fields": list(self.optional_date_fields),
                "integer_fields": list(self.integer_fields)}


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

# Exact selected-column profile emitted for the pinned MinimalSetup curves request.
CURVE_COLUMNS = (
    "#Tenor", "Date", "EUR", "GBP", "BANK_EUR_BORROW", "BANK_EUR_LEND",
    "EUR-EONIA", "EUR-EURIBOR-6M", "GBP-LIBOR-3M", "GBP-LIBOR-6M",
    "GBP-SONIA", "BANK", "CPTY_A", "CPTY_B",
)
CURVE_FIELDS = {
    column: NumericField("dimensionless", 1e-12) for column in CURVE_COLUMNS[2:]
}
MARKET_CALIBRATION_COLUMNS = (
    "#MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1", "ResultKey2",
    "ResultKey3", "ResultType", "ResultValue",
)
MARKET_CALIBRATION_CASHFLOW_COLUMNS = (
    "#MarketObjectType", "MarketObjectId", "PillarDate", "RateHelperType", "MdLabel",
    "CashflowNo", "LegNo", "PayDate", "FlowType", "Amount", "Currency", "Coupon",
    "Accrual", "AccrualStartDate", "AccrualEndDate", "AccruedAmount", "fixingDate",
    "fixingValue", "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency",
)
MARKET_CALIBRATION_CASHFLOW_FIELDS = {
    column: NumericField("ORE helper cashflow value", 1e-10)
    for column in (
        "Amount", "Coupon", "Accrual", "AccruedAmount", "fixingValue", "Notional",
        "DiscountFactor", "PresentValue", "FXRate(Local-Base)", "PresentValue(Base)",
    )
}

# ORE simulation/XVA report layouts used by the unchanged MinimalSetup XML.
# These schemas establish output structure and finite typed values; they do not
# establish numerical agreement with a native ORE run.
MINIMAL_SETUP_CUBE_COLUMNS = (
    "#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value",
)
MINIMAL_SETUP_CUBE_FIELDS = {
    "Value": NumericField("EUR/numeraire", 5e-5),
}
MINIMAL_SETUP_NETTING_EXPOSURE_COLUMNS = (
    "#NettingSet", "Date", "Time", "EPE", "ENE", "PFE", "ExpectedCollateral",
    "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)
MINIMAL_SETUP_TRADE_EXPOSURE_COLUMNS = (
    "#TradeId", "Date", "Time", "EPE", "ENE", "AllocatedEPE", "AllocatedENE",
    "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)
MINIMAL_SETUP_EXPOSURE_FIELDS = {
    "Time": NumericField("Actual/Actual ISDA years", 5e-7),
    **{column: NumericField("EUR", 5e-3) for column in (
        "EPE", "ENE", "PFE", "ExpectedCollateral", "AllocatedEPE", "AllocatedENE",
        "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
    )},
}
MINIMAL_SETUP_NETTING_EXPOSURE_FIELDS = {
    key: value for key, value in MINIMAL_SETUP_EXPOSURE_FIELDS.items()
    if key in MINIMAL_SETUP_NETTING_EXPOSURE_COLUMNS
}
MINIMAL_SETUP_TRADE_EXPOSURE_FIELDS = {
    key: value for key, value in MINIMAL_SETUP_EXPOSURE_FIELDS.items()
    if key in MINIMAL_SETUP_TRADE_EXPOSURE_COLUMNS
}
MINIMAL_SETUP_XVA_COLUMNS = (
    "#TradeId", "NettingSetId", "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP",
    "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP", "COLVA", "MVA", "OurKVACCR",
    "TheirKVACCR", "OurKVACVA", "TheirKVACVA", "CollateralFloor", "AllocatedCVA",
    "AllocatedDVA", "AllocationMethod", "BaselEPE", "BaselEEPE",
)
MINIMAL_SETUP_XVA_FIELDS = {
    column: NumericField("EUR", 5e-3) for column in MINIMAL_SETUP_XVA_COLUMNS[2:19]
    if column != "AllocationMethod"
}
MINIMAL_SETUP_XVA_FIELDS.update({
    "BaselEPE": NumericField("EUR", 5e-3),
    "BaselEEPE": NumericField("EUR", 5e-3),
})
MINIMAL_SETUP_XVA_OPTIONAL_NUMERIC_FIELDS = (
    "COLVA", "MVA", "OurKVACCR", "TheirKVACCR", "OurKVACVA",
    "TheirKVACVA", "CollateralFloor",
)

REPORT_ARTIFACT_CONTRACTS = {
    "simulation": {
        "name": "ore_simulation_intermediates",
        "version": SCHEMA_VERSION,
        "status": "DECLARED_SOURCE_FORMATS",
        "artifacts": {
            "cubeFile": {"schema": "ore_npv_cube",
                         "format": "ORE NPVCubeWithMetaData (gzip or native text)",
                         "parsed": True},
            "aggregationScenarioDataFileName": {
                "schema": "ore_aggregation_scenario_data",
                "format": "ORE AggregationScenarioData (gzip or native text)", "parsed": True,
            },
        },
        "acceptance": "requires native output and artifact comparison",
    },
    "ore_npv_cube": {
        "name": "ore_npv_cube",
        "version": SCHEMA_VERSION,
        "status": "DECLARED_SOURCE_FORMAT",
        "compression": "gzip or native UTF-8 text; detected from content, not filename",
        "layout": "ORE NPVCubeWithMetaData header, date/id metadata, sparse indexed values",
        "stored_units": "same once-numeraire-deflated values as ORE rawcube report",
        "numeric_precision": "future cells float32; separate t0 double; MinimalSetup usesDblPrc=false",
        "storage_metadata": "storeFlows and storeCrSt are emitted from source input/defaults",
        "native_acceptance": "NOT_ESTABLISHED_BY_SCHEMA_VALIDATION",
    },
    "ore_aggregation_scenario_data": {
        "name": "ore_aggregation_scenario_data",
        "version": SCHEMA_VERSION,
        "status": "DECLARED_SOURCE_FORMAT",
        "compression": "gzip or native UTF-8 text; detected from content, not filename",
        "layout": "ORE AggregationScenarioData dimensions, typed keys, dense indexed values",
        "native_acceptance": "NOT_ESTABLISHED_BY_SCHEMA_VALIDATION",
    },
}

REPORT_SCHEMAS = {
    "npv": ReportSchema("npv", SCHEMA_VERSION, NPV_COLUMNS, ("#TradeId",), NPV_FIELDS),
    "cashflow": ReportSchema("cashflow", SCHEMA_VERSION, FLOW_COLUMNS,
                             ("#TradeId", "LegNo", "CashflowNo"), FLOW_FIELDS),
    "curves": ReportSchema("curves", SCHEMA_VERSION, CURVE_COLUMNS,
                           ("#Tenor", "Date"), CURVE_FIELDS),
    "market_calibration": ReportSchema(
        "market_calibration", SCHEMA_VERSION, MARKET_CALIBRATION_COLUMNS,
        ("#MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1", "ResultKey2",
         "ResultKey3"), {}, allow_empty_key_fields=("ResultKey1", "ResultKey2", "ResultKey3"),
        typed_value=("ResultType", "ResultValue")),
    "market_calibration_cashflows": ReportSchema(
        "market_calibration_cashflows", SCHEMA_VERSION,
        MARKET_CALIBRATION_CASHFLOW_COLUMNS,
        ("#MarketObjectType", "MarketObjectId", "MdLabel", "CashflowNo", "LegNo"),
        MARKET_CALIBRATION_CASHFLOW_FIELDS,
        optional_numeric_fields=tuple(MARKET_CALIBRATION_CASHFLOW_FIELDS),
        optional_date_fields=("PillarDate", "AccrualStartDate", "AccrualEndDate", "fixingDate")),
    "minimal_setup_rawcube": ReportSchema(
        "minimal_setup_rawcube", SCHEMA_VERSION, MINIMAL_SETUP_CUBE_COLUMNS,
        ("#Id", "DateIndex", "Sample", "Depth"), MINIMAL_SETUP_CUBE_FIELDS,
        integer_fields=("DateIndex", "Sample", "Depth")),
    "minimal_setup_netcube": ReportSchema(
        "minimal_setup_netcube", SCHEMA_VERSION, MINIMAL_SETUP_CUBE_COLUMNS,
        ("#Id", "DateIndex", "Sample", "Depth"), MINIMAL_SETUP_CUBE_FIELDS,
        allow_empty_key_fields=("NettingSet",),
        integer_fields=("DateIndex", "Sample", "Depth")),
    "rawcube": ReportSchema(
        "rawcube", SCHEMA_VERSION, MINIMAL_SETUP_CUBE_COLUMNS,
        ("#Id", "NettingSet", "DateIndex", "Sample", "Depth"),
        MINIMAL_SETUP_CUBE_FIELDS, integer_fields=("DateIndex", "Sample", "Depth")),
    "netcube": ReportSchema(
        "netcube", SCHEMA_VERSION, MINIMAL_SETUP_CUBE_COLUMNS,
        ("#Id", "NettingSet", "DateIndex", "Sample", "Depth"),
        MINIMAL_SETUP_CUBE_FIELDS, allow_empty_key_fields=("NettingSet",),
        integer_fields=("DateIndex", "Sample", "Depth")),
    "minimal_setup_exposure_nettingset": ReportSchema(
        "minimal_setup_exposure_nettingset", SCHEMA_VERSION,
        MINIMAL_SETUP_NETTING_EXPOSURE_COLUMNS, ("#NettingSet", "Date"),
        MINIMAL_SETUP_NETTING_EXPOSURE_FIELDS),
    "exposure_nettingset": ReportSchema(
        "exposure_nettingset", SCHEMA_VERSION, MINIMAL_SETUP_NETTING_EXPOSURE_COLUMNS,
        ("#NettingSet", "Date"), MINIMAL_SETUP_NETTING_EXPOSURE_FIELDS),
    "minimal_setup_exposure_trade": ReportSchema(
        "minimal_setup_exposure_trade", SCHEMA_VERSION,
        MINIMAL_SETUP_TRADE_EXPOSURE_COLUMNS, ("#TradeId", "Date"),
        MINIMAL_SETUP_TRADE_EXPOSURE_FIELDS),
    "exposure_trade": ReportSchema(
        "exposure_trade", SCHEMA_VERSION, MINIMAL_SETUP_TRADE_EXPOSURE_COLUMNS,
        ("#TradeId", "Date"), MINIMAL_SETUP_TRADE_EXPOSURE_FIELDS),
    "minimal_setup_xva": ReportSchema(
        "minimal_setup_xva", SCHEMA_VERSION, MINIMAL_SETUP_XVA_COLUMNS,
        ("#TradeId", "NettingSetId"), MINIMAL_SETUP_XVA_FIELDS,
        allow_empty_key_fields=("#TradeId",),
        optional_numeric_fields=MINIMAL_SETUP_XVA_OPTIONAL_NUMERIC_FIELDS),
    "xva": ReportSchema(
        "xva", SCHEMA_VERSION, MINIMAL_SETUP_XVA_COLUMNS,
        ("#TradeId", "NettingSetId"), MINIMAL_SETUP_XVA_FIELDS,
        allow_empty_key_fields=("#TradeId",),
        optional_numeric_fields=MINIMAL_SETUP_XVA_OPTIONAL_NUMERIC_FIELDS),
}

assert set(NPV_FIELDS) <= set(NPV_COLUMNS)
assert set(FLOW_FIELDS) <= set(FLOW_COLUMNS)
