"""Computed ORE-format reports for the original Exposure CCS portfolio.

The adapter first prices the unchanged source portfolio through the bounded
Exposure market path. It then maps those valued coupons and principal events
to ORE's deterministic additional-results and cashflow report schemas.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow,
    ExposureCCSDiagnostic,
    price_original_exposure_ccs,
)
from ingot.products.ccs import (
    CCSContract,
    CCSContractBook,
    CCSCoupon,
    CCSPrincipalEvent,
)
from ingot.adapters.product_inputs.ore_ccs import UnsupportedCCSContract, compile_exposure_ccs
from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_cashflow import OreCashflowReportRow

class ExposureCCSReportError(ValueError):
    """The raw CCS portfolio or requested deterministic reports are unsupported."""

_SCENARIO_LIMITATION = (
    "Existing resettable ExposureCCSPathValues may be attached and reused as pathwise marks; "
    "they are not converted to the original ORE scenario cube or native exposure/XVA reports."
)

@dataclass(frozen=True, slots=True)
class ExposureCCSReportPopulation:
    """Source-bound computed CCS report rows, ready for serialization."""

    diagnostic: ExposureCCSDiagnostic
    source_sha256: tuple[tuple[str, str], ...]
    additional_results: tuple[NativeAdditionalResultSet, ...]
    cashflows: tuple[OreCashflowReportRow, ...]
    path_values: ExposureCCSPathValues | None = None
    additional_results_precision: int = 12
    scenario_limitation: str = _SCENARIO_LIMITATION

    def __post_init__(self) -> None:
        source = tuple(tuple(item) for item in self.source_sha256)
        results, cashflows = tuple(self.additional_results), tuple(self.cashflows)
        if not isinstance(self.diagnostic, ExposureCCSDiagnostic):
            raise ExposureCCSReportError("CCS reports require computed ExposureCCSDiagnostic values")
        if not source or any(len(item) != 2 or not item[0] or not item[1] for item in source):
            raise ExposureCCSReportError("CCS reports must retain source hashes")
        if not results or not cashflows:
            raise ExposureCCSReportError("CCS report populations must contain computed rows")
        if self.additional_results_precision != 12:
            raise ExposureCCSReportError("original Exposure CCS additional-results precision must be 12")
        ids = {trade_id for trade_id in self.diagnostic.npv_eur}
        if ({item.trade_id for item in results} != ids
                or {item.trade_id for item in cashflows} != ids):
            raise ExposureCCSReportError("CCS report trade membership differs from computed valuation")
        if self.path_values is not None:
            if not isinstance(self.path_values, ExposureCCSPathValues):
                raise ExposureCCSReportError("path marks must use the integrated ExposureCCSPathValues type")
            path_source = dict(self.path_values.source_sha256)
            if (self.path_values.scope != "source_ccs_gaussian_path_exposure_no_native_xva_acceptance"
                    or self.path_values.dates[0] != date(2016, 2, 5)
                    or set(self.path_values.marks_eur) != ids
                    or path_source.get("portfolio_ccs.xml") != dict(source).get("portfolio_ccs.xml")
                    or path_source.get("fx_conventions.xml") != dict(source).get("conventionsFile")):
                raise ExposureCCSReportError("path marks do not match the original CCS source identity")
        object.__setattr__(self, "source_sha256", source)
        object.__setattr__(self, "additional_results", results)
        object.__setattr__(self, "cashflows", cashflows)
