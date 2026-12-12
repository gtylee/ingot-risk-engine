"""Typed, run-local evidence for the canonical native calibration companions."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ingot.market.commodity_calibration_evidence import CommodityPriceDetails, CommodityVolatilityDetails
from ingot.reports.inflation_calibration import CpiCalibrationDetails, cpi_calibration_detail_rows
from ingot.reports.market_calibration import YieldCalibration, yield_calibration_rows
from ingot.reports.market_calibration_full import CalibrationCashflow
from ingot.reports.market_calibration_volatility import (
    FxAtmVolatilityCalibration, IrVolatilityCalibration, volatility_calibration_detail_rows,
)
from ingot.reports.market_calibration_vols import VolatilityCalibrationObject, volatility_calibration_rows
from ingot.reports.commodity_calibration import commodity_calibration_detail_rows


class CalibrationFamily(str, Enum):
    NOMINAL = "nominal yield"
    CPI = "zero inflation"
    DIVIDEND = "equity dividend"
    COMMODITY = "commodity price"
    FX_VOL = "FX volatility"
    EQUITY_VOL = "equity volatility"
    COMMODITY_VOL = "commodity volatility"
    IR_VOL = "IR volatility"

    @property
    def wire_type(self) -> str:
        return {
            self.NOMINAL: "yieldCurve", self.CPI: "inflationCurve", self.DIVIDEND: "yieldCurve",
            self.COMMODITY: "commodityCurve", self.FX_VOL: "fxVol", self.EQUITY_VOL: "eqVol",
            self.COMMODITY_VOL: "commVol", self.IR_VOL: "irVol",
        }[self]


@dataclass(frozen=True, slots=True)
class CalibrationObject:
    family: CalibrationFamily
    reference: str

    @property
    def wire_key(self) -> tuple[str, str]:
        identity = self.reference if self.family is CalibrationFamily.IR_VOL else self.reference.rsplit("/", 1)[-1]
        return self.family.wire_type, identity


CalibrationDetails = (
    YieldCalibration | CpiCalibrationDetails | CommodityPriceDetails | CommodityVolatilityDetails
    | IrVolatilityCalibration | FxAtmVolatilityCalibration | VolatilityCalibrationObject
)
_DETAILS_TYPES = {
    CalibrationFamily.NOMINAL: YieldCalibration, CalibrationFamily.CPI: CpiCalibrationDetails,
    CalibrationFamily.DIVIDEND: YieldCalibration, CalibrationFamily.COMMODITY: CommodityPriceDetails,
    CalibrationFamily.FX_VOL: FxAtmVolatilityCalibration, CalibrationFamily.EQUITY_VOL: VolatilityCalibrationObject,
    CalibrationFamily.COMMODITY_VOL: CommodityVolatilityDetails, CalibrationFamily.IR_VOL: IrVolatilityCalibration,
}


@dataclass(frozen=True, slots=True)
class CalibrationEvidence:
    key: CalibrationObject
    detail: CalibrationDetails | None
    cashflows: tuple[CalibrationCashflow, ...] = ()
    # None means this family has no helper instruments. False is a proved
    # helper-free source recipe (direct/secondary); True requires a ledger.
    helper_bearing: bool | None = None
    native_non_reported_quotes: int = 0

    def __post_init__(self):
        kind, wire_id = self.key.wire_key
        if self.detail is None:
            if (self.key.family is not CalibrationFamily.FX_VOL
                    or type(self.native_non_reported_quotes) is not int
                    or self.native_non_reported_quotes <= 0):
                raise ValueError("only the measured no-yield-link FX ATM case may lack native detail")
        elif (not isinstance(self.detail, _DETAILS_TYPES[self.key.family])
              or self.native_non_reported_quotes):
            raise ValueError("calibration evidence payload differs from its physical family")
        if self.key.family is CalibrationFamily.NOMINAL and type(self.helper_bearing) is not bool:
            raise ValueError("nominal yield evidence needs explicit helper applicability")
        if self.key.family is CalibrationFamily.CPI and self.helper_bearing is not True:
            raise ValueError("zero-inflation calibration requires helper evidence")
        if self.key.family not in {CalibrationFamily.NOMINAL, CalibrationFamily.CPI} and self.helper_bearing is not None:
            raise ValueError("the bounded non-rate companion has no helper cashflows")
        if bool(self.cashflows) != (self.helper_bearing is True) or any(
            (flow.market_object_type, flow.market_object_id) != (kind, wire_id)
            for flow in self.cashflows
        ):
            raise ValueError("cashflow evidence does not cover its physical calibration object")

    def wire_rows(self, *, precision: int) -> tuple[tuple[str, ...], ...]:
        value = self.detail
        if value is None:
            return ()
        if isinstance(value, YieldCalibration):
            rows = yield_calibration_rows((value,), required_curve_ids=(value.curve_id,), precision=precision)
        elif isinstance(value, CpiCalibrationDetails):
            rows = cpi_calibration_detail_rows((value,), precision=precision)
        elif isinstance(value, CommodityPriceDetails):
            rows = commodity_calibration_detail_rows((value,), (), precision=precision)
        elif isinstance(value, CommodityVolatilityDetails):
            rows = commodity_calibration_detail_rows((), (value,), precision=precision)
        elif isinstance(value, VolatilityCalibrationObject):
            rows = volatility_calibration_rows((value,))
        elif isinstance(value, IrVolatilityCalibration):
            rows = volatility_calibration_detail_rows((value,), ())
        else:
            rows = volatility_calibration_detail_rows((), (value,))
        if not rows or any(row[:2] != self.key.wire_key for row in rows):
            raise ValueError(f"calibration rows do not bind the physical/wire object {self.key.reference!r}")
        return rows


@dataclass(slots=True)
class CalibrationCapture:
    """One explicit request's evidence sink; never shared across runs."""

    evidence: dict[CalibrationObject, CalibrationEvidence] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    curves_report_completed: bool = False

    def add(self, value: CalibrationEvidence) -> None:
        if value.key in self.evidence:
            self.blockers.append(f"duplicate measured calibration object {value.key.reference!r}")
        else:
            self.evidence[value.key] = value
