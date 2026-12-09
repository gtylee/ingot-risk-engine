"""Typed result values for a supported raw DiscountRatio acceptance path."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite

from ingot.adapters.report_inputs.curvebuilding_contracts import (
    ORE_SOURCE_COMMIT,
    CurveBuildingCurvesCoverage,
)
from ingot.domain import FXForward, PricingResult
from ingot.reports.market_calibration import YieldCalibration
from ingot.reports.market_calibration_full import CalibrationCashflow


class UnsupportedDiscountRatioExample(ValueError):
    """A parsed request contains an unsupported source recipe or engine."""


@dataclass(frozen=True, slots=True)
class FXForwardSettlementCashflow:
    """One signed physical FX settlement leg, expressed in its local currency."""

    trade_id: str
    cashflow_no: int
    leg_no: int
    pay_date: date
    amount: float
    currency: str
    discount_factor: float
    fx_rate_local_base: float
    present_value: float
    present_value_base: float

    def __post_init__(self) -> None:
        if (not self.trade_id or self.cashflow_no != 1 or self.leg_no not in {0, 1}
                or not isinstance(self.pay_date, date) or len(self.currency) != 3
                or not self.currency.isalpha()
                or not all(isfinite(value) for value in (
                    self.amount, self.discount_factor, self.fx_rate_local_base,
                    self.present_value, self.present_value_base))
                or self.discount_factor <= 0 or self.fx_rate_local_base <= 0
                or not isclose(self.present_value, self.amount * self.discount_factor,
                               rel_tol=0.0, abs_tol=1e-8)
                or not isclose(self.present_value_base,
                               self.present_value * self.fx_rate_local_base,
                               rel_tol=0.0, abs_tol=1e-8)):
            raise ValueError("physical FX settlement cashflow is incomplete or inconsistent")


@dataclass(frozen=True, slots=True)
class RatioSourceCoordinate:
    """The selected source role and that curve's own numeric knot coordinate."""

    role: str
    reference: str
    reference_date: date
    day_counter: str
    knot_times: tuple[float, ...] | None

    def __post_init__(self) -> None:
        times = None if self.knot_times is None else tuple(self.knot_times)
        if (self.role not in {"base", "numerator", "denominator"}
                or not self.reference or not self.day_counter
                or not isinstance(self.reference_date, date)
                or times is not None and (
                    not times or times[0] != 0.0
                    or any(not isfinite(t) for t in times)
                    or any(b <= a for a, b in zip(times, times[1:])))):
            raise ValueError("invalid DiscountRatio source coordinate receipt")
        object.__setattr__(self, "knot_times", times)


@dataclass(frozen=True, slots=True)
class DiscountRatioBinding:
    """Source-authenticated receipt; numeric knots are not rebased as dates."""

    curve_id: str
    coordinates: tuple[RatioSourceCoordinate, ...]

    def __post_init__(self) -> None:
        coordinates = tuple(self.coordinates)
        if (not self.curve_id
                or tuple(x.role for x in coordinates)
                    != ("base", "numerator", "denominator")
                or len({x.reference for x in coordinates}) != 3):
            raise ValueError("invalid DiscountRatio role binding")
        object.__setattr__(self, "coordinates", coordinates)


@dataclass(frozen=True, slots=True)
class CurveBuildingDiscountRatioExample:
    """Source-bound values and report capabilities for a raw DiscountRatio case."""

    source_commit: str
    coverage: CurveBuildingCurvesCoverage
    pricing_result: PricingResult
    settlement_cashflows: tuple[FXForwardSettlementCashflow, ...]
    npv_report: str
    cashflow_report: str
    yield_calibrations: tuple[YieldCalibration, ...]
    market_calibration_report: str
    market_calibration_cashflows_report: str | None
    report_output_names: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]
    helper_count_by_curve: tuple[tuple[str, int], ...]
    fx_spots_asof: tuple[tuple[str, str, float], ...]
    max_abs_helper_residual: float
    unsupported_outputs: tuple[str, ...] = ()
    computed_helper_cashflows: tuple[CalibrationCashflow, ...] = ()
    ratio_bindings: tuple[DiscountRatioBinding, ...] = ()

    def __post_init__(self) -> None:
        hashes = tuple(self.source_sha256)
        helpers = tuple(self.helper_count_by_curve)
        cashflows = tuple(self.settlement_cashflows)
        calibrations = tuple(self.yield_calibrations)
        unsupported = tuple(self.unsupported_outputs)
        outputs = tuple(self.report_output_names)
        spots = tuple(self.fx_spots_asof)
        computed_helper_cashflows = tuple(self.computed_helper_cashflows)
        ratio_bindings = tuple(self.ratio_bindings)
        selected_curve_ids = {
            column.reference.rsplit("/", 1)[-1] for column in self.coverage.columns
        }
        if (not ratio_bindings
                or len({v.curve_id for v in ratio_bindings}) != len(ratio_bindings)
                or any(v.curve_id not in selected_curve_ids for v in ratio_bindings)):
            raise ValueError("DiscountRatio selected role receipts are incomplete")
        if (self.source_commit != ORE_SOURCE_COMMIT
                or not self.coverage.case_id
                or not self.coverage.complete_curves_csv_available
                or not hashes or len({name for name, _ in hashes}) != len(hashes)
                or not all(len(value) == 64 and all(
                    char in "0123456789abcdef" for char in value) for _, value in hashes)
                or not self.pricing_result.trades
                or len({trade.trade_id for trade in self.pricing_result.trades})
                   != len(self.pricing_result.trades)
                or any(not isinstance(trade, FXForward) for trade in self.pricing_result.trades)
                or len(cashflows) != 2 * len(self.pricing_result.trades)
                or {flow.trade_id for flow in cashflows}
                   != {trade.trade_id for trade in self.pricing_result.trades}
                or not self.npv_report.startswith(
                    "#TradeId,TradeType,Maturity,MaturityTime,NPV,NpvCurrency,"
                )
                or not self.cashflow_report.startswith(
                    "#TradeId,Type,CashflowNo,LegNo,PayDate,FlowType,"
                )
                or {curve.curve_id for curve in calibrations} != selected_curve_ids
                or not self.market_calibration_report.startswith(
                    "#MarketObjectType,MarketObjectId,ResultId,ResultKey1,"
                )
                or {curve_id for curve_id, _ in helpers} != selected_curve_ids
                or not spots
                or len({(source, target) for source, target, _ in spots}) != len(spots)
                or not all(len(source) == len(target) == 3 and source.isalpha()
                           and target.isalpha() and isfinite(value) and value > 0
                           for source, target, value in spots)
                or (self.market_calibration_cashflows_report is not None
                    and not self.market_calibration_cashflows_report.startswith(
                        "#MarketObjectType,MarketObjectId,PillarDate,RateHelperType,MdLabel,"))
                or (self.market_calibration_cashflows_report is not None
                    and not self.coverage.request.output_todays_market_calibration)
                or (self.market_calibration_cashflows_report is not None and unsupported)
                or (not self.coverage.request.output_todays_market_calibration and unsupported)
                or any(not isinstance(row, CalibrationCashflow)
                       for row in computed_helper_cashflows)
                or len({(row.market_object_id, row.md_label, row.leg_no, row.cashflow_no)
                        for row in computed_helper_cashflows})
                   != len(computed_helper_cashflows)
                or (self.market_calibration_cashflows_report is None
                    and not unsupported
                    and self.coverage.request.output_todays_market_calibration)
                or len(set(unsupported)) != len(unsupported)
                or {name for name, _ in outputs} != {"npv", "cashflow", "curves"}
                or len({value for _, value in outputs}) != len(outputs)
                or not all(name and value and "," not in value and "\n" not in value
                           for name, value in outputs)
                or not isfinite(self.max_abs_helper_residual)
                or self.max_abs_helper_residual >= 1e-8):
            raise ValueError("DiscountRatio source acceptance inputs are incomplete")
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "helper_count_by_curve", helpers)
        object.__setattr__(self, "settlement_cashflows", cashflows)
        object.__setattr__(self, "yield_calibrations", calibrations)
        object.__setattr__(self, "unsupported_outputs", unsupported)
        object.__setattr__(self, "report_output_names", outputs)
        object.__setattr__(self, "fx_spots_asof", spots)
        object.__setattr__(self, "computed_helper_cashflows", computed_helper_cashflows)
        object.__setattr__(self, "ratio_bindings", ratio_bindings)

    @property
    def complete(self) -> bool:
        return (
            self.coverage.complete_curves_csv_available
            and len(self.npv_report.splitlines()) == len(self.pricing_result.trades) + 1
            and len(self.cashflow_report.splitlines()) == 2 * len(self.pricing_result.trades) + 1
            and len(self.market_calibration_report.splitlines()) > 1
            and (not self.coverage.request.output_todays_market_calibration
                 or self.market_calibration_cashflows_report is not None)
            and len(self.settlement_cashflows) == 2 * len(self.pricing_result.trades)
            and len(self.yield_calibrations) == len(self.coverage.columns)
        )


__all__ = [
    "UnsupportedDiscountRatioExample",
    "FXForwardSettlementCashflow",
    "CurveBuildingDiscountRatioExample",
]
