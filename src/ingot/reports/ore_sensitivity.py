"""Typed ORE-compatible rows for computed finite-difference sensitivities."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ingot.reports.schema import currency, csv_report, format_number, name, number
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult


_COLUMNS = (
    "TradeId", "IsPar", "Factor_1", "ShiftSize_1", "Factor_2", "ShiftSize_2",
    "Currency", "Base NPV", "Delta", "Gamma",
)


@dataclass(frozen=True, slots=True)
class OreSensitivityReportRow:
    """One validated row in ORE's sensitivity CSV schema."""

    trade_id: str
    is_par: bool
    factor_1: str
    shift_size_1: float
    factor_2: str | None
    shift_size_2: float
    report_currency: str
    base_npv: float
    delta: float | None
    gamma: float | None

    def __post_init__(self) -> None:
        if self.trade_id:
            object.__setattr__(self, "trade_id", name(self.trade_id, "sensitivity trade ID"))
        if not isinstance(self.is_par, bool):
            raise ValueError("sensitivity IsPar must be boolean")
        object.__setattr__(self, "factor_1", name(self.factor_1, "first sensitivity factor"))
        first_shift = number(self.shift_size_1, "first sensitivity shift", nonnegative=True)
        if first_shift <= 0:
            raise ValueError("first sensitivity shift must be positive")
        second_shift = number(self.shift_size_2, "second sensitivity shift", nonnegative=True)
        code = currency(self.report_currency)
        base = number(self.base_npv, "sensitivity base NPV")
        delta = None if self.delta is None else number(self.delta, "sensitivity delta")
        gamma = None if self.gamma is None else number(self.gamma, "sensitivity gamma")
        if self.factor_2 is None:
            if second_shift != 0.0 or delta is None:
                raise ValueError("single-factor sensitivity rows require delta and no second factor")
        else:
            object.__setattr__(self, "factor_2", name(self.factor_2, "second sensitivity factor"))
            if second_shift <= 0 or delta is not None or gamma is None:
                raise ValueError("cross-gamma rows require two shifts, no delta, and a gamma")
        object.__setattr__(self, "shift_size_1", first_shift)
        object.__setattr__(self, "shift_size_2", second_shift)
        object.__setattr__(self, "report_currency", code)
        object.__setattr__(self, "base_npv", base)
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "gamma", gamma)


@dataclass(frozen=True, slots=True)
class OreSensitivityReport:
    """Typed rows ready for the shared ORE sensitivity serializer."""

    rows: tuple[OreSensitivityReportRow, ...]

    def __post_init__(self) -> None:
        rows = tuple(self.rows)
        if not rows or any(not isinstance(row, OreSensitivityReportRow) for row in rows):
            raise ValueError("ORE sensitivity report requires typed, non-empty rows")
        object.__setattr__(self, "rows", rows)


def _factor_name(shift) -> str:
    label = shift.label
    if shift.key.kind == "FX_SPOT":
        coordinate = "spot"
    else:
        coordinate = (shift.key.coordinate_value("pillar")
                      or shift.key.coordinate_value("tenor"))
    if coordinate is None:
        raise ValueError("curve sensitivity report factor requires an explicit bucket")
    return f"{label.ore_type}/{label.name}/{label.index}/{coordinate}"


def build_ore_sensitivity_report(
    result: RepricingResult,
    report_currency: str,
    *,
    trade_id: str = "",
    shift_size_overrides: Mapping[RiskFactorKey, float] | None = None,
) -> OreSensitivityReport:
    """Project repricing values into the generic typed ORE sensitivity schema."""
    if not isinstance(result, RepricingResult) or not result.factors:
        raise ValueError("a non-empty typed repricing result is required")
    ccy = currency(report_currency)
    trade = name(trade_id, "sensitivity trade ID") if trade_id else ""
    overrides = dict(shift_size_overrides or {})
    factors_by_key = {factor.shift.key: factor for factor in result.factors}
    if overrides and set(overrides) != set(factors_by_key):
        raise ValueError("sensitivity shift-size overrides must cover each factor exactly once")

    def shift_size(key: RiskFactorKey, default: float) -> float:
        return number(overrides.get(key, default), "reported sensitivity shift", nonnegative=True)

    rows: list[OreSensitivityReportRow] = []
    for factor in result.factors:
        shift = shift_size(factor.shift.key, factor.target_shift)
        if shift == 0:
            raise ValueError("target sensitivity shift must be positive")
        rows.append(OreSensitivityReportRow(
            trade, False, _factor_name(factor.shift), shift, None, 0.0, ccy,
            result.base_npv, factor.delta_pnl, factor.gamma_pnl))
    for cross in result.crosses:
        try:
            first, second = (factors_by_key[key] for key in cross.factors)
        except KeyError as exc:
            raise ValueError("cross-gamma row references a factor absent from repricing results") from exc
        targets = (number(cross.target_shifts[0], "first cross-gamma target shift", nonnegative=True),
                   number(cross.target_shifts[1], "second cross-gamma target shift", nonnegative=True))
        if targets[0] <= 0 or targets[1] <= 0:
            raise ValueError("cross-gamma target shifts must be positive")
        if (targets[0] != first.target_shift or targets[1] != second.target_shift):
            raise ValueError("cross-gamma target shifts differ from factor rows")
        rows.append(OreSensitivityReportRow(
            trade, False, _factor_name(first.shift), shift_size(first.shift.key, targets[0]),
            _factor_name(second.shift), shift_size(second.shift.key, targets[1]), ccy,
            result.base_npv, None, cross.cross_gamma_pnl))
    return OreSensitivityReport(tuple(rows))


def render_typed_ore_sensitivity_report(report: OreSensitivityReport) -> str:
    """Serialize typed rows to ORE's 10-column sensitivity CSV."""
    if not isinstance(report, OreSensitivityReport):
        raise TypeError("typed ORE sensitivity report is required")
    rows = tuple((
        row.trade_id, str(row.is_par).lower(), row.factor_1, format_number(row.shift_size_1),
        row.factor_2 or "", format_number(row.shift_size_2), row.report_currency,
        format_number(row.base_npv), format_number(row.delta), format_number(row.gamma),
    ) for row in report.rows)
    return csv_report(_COLUMNS, list(rows))


def render_ore_sensitivity_report(result: RepricingResult, report_currency: str,
                                  *, trade_id: str = "") -> str:
    """Serialize a computed sensitivity result through the typed ORE row schema."""
    return render_typed_ore_sensitivity_report(
        build_ore_sensitivity_report(result, report_currency, trade_id=trade_id))


__all__ = ["OreSensitivityReport", "OreSensitivityReportRow", "build_ore_sensitivity_report",
           "render_ore_sensitivity_report", "render_typed_ore_sensitivity_report"]
