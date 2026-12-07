"""ORE-compatible aggregate rows for a computed finite-difference slice."""
from __future__ import annotations

from ingot.reports.schema import currency, csv_report, format_number, number
from ingot.sensitivity.repricing import RepricingResult


_COLUMNS = (
    "TradeId", "IsPar", "Factor_1", "ShiftSize_1", "Factor_2", "ShiftSize_2",
    "Currency", "Base NPV", "Delta", "Gamma",
)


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


def render_ore_sensitivity_report(result: RepricingResult, report_currency: str) -> str:
    """Render aggregate-only rows using ORE's 10-column sensitivity record.

    The empty TradeId is ORE's portfolio aggregate row. Trade-level rows are
    not inferred from a portfolio-level reprice result.
    """
    if not isinstance(result, RepricingResult) or not result.factors:
        raise ValueError("a non-empty typed repricing result is required")
    ccy = currency(report_currency)
    rows = []
    for factor in result.factors:
        shift = number(factor.actual_shift, "actual sensitivity shift", nonnegative=True)
        if shift == 0:
            raise ValueError("actual sensitivity shift must be positive")
        rows.append((
            "", "false", _factor_name(factor.shift), format_number(shift), "", "0",
            ccy, format_number(number(result.base_npv, "base NPV")),
            format_number(number(factor.delta_pnl, "delta PnL")),
            format_number(None if factor.gamma_pnl is None else
                          number(factor.gamma_pnl, "gamma PnL")),
        ))
    return csv_report(_COLUMNS, rows)
