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
    factors_by_key = {factor.shift.key: factor for factor in result.factors}
    for factor in result.factors:
        shift = number(factor.target_shift, "target sensitivity shift", nonnegative=True)
        if shift == 0:
            raise ValueError("target sensitivity shift must be positive")
        rows.append((
            "", "false", _factor_name(factor.shift), format_number(shift), "", "0",
            ccy, format_number(number(result.base_npv, "base NPV")),
            format_number(number(factor.delta_pnl, "delta PnL")),
            format_number(None if factor.gamma_pnl is None else
                          number(factor.gamma_pnl, "gamma PnL")),
        ))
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
        rows.append((
            "", "false", _factor_name(first.shift), format_number(targets[0]),
            _factor_name(second.shift), format_number(targets[1]), ccy,
            format_number(number(result.base_npv, "base NPV")), format_number(None),
            format_number(number(cross.cross_gamma_pnl, "cross-gamma PnL")),
        ))
    return csv_report(_COLUMNS, rows)
