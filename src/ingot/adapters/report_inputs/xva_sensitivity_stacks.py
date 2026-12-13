"""Native-shaped scenario stacks for classic XVA sensitivity reports."""
from __future__ import annotations

import csv
from io import StringIO

from ingot.adapters.report_inputs.exposure_linear_lgm_reports import (
    render_original_exposure_linear_lgm_reports,
)
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    read_allocation_controls,
)
from ingot.adapters.report_inputs.xva_sensitivity_report import report_shift_size
from ingot.errors import UnsupportedInputError
from ingot.market_risk.xva_sensitivity import XvaEntity


_VALUATION_COMPONENTS = (
    "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP",
)
_STATE_COLUMNS = (
    "#Type", "IsPar", "Factor_1", "ShiftSize_1", "Factor_2", "ShiftSize_2", "Currency",
)


def _read_csv(text: str) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames is None:
        raise UnsupportedInputError("classic XVA base report has no CSV header")
    return tuple(reader.fieldnames), tuple(reader)


def csv_row_count(text: str) -> int:
    return len(_read_csv(text)[1])


def _csv(header, rows) -> str:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


def _factor_name(shift) -> str:
    label = shift.label
    coordinate = (shift.key.coordinate_value("pillar")
                  or shift.key.coordinate_value("tenor"))
    if shift.key.kind == "FX_SPOT":
        coordinate = "spot"
    if coordinate is None and shift.key.kind == "SWAPTION_VOLATILITY":
        coordinate = "/".join(shift.key.coordinate_value(key) or ""
                               for key in ("expiry", "term", "strike"))
    if coordinate is None and shift.key.kind == "FX_VOLATILITY":
        coordinate = "/".join(shift.key.coordinate_value(key) or ""
                               for key in ("expiry", "strike"))
    if not coordinate:
        raise UnsupportedInputError("XVA sensitivity factor has no configured report coordinate")
    return f"{label.ore_type}/{label.name}/{label.index}/{coordinate}"


def factor_name(shift) -> str:
    return _factor_name(shift)


def scenario_factor_name(key, shifts) -> str:
    if key is None:
        return ""
    try:
        return factor_name(shifts[key])
    except KeyError as exc:
        raise UnsupportedInputError("XVA sensitivity scenario has an unresolved factor") from exc


def _scenario_state_columns(scenario, shifts, base_values, currency, aligned_vol_keys):
    if scenario.factor is None:
        return ("Base", "false", "", "0.00000000", "", "0.00000000", currency)
    shift = shifts[scenario.factor]
    actual = abs(scenario.factor_values[scenario.factor] - base_values[scenario.factor])
    return (scenario.direction.capitalize(), "false", _factor_name(shift),
            f"{report_shift_size(shift, actual, aligned_vol_keys):.8f}",
            "", "0.00000000", currency)


def build_classic_xva_sensitivity_stacks(base_xva, result, cached, valuation_runs, shifts,
                                         base_values, aligned_vol_keys):
    """Serialize native base and one-factor XVA/exposure state stacks."""
    allocation_method, _ = read_allocation_controls(base_xva.source.assembly.entrypoint)
    if allocation_method != "None":
        raise UnsupportedInputError(
            "classic XVA sensitivity state stacks require allocationMethod=None")
    base_reports = render_original_exposure_linear_lgm_reports(base_xva)
    stack_rows: dict[str, list[tuple[str, ...]]] = {
        filename: [] for filename in base_reports
        if filename == "xva.csv" or filename.startswith(("exposure_trade_", "exposure_nettingset_"))
    }
    if not stack_rows:
        raise UnsupportedInputError("classic XVA sensitivity base reports are incomplete")
    for scenario in result.scenarios:
        valuation = cached[scenario.valuation_id]
        run = valuation_runs.get(scenario.valuation_id)
        state_reports = (render_original_exposure_linear_lgm_reports(run)
                         if run is not None else base_reports)
        prefix = _scenario_state_columns(scenario, shifts, base_values,
                                         result.reporting_currency, aligned_vol_keys)
        for filename in stack_rows:
            header, rows = _read_csv(state_reports[filename])
            if filename == "xva.csv" and run is None:
                mutable_rows = []
                for original in rows:
                    row = dict(original)
                    entity = XvaEntity(row["NettingSetId"], row["#TradeId"] or None)
                    values = valuation.values.get(entity)
                    if values is None:
                        raise UnsupportedInputError(
                            "classic XVA scenario stack is missing a computed entity")
                    for component in _VALUATION_COMPONENTS:
                        row[component] = f"{values[component]:.2f}"
                    if row["#TradeId"]:
                        row["AllocatedCVA"] = row["AllocatedDVA"] = "0.00"
                    else:
                        row["AllocatedCVA"] = f"{values['CVA']:.2f}"
                        row["AllocatedDVA"] = f"{values['DVA']:.2f}"
                    mutable_rows.append(row)
                rows = tuple(mutable_rows)
            stack_rows[filename].extend(tuple(prefix) + tuple(row[name] for name in header)
                                        for row in rows)
    reports = {}
    for filename, rows in stack_rows.items():
        header, _ = _read_csv(base_reports[filename])
        # ORE strips the source entity column's leading # in stacked reports.
        reports[filename] = _csv((*_STATE_COLUMNS, *(name.lstrip("#") for name in header)), rows)
    return reports


__all__ = ["build_classic_xva_sensitivity_stacks", "csv_row_count", "factor_name",
           "scenario_factor_name"]
