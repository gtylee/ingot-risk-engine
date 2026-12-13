"""Native-shaped scenario stacks for classic XVA sensitivity reports."""
from __future__ import annotations

import csv
from io import StringIO

import numpy as np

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


def sensitivity_row_exceeds_threshold(delta: float, gamma: float | None,
                                      threshold: float) -> bool:
    return abs(delta) > threshold or (gamma is not None and abs(gamma) > threshold)


def jacobian_rows(labels, jacobian, inverse, threshold):
    upper = [
        (labels[column], labels[row], f"{jacobian[row, column]:.12f}")
        for row in range(len(labels)) for column in range(len(labels))
        if abs(jacobian[row, column]) > threshold
    ]
    inverse_rows = [
        (labels[column], labels[row], f"{inverse[row, column]:.12f}")
        for row in range(len(labels)) for column in range(len(labels))
        if abs(inverse[row, column]) > threshold
    ]
    return upper, inverse_rows


def csv_text(header, rows) -> str:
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


def _numeric_label_index(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    text = str(value)
    if text.isdecimal():
        return (0, int(text))
    return (1, text.casefold())


def ordered_report_shifts(shifts):
    """Order rendered factors by ORE type/name and numeric pillar index."""
    return tuple(sorted(shifts, key=lambda shift: (
        shift.label.ore_type.casefold(), shift.label.name.casefold(),
        _numeric_label_index(shift.label.index))))


def ordered_report_key_indices(keys, shifts):
    """Return source-axis indices in native rendered factor order."""
    key_positions = {key: index for index, key in enumerate(keys)}
    if len(key_positions) != len(keys):
        raise UnsupportedInputError("XVA report factor axes contain duplicate keys")
    report_shifts = ordered_report_shifts(
        tuple(shift for shift in shifts if shift.key in key_positions))
    if len(report_shifts) != len(keys):
        raise UnsupportedInputError("XVA report factor axis has an unresolved factor")
    return tuple(key_positions[shift.key] for shift in report_shifts)


def render_par_factor_side_reports(diagnostic, shifts, jacobian, inverse, threshold,
                                   *, include_jacobian):
    keys = diagnostic.keys
    indices = ordered_report_key_indices(keys, shifts)
    ordered_keys = tuple(keys[index] for index in indices)
    by_key = {shift.key: shift for shift in shifts}
    scenario_rows = []
    for index, key in zip(indices, ordered_keys):
        shift = by_key[key]
        label = factor_name(shift).rsplit("/", 1)[0]
        scenario_rows.append((label, f"{diagnostic.base_quotes[index]:.12f}",
                              f"{diagnostic.base_quotes[index] + shift.size:.12f}"))
    reports = {"scenario_par_rates.csv": csv_text(
        ("#ParKey", "BaseParRate", "ScenarioParRate"), scenario_rows)}
    jacobian_row_count = 0
    if include_jacobian:
        labels = [factor_name(by_key[key]).rsplit("/", 1)[0] for key in ordered_keys]
        ordered_jacobian = jacobian[np.ix_(indices, indices)]
        ordered_inverse = inverse[np.ix_(indices, indices)]
        jacobi_rows, inverse_rows = jacobian_rows(
            labels, ordered_jacobian, ordered_inverse, threshold)
        reports["xva_sensi_jacobi.csv"] = csv_text(
            ("#ParFactor", "RawFactor", "ParSensitivity"), jacobi_rows)
        reports["xva_sensi_jacobi_inverse.csv"] = csv_text(
            ("#RawFactor(z)", "ParFactor(c)", "dz/dc"), inverse_rows)
        jacobian_row_count = len(jacobi_rows) + len(inverse_rows)
    return reports, len(scenario_rows), jacobian_row_count


def ordered_report_entities(entities):
    """Native sensitivity rows list trades first, then netting sets."""
    return tuple(sorted(entities, key=lambda entity: (
        entity.trade_id is None,
        (entity.trade_id or entity.netting_set_id).casefold(),
        entity.netting_set_id.casefold())))


def ordered_scenarios(scenarios, shifts):
    report_shifts = ordered_report_shifts(shifts.values())
    factor_order = {shift.key: index for index, shift in enumerate(report_shifts)}
    direction_order = {"up": 0, "down": 1}
    return tuple(sorted(
        scenarios,
        key=lambda item: ((0, -1, -1) if item.factor is None else
                          (1, direction_order.get(item.direction.casefold(), 2),
                           factor_order[item.factor]))))


def _scenario_state_columns(scenario, shifts, base_values, currency, aligned_vol_keys):
    if scenario.factor is None:
        return ("Base", "false", "", "0.00000000", "", "0.00000000", currency)
    shift = shifts[scenario.factor]
    actual = abs(scenario.factor_values[scenario.factor] - base_values[scenario.factor])
    return (scenario.direction.capitalize(), "false", _factor_name(shift),
            f"{report_shift_size(shift, actual, aligned_vol_keys):.8f}",
            "", "0.00000000", currency)


def render_classic_xva_sensitivity_state(run):
    reports = render_original_exposure_linear_lgm_reports(run)
    return {name: text for name, text in reports.items()
            if name == "xva.csv" or name.startswith(("exposure_trade_", "exposure_nettingset_"))}


def build_classic_xva_sensitivity_stacks(base_xva, result, scenario_values, valuation_reports, shifts,
                                         base_values, aligned_vol_keys):
    """Serialize native base and one-factor XVA/exposure state stacks."""
    allocation_method, _ = read_allocation_controls(base_xva.source.assembly.entrypoint)
    if allocation_method != "None":
        raise UnsupportedInputError(
            "classic XVA sensitivity state stacks require allocationMethod=None")
    base_reports = render_classic_xva_sensitivity_state(base_xva)
    stack_rows: dict[str, list[tuple[str, ...]]] = {filename: [] for filename in base_reports}
    if not stack_rows:
        raise UnsupportedInputError("classic XVA sensitivity base reports are incomplete")
    for scenario in ordered_scenarios(result.scenarios, shifts):
        values = scenario_values[scenario.valuation_id]
        has_full_state = scenario.valuation_id in valuation_reports
        state_reports = valuation_reports.get(scenario.valuation_id, base_reports)
        prefix = _scenario_state_columns(scenario, shifts, base_values,
                                         result.reporting_currency, aligned_vol_keys)
        for filename in stack_rows:
            header, rows = _read_csv(state_reports[filename])
            if filename == "xva.csv" and not has_full_state:
                mutable_rows = []
                for original in rows:
                    row = dict(original)
                    entity = XvaEntity(row["NettingSetId"], row["#TradeId"] or None)
                    components = values.get(entity)
                    if components is None:
                        raise UnsupportedInputError(
                            "classic XVA scenario stack is missing a computed entity")
                    for component in _VALUATION_COMPONENTS:
                        row[component] = f"{components[component]:.2f}"
                    if row["#TradeId"]:
                        row["AllocatedCVA"] = row["AllocatedDVA"] = "0.00"
                    else:
                        row["AllocatedCVA"] = f"{components['CVA']:.2f}"
                        row["AllocatedDVA"] = f"{components['DVA']:.2f}"
                    mutable_rows.append(row)
                rows = tuple(mutable_rows)
            stack_rows[filename].extend(tuple(prefix) + tuple(row[name] for name in header)
                                        for row in rows)
    reports = {}
    for filename, rows in stack_rows.items():
        header, _ = _read_csv(base_reports[filename])
        # ORE strips the source entity column's leading # in stacked reports.
        reports[filename] = csv_text((*_STATE_COLUMNS, *(name.lstrip("#") for name in header)), rows)
    return reports


__all__ = ["build_classic_xva_sensitivity_stacks", "csv_row_count", "factor_name",
           "jacobian_rows", "ordered_report_entities", "ordered_report_key_indices",
           "ordered_report_shifts", "render_par_factor_side_reports",
           "ordered_scenarios", "render_classic_xva_sensitivity_state",
           "scenario_factor_name", "sensitivity_row_exceeds_threshold", "csv_text"]
