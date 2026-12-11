"""Public source-bound classic XVA sensitivity report adapter."""
from __future__ import annotations

import csv
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np

from ingot.adapters.report_inputs.exposure_linear_xva_sensitivity_base import (
    build_classic_xva_sensitivity_base,
)
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_xva_source_binding import _source_binding
from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_market import (
    apply_xva_offset_scenario_to_assembly, build_xva_offset_scenario_state,
    build_xva_sensitivity_market,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity_par import (
    build_xva_par_jacobian_diagnostic,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity_scenarios import (
    apply_xva_volatility_scenario_to_assembly, build_xva_credit_scenario_survival,
)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    build_exposure_linear_calibrated_run,
)
from ingot.errors import UnsupportedInputError
from ingot.exposure import compute_cva_dva
from ingot.market_risk.xva_sensitivity import (
    XvaEntity, XvaScenarioValuation, reprice_xva_sensitivities,
)
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.risk_factors import RiskFactorKey


_SENSITIVITY_COLUMNS = (
    "#NettingSetId", "TradeId", "IsPar", "Factor_1", "ShiftSize_1",
    "Factor_2", "ShiftSize_2", "Currency", "Base XVA", "Delta", "Gamma",
)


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


def _report_shift_size(shift, actual_shift: float) -> float:
    """Match ORE's classic XVA detail-report shift-size field.

    Pinned ORE's XvaSensitivityAnalyticImpl::createDetailReport reads this
    field from the scenario-generator shift-size map. That map omits the two
    volatility factor families, so their native report field is zero even
    though the scenario has a nonzero realized move.
    """
    if shift.key.kind in {"SWAPTION_VOLATILITY", "FX_VOLATILITY"}:
        return 0.0
    return actual_shift


def _scenario_factor_name(key, shifts) -> str:
    if key is None:
        return ""
    try:
        return _factor_name(shifts[key])
    except KeyError as exc:
        raise UnsupportedInputError("XVA sensitivity scenario has an unresolved factor") from exc


def _csv(header, rows) -> str:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


def _jacobian_rows(labels, jacobian, inverse, threshold):
    jacobi_rows = [
        (labels[column], labels[row], f"{jacobian[row, column]:.12f}")
        for row in range(len(labels)) for column in range(len(labels))
        if abs(jacobian[row, column]) >= threshold
    ]
    inverse_rows = [
        (labels[column], labels[row], f"{inverse[row, column]:.12f}")
        for row in range(len(labels)) for column in range(len(labels))
        if abs(inverse[row, column]) >= threshold
    ]
    return jacobi_rows, inverse_rows


def _base_valuation(run, draws_id: str) -> XvaScenarioValuation:
    values = {}
    for net, result in run.adjustments_by_netting_set.items():
        values[XvaEntity(net)] = {"CVA": result.cva, "DVA": result.dva}
    for trade, result in run.adjustments_by_trade.items():
        net = run.assignments.netting_sets[run.assignments.trade_ids.index(trade)]
        values[XvaEntity(net, trade)] = {"CVA": result.cva, "DVA": result.dva}
    paths = run.raw_cube.path_ids
    valuation_id = sha256(repr((run.source.assembly.entrypoint, run.raw_cube.identity,
                                tuple((str(k), tuple(sorted(v.items())))
                                      for k, v in values.items()))).encode()).hexdigest()
    return XvaScenarioValuation(valuation_id, draws_id, paths, run.raw_cube.currency, values)


def _counterparty_survival_valuation(run, survival_overrides, draws_id: str):
    """Reintegrate static CVA/DVA over immutable profiles for CP-only shocks."""
    if run.active_exposure_by_netting_set:
        return None
    assembly = run.source.assembly
    params, _bindings, _expired, counterparties, _path, _digest, active_terms = _source_binding(
        run.source, allow_sensitivity_base=True)
    if active_terms or params.get("dynamicCredit", "N") != "N":
        return None
    own = params.get("dvaName", "")
    obligors = tuple(sorted({*counterparties.values(), *([own] if own else [])}))
    _base, _recovery, references, _credit_digest = build_selected_ccs_credit(
        assembly, obligors, run.raw_cube.dates)
    values = {}
    for net, profile in run.profiles_by_netting_set.items():
        old_credit = run.credit_by_netting_set[net]
        reference = references[counterparties[net]]
        survival = survival_overrides.get(reference, old_credit.counterparty_survival)
        credit = replace(old_credit, counterparty_survival=survival)
        result = compute_cva_dva(profile, credit)
        values[XvaEntity(net)] = {"CVA": result.cva, "DVA": result.dva}
    for trade, profile in run.profiles_by_trade.items():
        net = run.assignments.netting_sets[run.assignments.trade_ids.index(trade)]
        result = compute_cva_dva(profile, replace(
                run.credit_by_netting_set[net],
                counterparty_survival=survival_overrides.get(
                    references[counterparties[net]],
                    run.credit_by_netting_set[net].counterparty_survival)))
        values[XvaEntity(net, trade)] = {"CVA": result.cva, "DVA": result.dva}
    valuation_id = sha256(repr((run.raw_cube.identity, tuple(sorted(survival_overrides.items())),
                                tuple((str(key), tuple(sorted(row.items())))
                                      for key, row in values.items()))).encode()).hexdigest()
    return XvaScenarioValuation(valuation_id, draws_id, run.raw_cube.path_ids,
                                run.raw_cube.currency, values)


def build_classic_xva_sensitivity_cli_reports(
    ore_xml: str | Path, *, calibrated_source=None, base_xva=None,
) -> tuple[dict[str, str], tuple[dict[str, object], ...]]:
    """Revalue the requested zero-space XVA states on common native draws.

    Par conversion is deliberately reported as partial until the configured
    source-helper matrix is proven against every requested par bucket.
    """
    entrypoint = Path(ore_xml).resolve()
    calibrated = calibrated_source or build_exposure_linear_calibrated_run(entrypoint)
    assembly = calibrated.assembly
    request = assembly.report_request.active_by_name.get("xvaSensitivity")
    if request is None:
        raise UnsupportedInputError("active xvaSensitivity analytic is required")
    assembly.assert_sources_unchanged()
    definitions_path = assembly.source_files.get("xvaSensitivityConfigFile")
    if definitions_path is None or not definitions_path.is_file():
        raise UnsupportedInputError("xvaSensitivity source definitions must be a local input file")
    definitions = parse_sensitivity_xml(definitions_path)
    sensitivity = resolve_xva_sensitivity(
        definitions, assembly, base_currency=assembly.report_request.base_currency or "")
    market = build_xva_sensitivity_market(assembly, sensitivity)
    base_xva = base_xva or build_classic_xva_sensitivity_base(
        entrypoint, calibrated_source=calibrated)
    fine_dates = calibrated.calibrated_run.generated_paths.scenarios.grid.calendar_dates
    closeout_dates = base_xva.raw_cube.dates
    draws_id = sha256(repr((
        calibrated.calibrated_run.generated_paths.stream_seed,
        calibrated.calibrated_run.generated_paths.stream_algorithm,
        calibrated.calibrated_run.generated_paths.full_factor_order,
        calibrated.calibrated_run.generated_paths.scenarios.path_ids,
        calibrated.assembly.simulation_source.source_sha256,
    )).encode()).hexdigest()
    cached = {}
    _params, _bindings, _expired, counterparty_by_net, _path, _digest, _active_terms = _source_binding(
        base_xva.source, allow_sensitivity_base=True)
    counterparty_names = frozenset(counterparty_by_net.values())

    def evaluate(values):
        if set(values) != set(market.base_values):
            raise UnsupportedInputError("XVA sensitivity state differs from the configured source axes")
        if all(values[key] == market.base_values[key] for key in values):
            xva = base_xva
            result = _base_valuation(xva, draws_id)
        else:
            changed = tuple(key for key in values if values[key] != market.base_values[key])
            pure_counterparty_survival = bool(changed) and all(
                key.kind == "SURVIVAL_PROBABILITY" and key.qualifier in counterparty_names
                for key in changed)
            if pure_counterparty_survival and not _active_terms:
                survival = build_xva_credit_scenario_survival(
                    assembly, sensitivity, market, values, closeout_dates)
                result = _counterparty_survival_valuation(base_xva, survival, draws_id)
                if result is not None:
                    cached[result.valuation_id] = result
                    return result
            state = build_xva_offset_scenario_state(
                assembly, sensitivity, market, values, fine_dates=fine_dates)
            shocked = apply_xva_offset_scenario_to_assembly(assembly, state)
            shocked = apply_xva_volatility_scenario_to_assembly(shocked, sensitivity, values)
            survival = build_xva_credit_scenario_survival(
                assembly, sensitivity, market, values, closeout_dates)
            calibrated_state = build_exposure_linear_calibrated_run(
                entrypoint, assembly_override=shocked)
            xva = build_classic_xva_sensitivity_base(
                entrypoint, calibrated_source=calibrated_state,
                credit_survival_overrides=survival,
                include_closeout_marks=bool(_active_terms))
            result = _base_valuation(xva, draws_id)
        cached[result.valuation_id] = result
        return result

    result = reprice_xva_sensitivities(
        shifts=sensitivity.shifts, base_values=market.base_values,
        compute_gamma=definitions.compute_gamma, evaluate=evaluate)
    shifts = {item.key: item for item in sensitivity.shifts}
    threshold = float(request.parameter("outputSensitivityThreshold", "0"))
    # Repricing rows are ordered by configured factor, entity, then component.
    rows_by_component = {"CVA": [], "DVA": []}
    expected_entities = tuple(
        [XvaEntity(net) for net in base_xva.adjustments_by_netting_set]
        + [XvaEntity(base_xva.assignments.netting_sets[
            base_xva.assignments.trade_ids.index(trade)], trade)
           for trade in base_xva.adjustments_by_trade]
    )
    entity_count = len(expected_entities)
    component_count = 2
    if len(result.rows) != len(sensitivity.shifts) * entity_count * component_count:
        raise UnsupportedInputError(
            "XVA sensitivity result does not preserve every configured factor, entity and CVA/DVA component")
    expected_layout = tuple((entity, component) for entity in expected_entities
                            for component in rows_by_component)
    for factor_index in range(len(sensitivity.shifts)):
        start = factor_index * len(expected_layout)
        layout = tuple((row.entity, row.component)
                       for row in result.rows[start:start + len(expected_layout)])
        if layout != expected_layout:
            raise UnsupportedInputError(
                "XVA sensitivity result changed configured factor, entity or component ordering")
    for index, row in enumerate(result.rows):
        if row.component not in rows_by_component:
            raise UnsupportedInputError("XVA sensitivity returned an unsupported component")
        if row.delta_pnl is None:
            raise UnsupportedInputError("computed XVA sensitivity component has no delta")
        if abs(row.delta_pnl) < threshold:
            continue
        key = sensitivity.shifts[index // (entity_count * component_count)].key
        shift = shifts[key]
        rows_by_component[row.component].append((
            row.entity.netting_set_id, row.entity.trade_id or "", "false",
            _factor_name(shift), f"{_report_shift_size(shift, row.actual_shift):.6f}",
            "", "0.000000",
            result.reporting_currency, f"{row.base_value:.2f}", f"{row.delta_pnl:.2f}",
            "#N/A" if row.gamma_pnl is None else f"{row.gamma_pnl:.2f}"))
    scenario_rows = []
    for scenario in result.scenarios:
        valuation = cached[scenario.valuation_id]
        for entity, components in valuation.values.items():
            for component, value in components.items():
                scenario_rows.append((scenario.direction,
                                      _scenario_factor_name(scenario.factor, shifts),
                                      entity.netting_set_id, entity.trade_id or "",
                                      result.reporting_currency, component, f"{value:.10f}"))
    reports = {f"xva_zero_sensitivity_{name.casefold()}.csv":
               _csv(_SENSITIVITY_COLUMNS, component_rows)
               for name, component_rows in rows_by_component.items()}
    reports["xva_zero_sensitivity_scenarios.csv"] = _csv(
        ("State", "Factor", "NettingSetId", "TradeId", "Currency", "Component", "Value"),
        scenario_rows)
    artifacts = [{"name": f"xva_zero_sensitivity_{name.casefold()}", "analytic": "xvaSensitivity",
                  "requested": True, "status": "COMPLETE",
                  "output_files": (f"xva_zero_sensitivity_{name.casefold()}.csv",),
                  "row_count": len(component_rows), "blockers": (),
                  "scope": f"common-draw source-bound {name} zero-space sensitivity"}
                 for name, component_rows in rows_by_component.items()]
    artifacts.append(
                 {"name": "xva_sensitivity_scenarios", "analytic": "xvaSensitivity",
                  "requested": False, "status": "COMPLETE",
                  "output_files": ("xva_zero_sensitivity_scenarios.csv",),
                  "row_count": len(scenario_rows), "blockers": (),
                  "scope": "one base and configured one-factor states"})
    par_requested = request.parameter("parSensitivity", "N").strip().casefold() in {
        "y", "yes", "true", "1"}
    if par_requested or request.parameter("outputJacobi", "N").strip().casefold() in {
            "y", "yes", "true", "1"}:
        diagnostic = build_xva_par_jacobian_diagnostic(
            assembly, sensitivity, market, fine_dates=fine_dates,
            base_currency=result.reporting_currency)
        jacobian = np.asarray(diagnostic.values, dtype=float)
        inverse = np.linalg.inv(jacobian)
        rates_keys = diagnostic.keys
        raw_by_entity = {}
        for index, row in enumerate(result.rows):
            factor_index = index // (entity_count * component_count)
            raw_by_entity[(row.entity, sensitivity.shifts[factor_index].key,
                           row.component)] = row
        par_rows_by_component = {"CVA": [], "DVA": []}
        entity_keys = tuple(dict.fromkeys(row.entity for row in result.rows))
        for key_index, key in enumerate(rates_keys):
            for entity in entity_keys:
                for component in rows_by_component:
                    row = raw_by_entity.get((entity, key, component))
                    if row is None or row.delta_pnl is None:
                        raise UnsupportedInputError(
                            "XVA par conversion is missing a requested raw component sensitivity")
                    raw_deltas = []
                    for raw_index, raw_key in enumerate(rates_keys):
                        raw_row = raw_by_entity.get((entity, raw_key, component))
                        if raw_row is None or raw_row.delta_pnl is None:
                            raise UnsupportedInputError(
                                "XVA par conversion is missing a configured raw factor sensitivity")
                        raw_deltas.append(raw_row.delta_pnl * inverse[key_index, raw_index])
                    delta = sum(raw_deltas)
                    factor_shift = shifts[key]
                    if abs(delta) < threshold:
                        continue
                    par_rows_by_component[component].append((
                        entity.netting_set_id, entity.trade_id or "", "true",
                        _factor_name(factor_shift), f"{factor_shift.size:.6f}",
                        "", "0.000000", result.reporting_currency,
                        f"{row.base_value:.4f}", f"{delta:.4f}", "#N/A"))
        for shift in sensitivity.shifts:
            if shift.key in rates_keys:
                continue
            for entity in entity_keys:
                for component in rows_by_component:
                    row = raw_by_entity.get((entity, shift.key, component))
                    if row is None or row.delta_pnl is None:
                        raise UnsupportedInputError(
                            "XVA par output is missing a requested raw component sensitivity")
                    if abs(row.delta_pnl) < threshold:
                        continue
                    par_rows_by_component[component].append((
                        entity.netting_set_id, entity.trade_id or "", "true",
                        _factor_name(shift),
                        f"{_report_shift_size(shift, row.actual_shift):.6f}",
                        "", "0.000000",
                        result.reporting_currency, f"{row.base_value:.4f}",
                        f"{row.delta_pnl:.4f}", "#N/A"))
        reports.update({f"xva_par_sensitivity_{name.casefold()}.csv":
                        _csv(_SENSITIVITY_COLUMNS, component_rows)
                        for name, component_rows in par_rows_by_component.items()})
        artifacts.extend({"name": f"xva_par_sensitivity_{name.casefold()}",
                          "analytic": "xvaSensitivity", "requested": par_requested,
                          "status": "COMPLETE",
                          "output_files": (f"xva_par_sensitivity_{name.casefold()}.csv",),
                          "row_count": len(component_rows), "blockers": (),
                          "scope": f"source-helper par Jacobian conversion for {name} plus unconverted spot and volatility factors"}
                         for name, component_rows in par_rows_by_component.items())
        if request.parameter("outputJacobi", "N").strip().casefold() in {
                "y", "yes", "true", "1"}:
            names = {shift.key: _factor_name(shift).rsplit("/", 1)[0]
                     for shift in sensitivity.shifts}
            labels = [names[key] for key in rates_keys]
            jacobi_rows, inverse_rows = _jacobian_rows(
                labels, jacobian, inverse, threshold)
            jacobi_file = request.parameter("jacobiOutputFile", "xva_sensi_jacobi.csv")
            inverse_file = request.parameter(
                "jacobiInverseOutputFile", "xva_sensi_jacobi_inverse.csv")
            reports[jacobi_file] = _csv(
                ("#ParFactor", "RawFactor", "ParSensitivity"), jacobi_rows)
            reports[inverse_file] = _csv(
                ("#RawFactor(z)", "ParFactor(c)", "dz/dc"), inverse_rows)
            artifacts.append({"name": "xva_sensitivity_jacobian", "analytic": "xvaSensitivity",
                              "requested": True, "status": "COMPLETE",
                              "output_files": (jacobi_file, inverse_file),
                              "row_count": len(jacobi_rows) + len(inverse_rows),
                              "blockers": (), "condition_number": diagnostic.condition})
    return reports, tuple(artifacts)


__all__ = ["build_classic_xva_sensitivity_cli_reports"]
