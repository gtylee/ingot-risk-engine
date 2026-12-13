"""Classic XVA sensitivity report adapter."""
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
from ingot.adapters.report_inputs.xva_sensitivity_report import (
    aligned_volatility_keys, report_shift_size,
)
from ingot.adapters.report_inputs.exposure_linear_xva_source_binding import _source_binding
from ingot.adapters.report_inputs.xva_sensitivity_credit_valuation import (
    base_valuation as _base_valuation,
    counterparty_survival_valuation as _counterparty_survival_valuation,
    require_classic_sensitivity_scope,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_credit_roles import (
    require_classic_xva_par_credit_roles,
    size_relative_credit_shifts_from_pricing_market,
)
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
from ingot.adapters.report_inputs.xva_sensitivity_stacks import (
    build_classic_xva_sensitivity_stacks, csv_row_count, factor_name as _factor_name,
    jacobian_rows as _jacobian_rows, ordered_scenarios as _native_scenario_order,
    render_classic_xva_sensitivity_state,
    scenario_factor_name as _scenario_factor_name,
)
from ingot.errors import UnsupportedInputError
from ingot.market_risk.xva_sensitivity import XvaEntity, reprice_xva_sensitivities
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.risk_factors import RiskFactorKey


_SENSITIVITY_COLUMNS = (
    "#NettingSetId", "TradeId", "IsPar", "Factor_1", "ShiftSize_1",
    "Factor_2", "ShiftSize_2", "Currency", "Base XVA", "Delta", "Gamma",
)
_SENSITIVITY_COMPONENTS = ("CVA", "DVA", "FBA", "FCA")
_FUNDING_COMPANIONS = (
    "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP",
)
_VALUATION_COMPONENTS = (*_SENSITIVITY_COMPONENTS, *_FUNDING_COMPANIONS)


def _csv(header, rows) -> str:
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


def sensitivity_row_exceeds_threshold(delta: float, gamma: float | None,
                                      threshold: float) -> bool:
    return abs(delta) > threshold or (gamma is not None and abs(gamma) > threshold)


def build_classic_xva_sensitivity_cli_reports(
    ore_xml: str | Path, *, calibrated_source=None, base_xva=None,
) -> tuple[dict[str, str], tuple[dict[str, object], ...]]:
    """Revalue the requested zero-space XVA states on common native draws."""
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
    sensitivity = replace(sensitivity, shifts=size_relative_credit_shifts_from_pricing_market(
        assembly, sensitivity, market))
    par_requested = request.parameter("parSensitivity", "N").strip().casefold() in {
        "y", "yes", "true", "1"}
    jacobian_requested = par_requested and request.parameter("outputJacobi", "N").strip().casefold() in {
        "y", "yes", "true", "1"}
    if par_requested or jacobian_requested:
        require_classic_xva_par_credit_roles(assembly, sensitivity)
    aligned_vol_keys = aligned_volatility_keys(assembly, sensitivity)
    base_xva = base_xva or build_classic_xva_sensitivity_base(
        entrypoint, calibrated_source=calibrated)
    require_classic_sensitivity_scope(base_xva, sensitivity.shifts)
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
    scenario_reports = {}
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
            scenario_reports[result.valuation_id] = render_classic_xva_sensitivity_state(xva)
        cached[result.valuation_id] = result
        return result

    result = reprice_xva_sensitivities(
        shifts=sensitivity.shifts, base_values=market.base_values,
        compute_gamma=definitions.compute_gamma, evaluate=evaluate)
    scenario_values = {key: value.values for key, value in cached.items()}
    cached.clear()
    shifts = {item.key: item for item in sensitivity.shifts}
    threshold = float(request.parameter("outputSensitivityThreshold", "0"))
    # Repricing rows are ordered by configured factor, entity, then component.
    rows_by_component = {name: [] for name in _SENSITIVITY_COMPONENTS}
    expected_entities = tuple(
        [XvaEntity(net) for net in base_xva.adjustments_by_netting_set]
        + [XvaEntity(base_xva.assignments.netting_sets[
            base_xva.assignments.trade_ids.index(trade)], trade)
           for trade in base_xva.adjustments_by_trade]
    )
    entity_count = len(expected_entities)
    component_count = len(_VALUATION_COMPONENTS)
    if len(result.rows) != len(sensitivity.shifts) * entity_count * component_count:
        raise UnsupportedInputError(
            "XVA sensitivity result does not preserve every configured factor, entity and component")
    expected_layout = tuple((entity, component) for entity in expected_entities
                            for component in _VALUATION_COMPONENTS)
    for factor_index in range(len(sensitivity.shifts)):
        start = factor_index * len(expected_layout)
        layout = tuple((row.entity, row.component)
                       for row in result.rows[start:start + len(expected_layout)])
        if layout != expected_layout:
            raise UnsupportedInputError(
                "XVA sensitivity result changed configured factor, entity or component ordering")
    rows_by_entity_factor = {}
    for index, row in enumerate(result.rows):
        if row.component not in _VALUATION_COMPONENTS:
            raise UnsupportedInputError("XVA sensitivity returned an unsupported component")
        if row.delta_pnl is None:
            raise UnsupportedInputError("computed XVA sensitivity component has no delta")
        factor_index = index // (entity_count * component_count)
        key = sensitivity.shifts[factor_index].key
        rows_by_entity_factor[(row.entity, row.component, key)] = row
    report_entities = tuple(
        [XvaEntity(base_xva.assignments.netting_sets[index], trade)
         for index, trade in enumerate(base_xva.assignments.trade_ids)]
        + [XvaEntity(net) for net in base_xva.adjustments_by_netting_set]
    )
    for entity in report_entities:
        for shift in sensitivity.shifts:
            for component in _SENSITIVITY_COMPONENTS:
                row = rows_by_entity_factor.get((entity, component, shift.key))
                if row is None:
                    raise UnsupportedInputError("XVA sensitivity report omitted an entity factor component")
                if not sensitivity_row_exceeds_threshold(
                        row.delta_pnl, row.gamma_pnl, threshold):
                    continue
                delta_text = f"{row.delta_pnl:.2f}"
                gamma_text = ("#N/A" if row.gamma_pnl is None else f"{row.gamma_pnl:.2f}")
                if delta_text == "-0.00":
                    delta_text = "0.00"
                if gamma_text == "-0.00":
                    gamma_text = "0.00"
                rows_by_component[component].append((
                    row.entity.netting_set_id, row.entity.trade_id or "", "false",
                    _factor_name(shift), f"{report_shift_size(shift, row.actual_shift, aligned_vol_keys):.6f}",
                    "", "0.000000",
                    result.reporting_currency, f"{row.base_value:.2f}", delta_text, gamma_text))
    scenario_rows = []
    ordered_scenarios = _native_scenario_order(result.scenarios, shifts)
    for scenario in ordered_scenarios:
        values = scenario_values[scenario.valuation_id]
        for entity, components in values.items():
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
    stack_reports = build_classic_xva_sensitivity_stacks(
        base_xva, result, scenario_values, scenario_reports, shifts,
        market.base_values, aligned_vol_keys)
    reports.update(stack_reports)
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
    artifacts.append({"name": "xva_sensitivity_state_stacks", "analytic": "xvaSensitivity",
                      "requested": True, "status": "COMPLETE",
                      "output_files": tuple(stack_reports),
                      "row_count": sum(csv_row_count(value) for value in stack_reports.values()),
                      "blockers": (),
                      "scope": "native base and one-factor exposure/XVA state stacks"})
    if par_requested or jacobian_requested:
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
        par_rows_by_component = {name: [] for name in _SENSITIVITY_COMPONENTS}
        entity_keys = report_entities
        for entity in entity_keys:
            for key_index, key in enumerate(rates_keys):
                for component in _SENSITIVITY_COMPONENTS:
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
                    if not abs(delta) > threshold:
                        continue
                    par_rows_by_component[component].append((
                        entity.netting_set_id, entity.trade_id or "", "true",
                        _factor_name(factor_shift), f"{factor_shift.size:.6f}",
                        "", "0.000000", result.reporting_currency,
                        f"{row.base_value:.4f}", f"{delta:.4f}", "#N/A"))
        for entity in entity_keys:
            for shift in sensitivity.shifts:
                if shift.key in rates_keys:
                    continue
                for component in _SENSITIVITY_COMPONENTS:
                    row = raw_by_entity.get((entity, shift.key, component))
                    if row is None or row.delta_pnl is None:
                        raise UnsupportedInputError(
                            "XVA par output is missing a requested raw component sensitivity")
                    if not abs(row.delta_pnl) > threshold:
                        continue
                    par_rows_by_component[component].append((
                        entity.netting_set_id, entity.trade_id or "", "true",
                        _factor_name(shift),
                        f"{report_shift_size(shift, row.actual_shift, aligned_vol_keys):.6f}",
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
        scenario_par_rows = []
        for key_index, key in enumerate(rates_keys):
            shift = shifts[key]
            label = _factor_name(shift).rsplit("/", 1)[0]
            # ORE reports the configured one-sided par shock applied to the
            # base helper quote. The risk-factor bump used to build the
            # Jacobian is generally a different-sized raw market shock.
            scenario_par_rows.append((label, f"{diagnostic.base_quotes[key_index]:.12f}",
                                      f"{diagnostic.base_quotes[key_index] + shift.size:.12f}"))
        reports["scenario_par_rates.csv"] = _csv(
            ("#ParKey", "BaseParRate", "ScenarioParRate"), scenario_par_rows)
        artifacts.append({"name": "xva_sensitivity_scenario_par_rates",
                          "analytic": "xvaSensitivity", "requested": True,
                          "status": "COMPLETE", "output_files": ("scenario_par_rates.csv",),
                          "row_count": len(scenario_par_rows), "blockers": (),
                          "scope": "source-helper base and configured scenario par quotes"})
        if jacobian_requested:
            names = {shift.key: _factor_name(shift).rsplit("/", 1)[0]
                     for shift in sensitivity.shifts}
            labels = [names[key] for key in rates_keys]
            jacobi_rows, inverse_rows = _jacobian_rows(
                labels, jacobian, inverse, threshold)
            # Native ORE uses these fixed filenames and only writes them when
            # parSensitivity is enabled, regardless of the XML custom names.
            jacobi_file = "xva_sensi_jacobi.csv"
            inverse_file = "xva_sensi_jacobi_inverse.csv"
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


__all__ = ["build_classic_xva_sensitivity_cli_reports", "sensitivity_row_exceeds_threshold"]
