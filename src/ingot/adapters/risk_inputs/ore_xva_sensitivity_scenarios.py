"""Bind completed XVA curve scenarios to selected exposure market roles."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite, log
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_nodes import (
    CreditNodeGrid, shifted_credit_curve,
)
from ingot.adapters.risk_inputs.ore_offset_market import OreOffsetCurve
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.adapters.risk_inputs.ore_xva_sensitivity_vols import (
    apply_xva_volatility_scenario_to_assembly,
)


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _one(node, tag):
    values = node.findall(tag)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedInputError(f"sensitivity market requires one {tag} field")
    return (values[0].text or "").strip()

def apply_xva_offset_scenario_to_assembly(assembly, state):
    """Bind fine offset curves back to each selected ORE role and CCS fitter."""
    if (not isinstance(getattr(state, "role_curve_objects", None), Mapping)
            or not hasattr(state, "offsets")):
        raise TypeError("resolved XVA offset scenario state is required")
    roles = dict(assembly.roles)
    ccs_role_curves = dict(assembly.ccs_calibration_market.role_curve_objects)
    available_spots = dict(assembly.available_fx_spots)
    ccs_spots = dict(assembly.ccs_calibration_market.fx_spots)
    coarse_spots = state.coarse_market.market.fx_spots_asof
    for role_name, role in tuple(roles.items()):
        selected_spots = role.selector.objects.get("FxSpots")
        if selected_spots is None:
            continue
        role_spots = dict(role.fx_spots)
        changed = False
        for pair, reference in selected_spots.values.items():
            raw_pair = (pair[:3], pair[3:]) if len(pair) == 6 else None
            if raw_pair is None or raw_pair not in coarse_spots or reference not in available_spots:
                continue
            value = float(coarse_spots[raw_pair])
            if value == assembly.available_fx_spots[reference]:
                continue
            available_spots[reference] = value
            role_spots[pair] = value
            if reference in ccs_spots:
                ccs_spots[reference] = replace(ccs_spots[reference], value=value)
            changed = True
        if changed:
            roles[role_name] = replace(role, fx_spots=role_spots)
    for (role_name, section, market_key, reference), curve in state.role_curve_objects.items():
        role = roles.get(role_name)
        if role is None or role.selector.objects.get(section) is None:
            raise UnsupportedInputError("XVA offset curve lost its selected role identity")
        mapping = role.selector.objects[section].values
        if mapping.get(market_key) != reference:
            raise UnsupportedInputError("XVA offset curve differs from its selected role mapping")
        binding = (section, reference)
        existing = ccs_role_curves.get(binding)
        if existing is not None:
            dates = tuple(state.offsets.curve(
                role=section, market_key=market_key, object_reference=reference).dates)
            if any(abs(float(existing.discount(_qdate(day))) - float(curve.discount(_qdate(day)))) > 1e-10
                   for day in dates):
                raise UnsupportedInputError(
                    "one CCS role-bound curve reference resolves to conflicting XVA offsets")
            # All market roles that bind the same ORE object share one
            # materialized structure, preserving assembly object identity.
            curve = existing
        else:
            ccs_role_curves[binding] = curve
        if section == "DiscountingCurves":
            selected = dict(role.discount_curves)
            selected[market_key] = curve
            role = replace(role, discount_curves=selected)
        else:
            selected = dict(role.index_curves)
            selected[market_key] = curve
            role = replace(role, index_curves=selected)
        roles[role_name] = role
    ccs_market = replace(assembly.ccs_calibration_market, role_curve_objects=ccs_role_curves,
                         fx_spots=ccs_spots)
    return replace(assembly, roles=roles, available_fx_spots=available_spots,
                   ccs_calibration_market=ccs_market)



def build_xva_credit_scenario_curves(assembly, sensitivity, base_state, factor_values):
    """Apply configured average-hazard node changes on ORE's FlatZero grid."""
    shifts_by_name = {}
    for shift in sensitivity.shifts:
        if shift.key.kind == "SURVIVAL_PROBABILITY":
            shifts_by_name.setdefault(shift.key.qualifier, []).append(shift)
    if not shifts_by_name:
        return {}
    root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    qasof = _qdate(assembly.asof)
    curves = {}
    for name, shifts in shifts_by_name.items():
        reference = base_state.credit_reference[name]
        curve_id = reference.split("/")[-1]
        configs = [node for node in root.findall("./DefaultCurves/DefaultCurve")
                   if (node.findtext("CurveId") or "").strip() == curve_id]
        if len(configs) != 1:
            raise UnsupportedInputError("XVA survival factor differs from selected default curve config")
        clock = day_counter((configs[0].findtext("DayCounter") or "").strip())
        tenors = tuple(shift.key.coordinate_value("pillar") for shift in shifts)
        qdates = tuple(qasof + ql.Period(tenor) for tenor in tenors)
        times = tuple(float(clock.yearFraction(qasof, day)) for day in qdates)
        if any(t <= 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise UnsupportedInputError("XVA survival factor pillars are not increasing")
        averages = tuple(float(base_state.base_values[shift.key]) for shift in shifts)
        grid = CreditNodeGrid(name, assembly.asof, tenors,
                              (qasof, *qdates), times, averages, clock,
                              float(base_state.credit_recovery[name]))
        changes = {shift.key: float(factor_values[shift.key]) - base_state.base_values[shift.key]
                   for shift in shifts}
        bumped = shifted_credit_curve(grid, tuple(shifts), changes)
        source_values = base_state.credit_survival[name]
        ratios = tuple(
            float(bumped.survivalProbability(day, True)) / float(source_values[day.to_date()])
            for day in grid.dates
        )
        curves[reference] = OreOffsetCurve(
            "DefaultCurves", name, reference, "survival",
            tuple(day.to_date() for day in grid.dates),
            (0.0, *times), tuple(0.0 if index == 0 else log(value)
                                 for index, value in enumerate(ratios)),
        )
    return curves


def build_xva_credit_scenario_survival(assembly, sensitivity, base_state, factor_values, dates):
    """Apply credit ratio offsets to fresh source survival on XVA closeout dates."""
    offsets = build_xva_credit_scenario_curves(
        assembly, sensitivity, base_state, factor_values)
    if not offsets:
        return {}
    names = tuple(sorted({shift.key.qualifier for shift in sensitivity.shifts
                          if shift.key.kind == "SURVIVAL_PROBABILITY"}))
    base, _recovery, references, _digest = build_selected_ccs_credit(
        assembly, names, dates, market_role="simulation")
    config = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    qasof = _qdate(assembly.asof)
    result = {}
    for name in names:
        reference = references[name]
        offset = offsets[reference]
        curve_id = reference.split("/")[-1]
        node = next((item for item in config.findall("./DefaultCurves/DefaultCurve")
                     if (item.findtext("CurveId") or "").strip() == curve_id), None)
        if node is None:
            raise UnsupportedInputError("XVA credit offset lost its source day counter")
        clock = day_counter((node.findtext("DayCounter") or "").strip())
        times = tuple(float(clock.yearFraction(qasof, _qdate(day))) for day in dates)
        result[reference] = tuple(
            float(value) * offset.ratio_at(time)
            for value, time in zip(base[reference], times, strict=True)
        )
    return result


def configured_xva_zero_space_states(sensitivity, base_values):
    """Return base plus configured one-factor zero-space states in source order."""
    if set(base_values) != {shift.key for shift in sensitivity.shifts}:
        raise UnsupportedInputError("XVA state base does not match selected factor axes")
    states = [("Base", dict(base_values), None, None)]
    for shift in sensitivity.shifts:
        directions = (("Up", 1.0), ("Down", -1.0)) if shift.scheme == "central" else (
            (("Down", -1.0),) if shift.scheme == "backward" else (("Up", 1.0),))
        base = float(base_values[shift.key])
        amount = shift.size * (abs(base) if shift.kind == "relative" else 1.0)
        if shift.kind == "relative" and base == 0.0:
            raise UnsupportedInputError("relative XVA state requires a nonzero source base factor")
        for label, sign in directions:
            values = dict(base_values)
            values[shift.key] = base + sign * amount
            if not isfinite(values[shift.key]):
                raise UnsupportedInputError("XVA state contains a nonfinite factor value")
            states.append((f"{shift.key.kind}:{shift.key.qualifier}:{shift.key.coordinate}:{label}",
                           values, shift, label))
    return tuple(states)


__all__ = ["apply_xva_offset_scenario_to_assembly",
           "apply_xva_volatility_scenario_to_assembly", "build_xva_credit_scenario_curves",
           "build_xva_credit_scenario_survival",
           "configured_xva_zero_space_states"]
