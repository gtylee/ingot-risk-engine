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
from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_helper_coordinates
from ingot.adapters.risk_inputs.ore_xva_sensitivity_source import resolve_xva_sensitivity_market_file
from ingot.calibration.swaption_surface import build_swaption_matrix
from ingot.calibration.swaption_targets import surface_target_volatility
from ingot.market.ql_conventions import _bday, _day_counter
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _one(node, tag):
    values = node.findall(tag)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedInputError(f"sensitivity market requires one {tag} field")
    return (values[0].text or "").strip()


def _periods(node, tag):
    values = tuple(value.strip() for value in _one(node, tag).split(",") if value.strip())
    if not values or len(values) != len(set(values)):
        raise UnsupportedInputError(f"sensitivity market {tag} must be nonempty and unique")
    return values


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


def apply_xva_volatility_scenario_to_assembly(assembly, sensitivity, factor_values):
    """Rebuild calibration targets from the configured coarse ATM vol grid."""
    market = assembly.ccs_calibration_market
    if market is None or set(factor_values) != {shift.key for shift in sensitivity.shifts}:
        raise UnsupportedInputError("XVA volatility scenario differs from its selected market axes")
    market_root = ET.fromstring(resolve_xva_sensitivity_market_file(assembly).read_bytes())
    market_config = market_root.find("./Market")
    if market_config is None:
        raise UnsupportedInputError("xvaSensitivity market config has no Market block")
    config_root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    asof = ql.Date.from_date(assembly.asof)
    targets = {name: tuple(values) for name, values in market.target_surface_volatilities.items()}
    swap_surfaces = dict(market.swaption_surfaces)
    fx_surfaces = dict(market.fx_vol_surfaces)
    for shift in sensitivity.shifts:
        key = shift.key
        if key.kind not in {"SWAPTION_VOLATILITY", "FX_VOLATILITY"}:
            continue
        family = "IR" if key.kind == "SWAPTION_VOLATILITY" else "FX"
        section = "SwaptionVolatilities" if family == "IR" else "FxVolatilities"
        market_key = key.qualifier if family == "IR" else key.qualifier.replace("/", "")
        reference = assembly.roles["pricing"].selector.objects[section].values.get(market_key)
        if not reference:
            raise UnsupportedInputError("XVA volatility factor lost its selected market role")
        node_value = float(factor_values[key])
        if not isfinite(node_value) or node_value <= 0.0:
            raise UnsupportedInputError("XVA volatility scenario must remain positive")
        if family == "IR":
            node = market_config.find("./SwaptionVolatilities")
            if node is None or _one(node, "SimulateATMOnly").casefold() not in {"true", "y", "1"}:
                raise UnsupportedInputError("XVA swaption volatility grid must simulate ATM only")
            expiries, terms = _periods(node, "Expiries"), _periods(node, "Terms")
            expiry, term = key.coordinate_value("expiry"), key.coordinate_value("term")
            if expiry not in expiries or term not in terms:
                raise UnsupportedInputError("XVA swaption factor is absent from its configured market grid")
            surface = market.swaption_surfaces[reference]
            source_config = [item for item in config_root.findall(
                "./SwaptionVolatilities/SwaptionVolatility")
                if (item.findtext("CurveId") or "").strip() == surface.curve_id]
            if len(source_config) != 1:
                raise UnsupportedInputError("selected swaption surface config is missing or duplicated")
            # Sensitivity expiries/terms select a node on the source surface;
            # they do not replace that surface's dimensions. Rebuilding a
            # one-node surface here changes every calibration helper after
            # extrapolation, especially on lognormal USD surfaces.
            source_expiries = _periods(source_config[0], "OptionTenors")
            source_terms = _periods(source_config[0], "SwapTenors")
            if expiry not in source_expiries or term not in source_terms:
                raise UnsupportedInputError("XVA swaption node is absent from its selected source surface")
            bdc = _bday(_one(source_config[0], "BusinessDayConvention"))
            dc = _day_counter(_one(source_config[0], "DayCounter"))
            calendar = _calendar(_one(source_config[0], "Calendar"))
            matrix = [list(surface.quote_values[i * len(source_terms):(i + 1) * len(source_terms)])
                      for i in range(len(source_expiries))]
            i, j = source_expiries.index(expiry), source_terms.index(term)
            source_node = matrix[i][j]
            if node_value == source_node:
                continue
            relative_move = (node_value / source_node - 1.0
                             if shift.kind == "relative" else None)
            absolute_move = node_value - source_node
            matrix = [[(value * (1.0 + relative_move) if relative_move is not None
                        else value + absolute_move) for value in row] for row in matrix]
            if any(value <= 0.0 or not isfinite(value) for row in matrix for value in row):
                raise UnsupportedInputError("parallel XVA swaption volatility shift is invalid")
            bumped = build_swaption_matrix(
                asof=assembly.asof, calendar=calendar,
                business_day_convention=bdc, day_counter=dc,
                option_tenors=source_expiries, swap_tenors=source_terms,
                volatilities=tuple(tuple(row) for row in matrix),
                quote_type=surface.quote_type, flat_extrapolation=True,
                tenor_shifts=surface.shift_quote_values,
            )
            swap_surfaces[reference] = replace(surface, surface=bumped)
            for request in market.requests.requests:
                if request.family != "IR" or request.surface.object_reference != reference:
                    continue
                resolved = []
                for target in request.targets:
                    helper = resolve_helper_coordinates(target, surface, conventions, assembly.asof)
                    pillar = target.term.date if helper.dated_term else target.term.source
                    resolved.append(surface_target_volatility(bumped, helper, term=pillar))
                targets[request.factor] = tuple(resolved)
        else:
            node = market_config.find("./FxVolatilities")
            if node is None or _one(node, "Simulate").casefold() not in {"true", "y", "1"}:
                raise UnsupportedInputError("XVA FX volatility grid must be simulated")
            expiries = _periods(node, "Expiries")
            expiry = key.coordinate_value("expiry")
            if expiry not in expiries:
                raise UnsupportedInputError("XVA FX volatility factor is absent from its configured market grid")
            surface = market.fx_vol_surfaces[reference]
            source_expiries = tuple(key.split("/")[-2] for key in surface.quote_keys)
            if len(source_expiries) != len(surface.quote_values):
                raise UnsupportedInputError("selected FX volatility surface has incomplete source quotes")
            dates = tuple(surface.calendar.advance(asof, ql.Period(value))
                          for value in source_expiries)
            vols = list(surface.quote_values)
            source_node = float(surface.surface.blackVol(
                asof + ql.Period(expiry), 0.0, True))
            if node_value == source_node:
                continue
            relative_move = (node_value / source_node - 1.0
                             if shift.kind == "relative" else None)
            absolute_move = node_value - source_node
            vols = [(value * (1.0 + relative_move) if relative_move is not None
                     else value + absolute_move) for value in vols]
            if any(value <= 0.0 or not isfinite(value) for value in vols):
                raise UnsupportedInputError("parallel XVA FX volatility shift is invalid")
            bumped = ql.BlackVarianceCurve(asof, list(dates), vols,
                                           surface.surface.dayCounter(), False)
            bumped.enableExtrapolation()
            fx_surfaces[reference] = replace(surface, surface=bumped)
            for request in market.requests.requests:
                if request.family != "FX" or request.surface.object_reference != reference:
                    continue
                targets[request.factor] = tuple(float(bumped.blackVol(
                    asof + ql.Period(target.expiry.source), 0.0, True))
                    for target in request.targets)
    if targets == dict(market.target_surface_volatilities):
        return assembly
    updated = replace(market, swaption_surfaces=swap_surfaces, fx_vol_surfaces=fx_surfaces,
                      target_surface_volatilities=targets)
    return replace(assembly, ccs_calibration_market=updated)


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
    base, _recovery, references, _digest = build_selected_ccs_credit(assembly, names, dates)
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
