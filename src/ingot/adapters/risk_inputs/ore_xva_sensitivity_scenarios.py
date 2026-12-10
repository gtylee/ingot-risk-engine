"""Bind completed XVA curve scenarios to selected exposure market roles."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import QuantLib as ql

from ingot.errors import UnsupportedInputError


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def apply_xva_offset_scenario_to_assembly(assembly, state):
    """Bind fine offset curves back to each selected ORE role and CCS fitter."""
    if (not isinstance(getattr(state, "role_curve_objects", None), Mapping)
            or not hasattr(state, "offsets")):
        raise TypeError("resolved XVA offset scenario state is required")
    if not state.role_curve_objects:
        return assembly
    roles = dict(assembly.roles)
    ccs_role_curves = dict(assembly.ccs_calibration_market.role_curve_objects)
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
    ccs_market = replace(assembly.ccs_calibration_market, role_curve_objects=ccs_role_curves)
    return replace(assembly, roles=roles, ccs_calibration_market=ccs_market)


__all__ = ["apply_xva_offset_scenario_to_assembly"]
