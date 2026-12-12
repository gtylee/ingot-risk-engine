"""Role-specific credit conventions for classic XVA sensitivity."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import log
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError


def _qdate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _period(text: str) -> ql.Period:
    try:
        return ql.Period(text)
    except RuntimeError as exc:
        raise UnsupportedInputError(f"invalid XVA credit tenor {text!r}") from exc


def size_relative_credit_shifts_from_pricing_market(assembly, sensitivity, market):
    """Keep the pricing-hazard bump amount when valuing on simulation credit."""
    relative = tuple(shift for shift in sensitivity.shifts
                     if shift.key.kind == "SURVIVAL_PROBABILITY" and shift.kind == "relative")
    if not relative:
        return sensitivity.shifts
    pricing = assembly.roles.get("pricing")
    simulation = assembly.roles.get("simulation")
    if pricing is None or simulation is None:
        raise UnsupportedInputError("relative XVA credit shifts require pricing and simulation roles")
    price_map = pricing.selector.objects.get("DefaultCurves")
    sim_map = simulation.selector.objects.get("DefaultCurves")
    if price_map is None or sim_map is None:
        raise UnsupportedInputError("relative XVA credit shifts require selected default curves")
    names = {shift.key.qualifier for shift in relative
             if price_map.values.get(shift.key.qualifier)
             != sim_map.values.get(shift.key.qualifier)}
    if not names:
        return sensitivity.shifts
    dates = tuple(sorted({day for name in names for day in market.credit_survival.get(name, {})}))
    if not dates:
        raise UnsupportedInputError("relative XVA credit shifts have no simulation survival nodes")
    pricing_survival, _recovery, references, _digest = build_selected_ccs_credit(
        assembly, tuple(sorted(names)), dates, market_role="pricing")
    pricing_by_name = {name: dict(zip(dates, pricing_survival[reference], strict=True))
                       for name, reference in references.items()}
    config_root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    configs = {(node.findtext("CurveId") or "").strip(): node
               for node in config_root.findall("./DefaultCurves/DefaultCurve")}

    def clock(reference):
        node = configs.get(reference.rsplit("/", 1)[-1])
        if node is None:
            raise UnsupportedInputError("relative XVA credit shift lost its source curve config")
        try:
            return day_counter((node.findtext("DayCounter") or "").strip())
        except ValueError as exc:
            raise UnsupportedInputError("relative XVA credit curve has no supported day counter") from exc

    q_asof = _qdate(assembly.asof)
    resized = []
    for shift in sensitivity.shifts:
        name = shift.key.qualifier
        if shift not in relative or name not in names:
            resized.append(shift)
            continue
        day = (q_asof + _period(shift.key.coordinate_value("pillar"))).to_date()
        sim_reference = market.credit_reference.get(name)
        price_reference = references.get(name)
        sim_curve = market.credit_survival.get(name)
        price_curve = pricing_by_name.get(name)
        if (sim_reference is None or price_reference is None or sim_curve is None
                or price_curve is None or day not in sim_curve or day not in price_curve):
            raise UnsupportedInputError(
                f"relative XVA credit shift lacks selected {name} market node")
        sim_time = clock(sim_reference).yearFraction(q_asof, _qdate(day))
        price_time = clock(price_reference).yearFraction(q_asof, _qdate(day))
        sim_value, price_value = sim_curve[day], price_curve[day]
        if min(sim_time, price_time, sim_value, price_value) <= 0.0:
            raise UnsupportedInputError("relative XVA credit shift has an invalid survival node")
        sim_hazard = -log(sim_value) / sim_time
        price_hazard = -log(price_value) / price_time
        if sim_hazard == 0.0 or price_hazard == 0.0:
            raise UnsupportedInputError("relative XVA credit shift requires nonzero selected hazards")
        resized.append(replace(shift, size=shift.size * abs(price_hazard / sim_hazard)))
    return tuple(resized)


def require_classic_xva_par_credit_roles(assembly, sensitivity) -> None:
    """Fail closed where par helpers would mix pricing and simulation credit."""
    names = {shift.key.qualifier for shift in sensitivity.shifts
             if shift.key.kind == "SURVIVAL_PROBABILITY"}
    if not names:
        return
    pricing = assembly.roles["pricing"].selector.objects["DefaultCurves"].values
    simulation_section = assembly.roles["simulation"].selector.objects.get("DefaultCurves")
    simulation = simulation_section.values if simulation_section is not None else {}
    split = [name for name in sorted(names) if pricing.get(name) != simulation.get(name)]
    if split:
        raise UnsupportedInputError(
            "classic XVA par conversion requires matching pricing and simulation "
            "credit references; split credit mappings are unsupported for "
            + ", ".join(split))


__all__ = ["require_classic_xva_par_credit_roles",
           "size_relative_credit_shifts_from_pricing_market"]
