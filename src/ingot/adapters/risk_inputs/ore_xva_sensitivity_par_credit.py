"""Aligned source survival helpers for classic XVA par diagnostics."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from math import isfinite
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_credit_risk_nodes import CreditNodeGrid, shifted_credit_curve
from ingot.adapters.risk_inputs.ore_credit_risk_source import credit_curve_from_averages
from ingot.adapters.risk_inputs.ore_market_risk_credit_par import CreditParHelper
from ingot.adapters.risk_inputs.ore_offset_market import OreOffsetCurve
from ingot.adapters.report_inputs.curvebuilding_credit import _cds_calendar
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday


def credit_helpers(assembly, sensitivity, sensitivity_path):
    """Resolve CDS helper economics and payment-adjusted par pillars."""
    source = ET.parse(sensitivity_path).getroot()
    conventions = ET.fromstring(assembly.source_files["conventionsFile"].read_bytes())
    credit_shifts = [s for s in sensitivity.shifts if s.key.kind == "SURVIVAL_PROBABILITY"]
    if not credit_shifts:
        return (), (), {}
    groups = {}
    for shift in credit_shifts:
        groups.setdefault(shift.key.qualifier, []).append(shift)
    helpers, shifts, pillars = [], [], {}
    for name, group in groups.items():
        entries = [n for n in source.findall("./CreditCurves/CreditCurve") if n.get("name") == name]
        if len(entries) != 1:
            raise UnsupportedInputError("XVA par credit configuration is ambiguous")
        entry = entries[0]
        par = entry.find("ParConversion")
        if par is None:
            raise UnsupportedInputError("XVA credit par conversion is missing")
        discount_nodes = par.findall("DiscountCurve")
        if (len(discount_nodes) > 1 or any(
                node.attrib or len(node) or (node.text or "").strip() for node in discount_nodes)):
            raise UnsupportedInputError("explicit index discount for a classic XVA CDS helper is unsupported")
        instruments = tuple(x.strip() for x in (par.findtext("Instruments") or "").split(","))
        if instruments != ("CDS",) * len(group):
            raise UnsupportedInputError("XVA credit par conversion requires one CDS helper per pillar")
        if (par.findtext("SingleCurve") or "").strip().casefold() not in {"false", "n", "no", "0"}:
            raise UnsupportedInputError("classic XVA CDS par helpers require configured SingleCurve=false")
        convention_nodes = [n for n in par.findall("./Conventions/Convention")
                            if n.get("id") == "CDS" and n.text]
        if len(convention_nodes) != 1:
            raise UnsupportedInputError("XVA CDS par convention is missing or ambiguous")
        convention_id = convention_nodes[0].text.strip()
        nodes = [n for n in conventions.findall("CDS") if n.findtext("Id") == convention_id]
        if len(nodes) != 1:
            raise UnsupportedInputError("XVA CDS par convention source is missing or ambiguous")
        conv = nodes[0]
        daycount_name = (conv.findtext("DayCounter") or "").strip()
        if conv.findtext("Rule") != "CDS2015" or day_counter(daycount_name) != ql.Actual360():
            raise UnsupportedInputError("unsupported XVA CDS par rule or accrual convention")
        periods = {"Quarterly": "3M", "Semiannual": "6M", "Annual": "1Y", "Monthly": "1M"}
        frequency = periods.get(conv.findtext("Frequency"))
        if frequency is None:
            raise UnsupportedInputError("unsupported XVA CDS par frequency")
        currency = (entry.findtext("Currency") or "").strip()
        if not currency:
            raise UnsupportedInputError("XVA CDS par helper has no currency")
        calendar = _cds_calendar(assembly.source_files["conventionsFile"].read_bytes(), convention_id)
        payment = _bday((conv.findtext("PaymentConvention") or "Following").strip())
        asof = ql.Date.from_date(assembly.asof)
        for shift in group:
            maturity = ql.cdsMaturity(asof, ql.Period(shift.key.coordinate_value("pillar")),
                                      ql.DateGeneration.CDS2015)
            pillars[shift.key] = calendar.adjust(maturity, payment)
            helpers.append(CreditParHelper(
                name, shift.key.coordinate_value("pillar"), currency, ql.Period(frequency),
                (conv.findtext("SettlesAccrual") or "true").casefold() in {"true", "y", "1"},
                (conv.findtext("PaysAtDefaultTime") or "true").casefold() in {"true", "y", "1"},
                day_counter(daycount_name), maturity,
            ))
            shifts.append(shift)
    return tuple(helpers), tuple(shifts), pillars


def aligned_credit_inputs(assembly, base_state, credit_shifts, credit_pillars):
    """Retain sampled source survival geometry and align hazard nodes to CDS pillars."""
    groups = {}
    for shift in credit_shifts:
        groups.setdefault(shift.key.qualifier, []).append(shift)
    source = {}
    base_values = dict(base_state.base_values)
    asof = assembly.asof
    qasof = ql.Date.from_date(asof)
    config = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    for name, shifts in groups.items():
        reference = base_state.credit_reference[name]
        curve_id = reference.split("/")[-1]
        nodes = [n for n in config.findall("./DefaultCurves/DefaultCurve")
                 if (n.findtext("CurveId") or "").strip() == curve_id]
        if len(nodes) != 1:
            raise UnsupportedInputError("aligned CDS helpers lost their selected default curve")
        clock = day_counter((nodes[0].findtext("DayCounter") or "").strip())
        pillar_dates = tuple(credit_pillars[s.key] for s in shifts)
        if any(b <= a for a, b in zip((qasof, *pillar_dates[:-1]), pillar_dates)):
            raise UnsupportedInputError("aligned CDS credit pillars are not increasing")
        last = max(pillar_dates)
        daily_dates = tuple(asof + timedelta(days=i)
                            for i in range((last.to_date() - asof).days + 1))
        sample_dates = tuple(sorted(set((asof, *daily_dates,
                                         *(d.to_date() for d in pillar_dates)))))
        survival, recoveries, references, _digest = build_selected_ccs_credit(
            assembly, (name,), sample_dates, market_role="pricing")
        selected_ref = references[name]
        probabilities = tuple(float(value) for value in survival[selected_ref])
        if len(probabilities) != len(sample_dates) or probabilities[0] != 1.0:
            raise UnsupportedInputError("aligned source survival samples are incomplete")
        by_day = dict(zip(sample_dates, probabilities, strict=True))
        q_pillars = tuple(ql.Date(d.dayOfMonth(), d.month(), d.year()) for d in pillar_dates)
        times = tuple(float(clock.yearFraction(qasof, d)) for d in q_pillars)
        averages = tuple(-np.log(by_day[d.to_date()]) / t
                         for d, t in zip(q_pillars, times, strict=True))
        for shift, average in zip(shifts, averages, strict=True):
            base_values[shift.key] = float(average)
        grid = CreditNodeGrid(
            name, asof, tuple(s.key.coordinate_value("pillar") for s in shifts),
            (qasof, *q_pillars), times, averages, clock, float(recoveries[selected_ref]),
        )
        daily_qdates = tuple(ql.Date(day.day, day.month, day.year) for day in daily_dates)
        daily_probs = tuple(by_day[day] for day in daily_dates)
        source[name] = (grid, tuple(shifts), selected_ref, by_day,
                        daily_qdates, daily_probs, clock)
    return replace(base_state, base_values=base_values), source


def aligned_survival_curve(assembly, name, values, base_state, source_inputs):
    """Apply native survival spread ratios to the original sampled curve geometry."""
    grid, shifts, reference, source_by_day, daily_qdates, daily_probs, clock = source_inputs
    changes = {shift.key: float(values[shift.key]) - base_state.base_values[shift.key]
               for shift in shifts}
    bumped = shifted_credit_curve(grid, shifts, changes)
    asof_qdate = ql.Date.from_date(assembly.asof)
    ratios = tuple(float(bumped.survivalProbability(day, True)) / source_by_day[day.to_date()]
                   for day in grid.dates[1:])
    dates = (assembly.asof, *(day.to_date() for day in grid.dates[1:]))
    offset = OreOffsetCurve("DefaultCurves", name, reference, "survival", dates,
                            (0.0, *grid.times),
                            (0.0, *(float(np.log(value)) for value in ratios)))
    probabilities = tuple(
        base * offset.ratio_at(clock.yearFraction(asof_qdate, day))
        for base, day in zip(daily_probs, daily_qdates, strict=True)
    )
    if any(not isfinite(value) or value <= 0.0 or value > 1.0 + 1e-12 for value in probabilities):
        raise UnsupportedInputError("aligned spreaded survival probabilities are invalid")
    times = tuple(float(clock.yearFraction(asof_qdate, day)) for day in daily_qdates[1:])
    averages = tuple(-np.log(probability) / time
                     for probability, time in zip(probabilities[1:], times, strict=True))
    return credit_curve_from_averages(assembly.asof,
                                      (asof_qdate, *daily_qdates[1:]), clock, averages)
