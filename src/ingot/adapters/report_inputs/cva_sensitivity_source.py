"""Source-bound active CVA credit bucket reports for ordinary ORE XVA XML."""
from __future__ import annotations

from datetime import date, timedelta
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql
import numpy as np

from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_netting_identity import ore_netting_definitions, ore_netting_id
from ingot.exposure.cva_sensitivity import calculate_cva_spread_sensitivity
from ingot.reports.cva_sensitivity import render_cva_spread_sensitivity


def _flag(value: str, label: str) -> bool:
    token = value.strip().casefold()
    if token in {"y", "yes", "true", "1"}:
        return True
    if token in {"n", "no", "false", "0", ""}:
        return False
    raise UnsupportedInputError(f"invalid source {label} flag")


def _period(text: str) -> ql.Period:
    try:
        period = ql.Period(text.strip())
    except RuntimeError as exc:
        raise UnsupportedInputError(f"invalid source CVA tenor {text!r}") from exc
    if period.length() <= 0:
        raise UnsupportedInputError("CVA sensitivity tenor must be positive")
    return period


def _time(day_counter, asof: date, day: date) -> float:
    return float(day_counter.yearFraction(
        ql.Date(asof.day, asof.month, asof.year), ql.Date(day.day, day.month, day.year)))


def _daily_grid(asof: date, final_date: date) -> tuple[tuple[str, date], ...]:
    count = (final_date - asof).days
    return tuple(((asof + timedelta(days=i)).isoformat(), asof + timedelta(days=i))
                 for i in range(count + 1))


def _credit_survival_functions(assembly, counterparties: Mapping[str, str], final_date: date):
    """Build default-market hazard curves on a dense axis for nested CVA sensitivity."""
    # Native PostProcess uses an unconfigured defaultCurve() lookup here. The
    # generic configuration resolver must not inherit an analytic role's selector.
    default_role = resolve_pricing_configuration(
        assembly.source_files["marketConfigFile"], "default")
    curve_config = assembly.source_files["curveConfigFile"].read_bytes()
    conventions = assembly.source_files["conventionsFile"].read_bytes()
    market_data = assembly.source_files["marketDataFile"].read_bytes()
    root = ET.fromstring(curve_config)
    curve_nodes = {
        (node.findtext("CurveId") or "").strip(): node
        for node in root.findall("./DefaultCurves/DefaultCurve")
    }
    mapping = default_role.objects.get("DefaultCurves")
    if mapping is None:
        raise UnsupportedInputError("selected default role has no default-curve mappings")
    selected = {}
    references = {}
    day_counters = {}
    for counterparty in sorted(set(counterparties.values())):
        reference = mapping.values.get(counterparty)
        if not reference:
            raise UnsupportedInputError(f"selected default role omits counterparty {counterparty}")
        references[counterparty] = reference
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Default":
            raise UnsupportedInputError("selected default-curve reference is malformed")
        node = curve_nodes.get(parts[2])
        if (node is None or node.findtext("Currency", "").strip() != parts[1]
                or node.findtext("Type", "").strip() not in {"HazardRate", "SpreadCDS", "Benchmark"}):
            raise UnsupportedInputError("selected default-curve source is outside the supported types")
        try:
            day_counters[reference] = day_counter((node.findtext("DayCounter") or "").strip())
        except ValueError as exc:
            raise UnsupportedInputError(f"selected default curve {reference} lacks a supported day count") from exc
        selected.setdefault(reference, ("credit", counterparty, reference))
    grid = _daily_grid(assembly.asof, final_date)
    series, blockers, _ = build_credit_series(
        tuple(selected.values()), curve_config=curve_config, conventions=conventions,
        market_data=market_data, pricing_role=default_role,
        yields=assembly.available_curves, asof=assembly.asof, grid=grid,
    )
    if blockers or set(series) != set(selected):
        raise UnsupportedInputError(f"selected CVA credit curve could not be built: {blockers}")
    axis = {}
    for reference, values in series.items():
        clock = day_counters[reference]
        times = np.asarray([_time(clock, assembly.asof, day) for _, day in grid], dtype=np.float64)
        logs = np.log(np.asarray(values, dtype=np.float64))
        if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0)
                or not np.isfinite(logs).all()):
            raise UnsupportedInputError("selected CVA source curve produced an invalid survival axis")

        def survival(time: float, *, _times=times, _logs=logs):
            if not isfinite(time) or time < 0 or time > float(_times[-1]) + 1e-12:
                raise UnsupportedInputError("CVA sensitivity query exceeds selected credit horizon")
            return exp(float(np.interp(time, _times, _logs)))

        axis[reference] = (clock, survival)
    return {counterparty: axis[references[counterparty]] for counterparty in set(counterparties.values())}


def build_source_cva_sensitivity_reports(
    assembly,
    *,
    netting_sets: tuple[str, ...],
    profiles_by_netting_set,
    credit_by_netting_set,
    discount_reference: str,
    expected_netting_sha256: str,
) -> Mapping[str, str]:
    """Render active ``cvaSensi`` files from the selected ordinary XVA XML.

    This adapter consumes already-built deflated EPE profiles and selected
    source credit/discount objects. It leaves simulation paths and exposure
    values frozen while repricing each counterparty hazard bucket.
    """
    assembly.assert_sources_unchanged()
    request = read_ore_report_request(ET.fromstring(assembly.entrypoint.read_bytes()))
    if request != assembly.report_request:
        raise UnsupportedInputError("CVA sensitivity analytic differs from source XML")
    xva = request.active_by_name.get("xva")
    if xva is None or not _flag(xva.parameter("cvaSensi", "N"), "cvaSensi"):
        raise UnsupportedInputError("source XML does not request active CVA sensitivity")
    if (xva.parameter("cva") != "Y" or xva.parameter("exposureProfiles") != "Y"
            or xva.parameter("writeIndividualExposureReports", "Y") != "Y"):
        raise UnsupportedInputError("active CVA sensitivity requires source CVA and individual net exposure reports")
    raw_grid = xva.parameter("cvaSensiGrid", "")
    tenors = tuple(token.strip() for token in raw_grid.split(",") if token.strip())
    if not tenors or len(set(tenors)) != len(tenors):
        raise UnsupportedInputError("active CVA sensitivity requires unique cvaSensiGrid tenors")
    periods = tuple(_period(token) for token in tenors)
    shift_raw = xva.parameter("cvaSensiShiftSize", "0.0001")
    try:
        shift = float(shift_raw)
    except ValueError as exc:
        raise UnsupportedInputError("invalid source cvaSensiShiftSize") from exc
    if not isfinite(shift) or shift <= 0:
        raise UnsupportedInputError("source cvaSensiShiftSize must be finite and positive")
    nets = tuple(netting_sets)
    if (not nets or len(set(nets)) != len(nets)
            or set(nets) != set(profiles_by_netting_set) or set(nets) != set(credit_by_netting_set)):
        raise UnsupportedInputError("CVA sensitivity source profiles and credit curves differ by netting set")
    netting_file = xva.parameter("csaFile", "")
    path = assembly.entrypoint.parent / netting_file
    if (not netting_file or Path(netting_file).name != netting_file or path.is_symlink()
            or not path.is_file()):
        raise UnsupportedInputError("selected CVA netting source must be a local regular file")
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_netting_sha256:
        raise UnsupportedInputError("CVA sensitivity CSA differs from the computed exposure source")
    netting_root = ET.fromstring(path.read_bytes())
    portfolio_root = ET.fromstring(assembly.source_files["portfolioFile"].read_bytes())
    counterparty_by_net = {}
    for trade in portfolio_root.findall("./Trade"):
        envelope = trade.find("./Envelope")
        net = ore_netting_id(envelope, required=False) if envelope is not None else ""
        counterparty = (trade.findtext("./Envelope/CounterParty") or "").strip()
        if net in nets and (not net or not counterparty or
                            counterparty_by_net.setdefault(net, counterparty) != counterparty):
            raise UnsupportedInputError("each CVA sensitivity netting set must select one counterparty")
    if set(counterparty_by_net) != set(nets):
        raise UnsupportedInputError("CVA sensitivity source lacks a unique netting counterparty")
    selected_csa = {}
    for net, node in ore_netting_definitions(netting_root).items():
        if net in nets:
            flags = node.findall("./ActiveCSAFlag")
            if len(flags) != 1 or (flags[0].text or "").strip().casefold() not in {"true", "false"}:
                raise UnsupportedInputError("CVA sensitivity netting set has an unresolved CSA mode")
            selected_csa[net] = (flags[0].text or "").strip().casefold() == "true"
    if set(selected_csa) != set(nets):
        raise UnsupportedInputError("CVA sensitivity netting sets do not match selected CSA")
    final_date = max(profile.dates[-1] for profile in profiles_by_netting_set.values())
    max_tenor = max(ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year) + period
                    for period in periods)
    if date(max_tenor.year(), max_tenor.month(), max_tenor.dayOfMonth()) > final_date:
        raise UnsupportedInputError("CVA sensitivity tenor exceeds selected exposure horizon")
    source_curves = _credit_survival_functions(assembly, counterparty_by_net, final_date)
    discount_curve = assembly.available_curves.get(discount_reference)
    if discount_curve is None:
        discount_curve = assembly.ccs_calibration_market.curve_objects.get(discount_reference)
    if discount_curve is None:
        raise UnsupportedInputError("selected XVA discount curve is unavailable for CDS conversion")
    profile_dates = {tuple(profile.dates) for profile in profiles_by_netting_set.values()}
    if len(profile_dates) != 1:
        raise UnsupportedInputError("CVA sensitivity netting profiles do not share source dates")
    reports = {}
    for net in nets:
        profile = profiles_by_netting_set[net]
        credit = credit_by_netting_set[net]
        counterparty = counterparty_by_net[net]
        if credit.dates != profile.dates or credit.provenance == "":
            raise UnsupportedInputError("CVA sensitivity profile and source credit dates differ")
        clock, survival = source_curves[counterparty]
        q_asof = ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year)
        bucket_periods = tuple((label, float(clock.yearFraction(q_asof, q_asof + period)))
                               for label, period in zip(tenors, periods, strict=True))
        profile_times = tuple(float(clock.yearFraction(q_asof, ql.Date(day.day, day.month, day.year)))
                              for day in profile.dates)
        sensitivity = calculate_cva_spread_sensitivity(
            dates=profile_times, exposure_paths=tuple((value,) for value in profile.epe),
            path_ids=(f"fixed-epe:{profile.identity.run_id}",),
            survival_probability=survival,
            discount_factor=lambda time: float(discount_curve.discount(time)),
            recovery=credit.counterparty_recovery, tenors=bucket_periods, hazard_shift=shift,
        )
        reports[f"cva_sensitivity_nettingset_{net}.csv"] = render_cva_spread_sensitivity(net, sensitivity)
    if path.read_bytes() == b"" or hashlib.sha256(path.read_bytes()).hexdigest() != expected_netting_sha256:
        raise UnsupportedInputError("CVA sensitivity CSA changed while reports were rendered")
    assembly.assert_sources_unchanged()
    return reports


__all__ = ["build_source_cva_sensitivity_reports"]
