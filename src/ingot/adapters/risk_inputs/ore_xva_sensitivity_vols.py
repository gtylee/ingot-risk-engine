"""Scenario-aware additive spreads on the configured ORE XVA volatility grids."""
from __future__ import annotations

from dataclasses import replace
from bisect import bisect_right
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.market_inputs.exposure_ccs_ir_geometry import resolve_helper_coordinates
from ingot.adapters.risk_inputs.ore_xva_sensitivity_source import resolve_xva_sensitivity_market_file
from ingot.calibration.swaption_surface import build_swaption_matrix
from ingot.calibration.swaption_targets import surface_target_volatility
from ingot.market.ql_conventions import _bday, _day_counter, _period
from ingot.errors import UnsupportedInputError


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


def _swap_length(period):
    if period.units() == ql.Months:
        return period.length() / 12.0
    if period.units() == ql.Years:
        return float(period.length())
    raise UnsupportedInputError("XVA swaption tenor grid requires month or year periods")


def _linear_flat(points, x):
    """Interpolate a spread with the flat extrapolation used by ORE grids."""
    if not points:
        raise UnsupportedInputError("XVA volatility spread grid is empty")
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (left, lv), (right, rv) in zip(points, points[1:]):
        if left <= x <= right:
            weight = (x - left) / (right - left)
            return lv + weight * (rv - lv)
    raise UnsupportedInputError("XVA volatility spread coordinate is outside its grid")


def _bilinear_flat(times, terms, values, expiry_time, term_years):
    """Bilinearly interpolate a sampled spread, clamping each grid axis."""
    rows = [_linear_flat(tuple(zip(terms, row, strict=True)), term_years)
            for row in values]
    return _linear_flat(tuple(zip(times, rows, strict=True)), expiry_time)


def _ore_pinned_atm_recast_spread(times, terms, values, expiry_time, term_years):
    """Recast additive ATM spreads using the pinned ORE singleton-strike path.

    ORE's recastScenario interpolatedValue overwrites its weights for each
    coordinate dimension. With dimensions ordered expiry, term, strike and a
    singleton ATM strike, the last dimension leaves w1=1. The returned spread
    is therefore the upper expiry/term node (clamped at either edge), not a
    bilinear interpolation. This deliberately mirrors that source behavior
    only for the configured ATM XVA surface path.
    """
    if (not times or not terms or len(values) != len(times)
            or any(len(row) != len(terms) for row in values)):
        raise UnsupportedInputError("pinned ORE ATM recast grid is malformed")
    expiry_index = min(bisect_right(times, float(expiry_time)), len(times) - 1)
    term_index = min(bisect_right(terms, float(term_years)), len(terms) - 1)
    if expiry_index < 0 or term_index < 0:
        raise UnsupportedInputError("pinned ORE ATM recast coordinate is invalid")
    return float(values[expiry_index][term_index])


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
            if key.coordinate_value("strike") != "ATM":
                raise UnsupportedInputError("pinned ORE recast supports the singleton ATM strike axis")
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
            xva_expiry_dates = tuple(surface.surface.optionDateFromTenor(_period(value))
                                     for value in expiries)
            xva_times = tuple(float(surface.surface.timeFromReference(day))
                              for day in xva_expiry_dates)
            xva_term_periods = tuple(_period(value) for value in terms)
            xva_term_times = tuple(_swap_length(period) for period in xva_term_periods)
            if any(b <= a for a, b in zip(xva_times, xva_times[1:])) or any(
                    b <= a for a, b in zip(xva_term_times, xva_term_times[1:])):
                raise UnsupportedInputError("configured XVA swaption grid is not increasing")
            sampled = tuple(tuple(float(surface.surface.volatility(day, period, 0.0, True))
                                   for period in xva_term_periods)
                            for day in xva_expiry_dates)
            source_node = float(surface.surface.volatility(
                surface.surface.optionDateFromTenor(_period(expiry)), _period(term), 0.0, True))
            if node_value == source_node:
                continue
            relative_move = (node_value / source_node - 1.0
                             if shift.kind == "relative" else None)
            absolute_move = node_value - source_node
            spread_grid = tuple(tuple(
                value * relative_move if relative_move is not None else absolute_move
                for value in row) for row in sampled)
            # ScenarioSimMarket creates additive quote spreads on the XVA
            # grid. Its pinned recastScenario path first selects the upper
            # expiry/term neighbors on that grid, then the spreaded source
            # surface interpolates those recast spreads to its own quote and
            # calibration-helper coordinates.
            recast_spreads = tuple(tuple(_ore_pinned_atm_recast_spread(
                xva_times, xva_term_times, spread_grid,
                xva_times[row], xva_term_times[column])
                for column in range(len(terms))) for row in range(len(expiries)))
            source_times = tuple(float(surface.surface.timeFromReference(
                surface.surface.optionDateFromTenor(_period(value)))) for value in source_expiries)
            source_term_times = tuple(_swap_length(_period(value)) for value in source_terms)
            matrix = [[value + _bilinear_flat(
                xva_times, xva_term_times, recast_spreads,
                source_times[row], source_term_times[column])
                for column, value in enumerate(row_values)]
                for row, row_values in enumerate(matrix)]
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
                    target_vol = surface_target_volatility(bumped, helper, term=pillar)
                    resolved.append(target_vol)
                    if not isfinite(target_vol):
                        raise UnsupportedInputError("XVA swaption target volatility is non-finite")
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
            q_asof = ql.Date.from_date(assembly.asof)
            xva_dates = tuple(q_asof + _period(value) for value in expiries)
            surface_clock = surface.surface.dayCounter()
            xva_times = tuple(float(surface_clock.yearFraction(q_asof, day)) for day in xva_dates)
            if any(b <= a for a, b in zip(xva_times, xva_times[1:])):
                raise UnsupportedInputError("configured XVA FX volatility grid is not increasing")
            sampled = tuple(float(surface.surface.blackVol(day, 0.0, True)) for day in xva_dates)
            source_node = sampled[expiries.index(expiry)]
            if node_value == source_node:
                continue
            relative_move = (node_value / source_node - 1.0
                             if shift.kind == "relative" else None)
            absolute_move = node_value - source_node
            spread_grid = tuple(value * relative_move if relative_move is not None
                                else absolute_move for value in sampled)
            source_times = tuple(float(surface_clock.yearFraction(q_asof, day)) for day in dates)
            vols = [value + _linear_flat(tuple(zip(xva_times, spread_grid, strict=True)), time)
                    for value, time in zip(surface.quote_values, source_times, strict=True)]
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



__all__ = ["apply_xva_volatility_scenario_to_assembly"]
