"""Build the coarse ORE XVA sensitivity market and its source factor values."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite, log
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_offset_market import (
    OreOffsetCurve, OreOffsetMarketState,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    ORESensitivityMarket, OREDiscountCurveBump, OREFxSpotBump,
    build_ore_sensitivity_market, bump_ore_discount_curve, bump_ore_fx_spot,
    ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.adapters.risk_inputs.ore_xva_sensitivity import OreXvaSensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_source import (
    resolve_xva_sensitivity_market_file,
)
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.market_types import BuiltMarket
from ingot.risk_factors import RiskFactorKey


@dataclass(frozen=True, slots=True)
class OreXvaSensitivityMarketState:
    """Built ORE coarse market and the exact base values for its XVA axes."""

    market: ORESensitivityMarket
    base_values: Mapping[RiskFactorKey, float]
    credit_survival: Mapping[str, Mapping[date, float]]
    credit_recovery: Mapping[str, float]
    credit_reference: Mapping[str, str]

    def __post_init__(self) -> None:
        values = dict(self.base_values)
        survival = {key: MappingProxyType(dict(value))
                    for key, value in self.credit_survival.items()}
        if (not values or any(not isfinite(value) for value in values.values())
                or set(survival) != set(self.credit_recovery)
                or set(survival) != set(self.credit_reference)):
            raise ValueError("XVA sensitivity market state has incomplete base or credit axes")
        object.__setattr__(self, "base_values", MappingProxyType(values))
        object.__setattr__(self, "credit_survival", MappingProxyType(survival))
        object.__setattr__(self, "credit_recovery", MappingProxyType(dict(self.credit_recovery)))
        object.__setattr__(self, "credit_reference", MappingProxyType(dict(self.credit_reference)))


@dataclass(frozen=True, slots=True)
class OreXvaOffsetScenarioState:
    """One bumped coarse market plus fine pricing curves keyed by ORE role."""

    coarse_market: ORESensitivityMarket
    factor_values: Mapping[RiskFactorKey, float]
    offsets: OreOffsetMarketState | None
    role_curve_objects: Mapping[tuple[str, str, str, str], object]

    def __post_init__(self) -> None:
        values, curves = dict(self.factor_values), dict(self.role_curve_objects)
        if any(not isfinite(value) for value in values.values()):
            raise ValueError("XVA offset scenario factors must be finite")
        if self.offsets is None and curves:
            raise ValueError("fine role curves require their source offset state")
        object.__setattr__(self, "factor_values", MappingProxyType(values))
        object.__setattr__(self, "role_curve_objects", MappingProxyType(curves))


def _qdate(day: date) -> ql.Date:
    return ql.Date(day.day, day.month, day.year)


def _period(text: str) -> ql.Period:
    try:
        return ql.Period(text)
    except RuntimeError as exc:
        raise UnsupportedInputError(f"invalid XVA sensitivity tenor {text!r}") from exc


def _source_curve(assembly, reference: str):
    curve = assembly.available_curves.get(reference)
    if curve is None and assembly.ccs_calibration_market is not None:
        curve = assembly.ccs_calibration_market.curve_objects.get(reference)
    if curve is None:
        raise UnsupportedInputError(f"selected XVA sensitivity curve is unavailable: {reference}")
    return curve


def _base_built_market(assembly, sensitivity: OreXvaSensitivity) -> BuiltMarket:
    role = assembly.roles.get("pricing")
    market = assembly.ccs_calibration_market
    if role is None or market is None:
        raise UnsupportedInputError("XVA sensitivity market requires resolved pricing and calibration roles")
    currencies = {shift.key.qualifier for shift in sensitivity.shifts
                  if shift.key.kind == "DISCOUNT_CURVE"}
    currencies.update(shift.key.qualifier for shift in sensitivity.shifts
                      if shift.key.kind == "SWAPTION_VOLATILITY")
    currencies.update(currency for shift in sensitivity.shifts
                       if shift.key.kind == "FX_VOLATILITY"
                       for currency in shift.key.qualifier.split("/"))
    indices = {shift.key.qualifier for shift in sensitivity.shifts
               if shift.key.kind == "INDEX_CURVE"}
    discount_map = role.selector.objects["DiscountingCurves"].values
    index_map = role.selector.objects["IndexForwardingCurves"].values
    if not currencies <= set(discount_map) or not indices <= set(index_map):
        raise UnsupportedInputError("XVA sensitivity roles omit a required selected currency or index")
    discount_curves = {key: _source_curve(assembly, discount_map[key]) for key in currencies}
    forwarding_curves = {key: _source_curve(assembly, index_map[key]) for key in indices}
    spots = {}
    selected_quote_ids = {shift.source_key.value for shift in sensitivity.shifts
                          if shift.key.kind == "FX_SPOT"}
    selected_spot_references = {
        "FX/" + "/".join(shift.source_key.value.split("/")[-2:])
        for shift in sensitivity.shifts if shift.key.kind == "FX_SPOT"
    }
    included_quote_ids = set()
    for pair, reference in role.selector.objects["FxSpots"].values.items():
        quote = market.fx_spots.get(reference)
        if quote is None and reference in selected_spot_references:
            raise UnsupportedInputError(f"selected XVA spot quote is unavailable: {reference}")
        if quote is None or quote.quote_id not in selected_quote_ids:
            continue
        source_pair = quote.pair
        key = (source_pair[:3], source_pair[3:])
        if key in spots:
            raise UnsupportedInputError(f"selected pricing role has duplicate FX source pair {pair}")
        spots[key] = quote.value
        included_quote_ids.add(quote.quote_id)
    if selected_quote_ids != included_quote_ids:
        raise UnsupportedInputError("XVA sensitivity spot quote binding is not selected by pricing role")
    return BuiltMarket(
        assembly.asof, assembly.report_request.base_currency or "",
        discount_curves, forwarding_curves, spots, load_exposure_fixings(assembly), {},
    )


def _credit_base_values(assembly, shifts):
    selected = tuple(shift for shift in shifts if shift.key.kind == "SURVIVAL_PROBABILITY")
    if not selected:
        return {}, {}, {}, {}, {}
    by_name = {}
    for shift in selected:
        by_name.setdefault(shift.key.qualifier, set()).add(
            shift.key.coordinate_value("pillar"))
    q_asof = _qdate(assembly.asof)
    day_by_name = {
        name: {tenor: (q_asof + _period(tenor)).to_date() for tenor in tenors}
        for name, tenors in by_name.items()
    }
    all_dates = tuple(sorted({assembly.asof, *(day for items in day_by_name.values()
                                                for day in items.values())}))
    survival, recovery, references, _digest = build_selected_ccs_credit(
        assembly, tuple(sorted(by_name)), all_dates, market_role="simulation")
    config_root = ET.fromstring(assembly.source_files["curveConfigFile"].read_bytes())
    base = {}
    curves_by_name = {}
    for name, tenors in by_name.items():
        reference = references[name]
        parts = reference.split("/")
        configs = [node for node in config_root.findall("./DefaultCurves/DefaultCurve")
                   if (node.findtext("CurveId") or "").strip() == parts[-1]]
        if len(parts) != 3 or parts[0] != "Default" or len(configs) != 1:
            raise UnsupportedInputError("XVA sensitivity default curve differs from source configuration")
        try:
            clock = day_counter((configs[0].findtext("DayCounter") or "").strip())
        except ValueError as exc:
            raise UnsupportedInputError(f"XVA default curve {name} has no supported day counter") from exc
        values = survival[reference]
        values_by_day = dict(zip(all_dates, values, strict=True))
        curves_by_name[name] = {day: values_by_day[day] for day in all_dates}
        for shift in (item for item in selected if item.key.qualifier == name):
            tenor = shift.key.coordinate_value("pillar")
            day = day_by_name[name][tenor]
            time = clock.yearFraction(q_asof, _qdate(day))
            probability = values_by_day[day]
            if time <= 0.0 or not isfinite(probability) or not 0.0 < probability <= 1.0:
                raise UnsupportedInputError("XVA base survival probability is outside its valid range")
            base[shift.key] = -log(probability) / time
    recovery_by_name = {name: recovery[reference] for name, reference in references.items()}
    return base, curves_by_name, recovery_by_name, references, day_by_name


def build_xva_sensitivity_market(assembly, sensitivity: OreXvaSensitivity) -> OreXvaSensitivityMarketState:
    """Build source-selected coarse grids and base values for all XVA factors."""
    if not isinstance(sensitivity, OreXvaSensitivity):
        raise TypeError("resolved source-bound XVA sensitivity factors are required")
    built = _base_built_market(assembly, sensitivity)
    indices = tuple(sorted({shift.key.qualifier for shift in sensitivity.shifts
                            if shift.key.kind == "INDEX_CURVE"}))
    market = build_ore_sensitivity_market(
        resolve_xva_sensitivity_market_file(assembly), built,
        curve_coupon_mode=_coupon_policy(assembly.entrypoint, "useAtParCouponsCurves"),
        required_index_names=indices,
    )
    base: dict[RiskFactorKey, float] = {}
    ccs = assembly.ccs_calibration_market
    for shift in sensitivity.shifts:
        key = shift.key
        if key.kind == "DISCOUNT_CURVE":
            base[key] = ore_discount_zero_rate(
                market, key.qualifier, key.coordinate_value("pillar"))
        elif key.kind == "INDEX_CURVE":
            base[key] = ore_index_zero_rate(
                market, key.qualifier, key.coordinate_value("tenor"))
        elif key.kind == "FX_SPOT":
            binding = shift.fx_spot_binding
            if binding is None or binding.source_pair not in market.market.fx_spots_asof:
                raise UnsupportedInputError("XVA FX factor lacks its selected coarse-market spot")
            base[key] = binding.node_value_from_source(
                float(market.market.fx_spots_asof[binding.source_pair]))
        elif key.kind == "SWAPTION_VOLATILITY":
            ref = next((reference for currency, reference in
                        assembly.roles["pricing"].selector.objects["SwaptionVolatilities"].values.items()
                        if currency == key.qualifier), None)
            surface = ccs.swaption_surfaces.get(ref) if ref else None
            if surface is None:
                raise UnsupportedInputError("XVA swaption factor has no selected source surface")
            expiry = _period(key.coordinate_value("expiry"))
            term = _period(key.coordinate_value("term"))
            day = surface.surface.optionDateFromTenor(expiry)
            base[key] = float(surface.surface.volatility(day, term, 0.0, True))
        elif key.kind == "FX_VOLATILITY":
            pair = key.qualifier.replace("/", "")
            ref = assembly.roles["pricing"].selector.objects["FxVolatilities"].values.get(pair)
            surface = ccs.fx_vol_surfaces.get(ref) if ref else None
            if surface is None:
                raise UnsupportedInputError("XVA FX volatility factor has no selected source surface")
            expiry = _qdate(assembly.asof) + _period(key.coordinate_value("expiry"))
            base[key] = float(surface.surface.blackVol(expiry, 0.0))
        elif key.kind == "SURVIVAL_PROBABILITY":
            continue
        else:
            raise UnsupportedInputError(f"unsupported XVA factor kind {key.kind}")

    credit_base, survival, recovery, references, _days = _credit_base_values(
        assembly, sensitivity.shifts)
    base.update(credit_base)
    if set(base) != {shift.key for shift in sensitivity.shifts}:
        raise UnsupportedInputError("XVA coarse market does not cover every configured base factor")
    return OreXvaSensitivityMarketState(market, base, survival, recovery, references)


def build_xva_offset_scenario_state(
    assembly, sensitivity: OreXvaSensitivity, base_state: OreXvaSensitivityMarketState,
    factor_values: Mapping[RiskFactorKey, float], *, fine_dates: tuple[date, ...],
) -> OreXvaOffsetScenarioState:
    """Apply curve/spot factors on ORE's coarse grid and transfer rate offsets.

    Volatility and credit economics are kept in their own source-bound state
    builders. This function handles the discount/index/spot market portion;
    it deliberately leaves every non-rate factor untouched.
    """
    values = dict(factor_values)
    if set(values) != set(base_state.base_values) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value)
            for value in values.values()):
        raise UnsupportedInputError("XVA scenario vector differs from its selected factor axes")
    base_values = base_state.base_values
    if all(values[key] == base_values[key] for key in values):
        return OreXvaOffsetScenarioState(base_state.market, values, None, {})

    coarse = base_state.market
    all_shifts = sensitivity.shifts
    for shift in all_shifts:
        key = shift.key
        if key.kind not in {"DISCOUNT_CURVE", "INDEX_CURVE", "FX_SPOT"}:
            continue
        before, after = base_values[key], values[key]
        difference = after - before
        if difference == 0.0:
            continue
        if shift.kind == "relative" and before == 0.0:
            raise UnsupportedInputError("relative XVA node shift has a zero base value")
        direction = "up" if difference > 0.0 else "down"
        size = abs(difference) / abs(before) if shift.kind == "relative" else abs(difference)
        if key.kind == "DISCOUNT_CURVE":
            grid = coarse.curve_grids.get(key.qualifier)
            if grid is None:
                raise UnsupportedInputError("XVA discount factor has no selected coarse grid")
            tenors = tuple(item.key.coordinate_value("pillar") for item in all_shifts
                           if item.key.kind == key.kind and item.key.qualifier == key.qualifier)
            coarse = bump_ore_discount_curve(coarse, OREDiscountCurveBump(
                key.qualifier, key.coordinate_value("pillar"), tenors, size,
                shift.kind, direction))
        elif key.kind == "INDEX_CURVE":
            grid = coarse.index_curve_grids.get(key.qualifier)
            if grid is None:
                raise UnsupportedInputError("XVA index factor has no selected coarse grid")
            tenors = tuple(item.key.coordinate_value("tenor") for item in all_shifts
                           if item.key.kind == key.kind and item.key.qualifier == key.qualifier)
            coarse = bump_ore_index_curve(coarse, OREIndexCurveBump(
                key.qualifier, key.coordinate_value("tenor"), tenors, size,
                shift.kind, direction))
        else:
            if shift.fx_spot_binding is None:
                raise UnsupportedInputError("XVA FX spot state lacks its source quote orientation")
            coarse = bump_ore_fx_spot(coarse, OREFxSpotBump(
                shift.fx_spot_binding, size, shift.kind, direction))

    offset_curves: dict[tuple[str, str, str], OreOffsetCurve] = {}
    role_curve_objects: dict[tuple[str, str, str, str], object] = {}
    coarse_ratio_inputs: dict[tuple[str, str], tuple[object, object, tuple[date, ...], tuple[float, ...]]] = {}
    for shift in all_shifts:
        key = shift.key
        if key.kind == "DISCOUNT_CURVE":
            grid = base_state.market.curve_grids[key.qualifier]
            coarse_ratio_inputs[("DiscountingCurves", key.qualifier)] = (
                base_state.market.market.discount_curves[key.qualifier],
                coarse.market.discount_curves[key.qualifier],
                (assembly.asof, *(date(item.year(), item.month(), item.dayOfMonth())
                                  for item in grid.dates)),
                (0.0, *grid.times),
            )
        elif key.kind == "INDEX_CURVE":
            grid = base_state.market.index_curve_grids[key.qualifier]
            coarse_ratio_inputs[("IndexForwardingCurves", key.qualifier)] = (
                base_state.market.market.forwarding_curves[key.qualifier],
                coarse.market.forwarding_curves[key.qualifier],
                (assembly.asof, *(date(item.year(), item.month(), item.dayOfMonth())
                                  for item in grid.dates)),
                (0.0, *grid.times),
            )
    for (section, market_key), (base_curve, bumped_curve, dates, times) in coarse_ratio_inputs.items():
        if all(values[shift.key] == base_values[shift.key] for shift in all_shifts
               if ((section == "DiscountingCurves" and shift.key.kind == "DISCOUNT_CURVE"
                    and shift.key.qualifier == market_key)
                   or (section == "IndexForwardingCurves" and shift.key.kind == "INDEX_CURVE"
                       and shift.key.qualifier == market_key))):
            continue
        role_curve_set = False
        for role_name, role_market in assembly.roles.items():
            mapping = role_market.selector.objects.get(section)
            if mapping is None:
                continue
            reference = mapping.values.get(market_key)
            if not reference:
                continue
            source_curve = (role_market.discount_curves.get(market_key)
                            if section == "DiscountingCurves"
                            else role_market.index_curves.get(market_key))
            if source_curve is None:
                source_curve = _source_curve(assembly, reference)
            offset = OreOffsetCurve.from_term_structures(
                role=section, market_key=market_key, object_reference=reference,
                kind="discount", dates=dates, times=times,
                source_curve=base_curve, spreaded_curve=bumped_curve,
            )
            offset_curves.setdefault(offset.binding, offset)
            binding = (role_name, section, market_key, reference)
            existing = offset_curves[offset.binding]
            role_curve_objects[binding] = existing.materialize_discount_curve(
                source_curve, fine_dates,
                calendar=(coarse.index_curve_grids[market_key].fixing_calendar
                          if section == "IndexForwardingCurves" else None),
            )
            role_curve_set = True
        if not role_curve_set:
            raise UnsupportedInputError(f"XVA bumped {section}/{market_key} has no selected ORE role")
    built_offsets = OreOffsetMarketState.from_curves(assembly.asof, tuple(offset_curves.values())) \
        if offset_curves else None
    return OreXvaOffsetScenarioState(coarse, values, built_offsets, role_curve_objects)


def apply_xva_offset_scenario_to_assembly(assembly, state: OreXvaOffsetScenarioState):
    """Bind fine offset curves back to each selected ORE role and CCS fitter."""
    from ingot.adapters.risk_inputs.ore_xva_sensitivity_scenarios import (
        apply_xva_offset_scenario_to_assembly as bind_scenario,
    )
    return bind_scenario(assembly, state)


__all__ = ["OreXvaOffsetScenarioState", "OreXvaSensitivityMarketState",
           "apply_xva_offset_scenario_to_assembly", "build_xva_offset_scenario_state",
           "build_xva_sensitivity_market"]
