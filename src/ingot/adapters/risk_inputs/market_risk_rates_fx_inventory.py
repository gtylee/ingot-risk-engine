"""Build ORE's configured rates/FX factor inventory independently of trade risk."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import ore_index_zero_rate
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars, resolve_par_instruments
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    build_ore_sensitivity_market, ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import ORESensitivityCurveSelection
from ingot.risk_factors import BuiltNodeKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskRateFxInventoryEntry:
    shift: ResolvedShift
    base_value: float
    shift_size: float

    def __post_init__(self) -> None:
        if (not isfinite(self.base_value) or not isfinite(self.shift_size)
                or self.shift_size <= 0):
            raise ValueError("configured rates/FX inventory values must be finite and nonzero")


@dataclass(frozen=True, slots=True)
class MarketRiskRateFxInventory:
    entries: tuple[MarketRiskRateFxInventoryEntry, ...]
    omitted_factors: tuple[str, ...] = ()


def build_market_risk_rates_fx_inventory(
    ore_xml: Path, *, trade_ids: tuple[str, ...], market_only_par: bool = False,
    sources: InventorySources | None = None,
    curve_selection: ORESensitivityCurveSelection | None = None,
) -> MarketRiskRateFxInventory:
    """Reconstruct every configured discount/index/FX node in ORE's aligned sim market.

    ORE aligns the scenario simulation tenor grid to par-helper latest relevant
    dates before generating its configured factors. This source-only inventory
    builds the same expanded market and alignment without repricing the selected
    trade sensitivities or deriving factors from their nonzero rows.
    """
    base = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                            market_only_par=market_only_par)
    simulation = ET.parse(base.simulation_file).getroot()
    sensitivity = ET.parse(base.sensitivity_file).getroot()
    declared_currencies = tuple(dict.fromkeys(
        (node.text or "").strip() for node in simulation.findall("./Market/Currencies/Currency")))
    declared_indices = tuple(dict.fromkeys(
        (node.text or "").strip() for node in simulation.findall("./Market/Indices/Index")))
    configured_currencies = {node.get("ccy", "").strip()
                             for node in sensitivity.findall("./DiscountCurves/DiscountCurve")}
    configured_indices = {node.get("index", "").strip()
                          for node in sensitivity.findall("./IndexCurves/IndexCurve")}
    if (not configured_currencies or not configured_indices
            or "" in configured_currencies or "" in configured_indices):
        raise UnsupportedSensitivityError("rate inventory has incomplete sensitivity-factor declarations")
    available_currencies = configured_currencies & set(declared_currencies)
    available_indices = configured_indices & set(declared_indices)
    omitted = tuple(sorted(
        [f"DiscountCurve/{name}" for name in configured_currencies - available_currencies]
        + [f"IndexCurve/{name}" for name in configured_indices - available_indices]))
    if not available_currencies or not available_indices:
        raise UnsupportedSensitivityError("rate inventory has no source-backed simulation curve axes")

    expanded = build_market_risk_rates_fx_scope(
        ore_xml, trade_ids=trade_ids,
        additional_currencies=tuple(sorted(available_currencies)),
        additional_index_names=tuple(sorted(available_indices)),
        market_only_par=market_only_par)
    shifts = expanded.sensitivity.shifts
    rate_shifts = tuple(shift for shift in shifts if shift.key.kind != "FX_SPOT")
    if any(shift.kind != "absolute" or shift.scheme != "forward" for shift in rate_shifts):
        raise UnsupportedSensitivityError("configured rate inventory requires default absolute-forward shifts")

    initial = build_market_risk_cross_currency_market(
        expanded.entrypoint, expanded.request, shifts, sources=sources)
    par_helpers = resolve_par_instruments(
        expanded.sensitivity_file, expanded.request.conventions_file, rate_shifts,
        initial.market.index_overrides, base_currency=expanded.request.context.base_currency,
        native_ore_index_binding=True)
    trade_mode = _coupon_policy(expanded.entrypoint, "useAtParCouponsTrades")
    _par_rates, pillars = par_quotes_and_pillars(
        par_helpers, initial.market, at_par=trade_mode, value=False,
        native_ore_index_binding=True)
    discount_dates, index_dates = {}, {}
    for shift in rate_shifts:
        key = shift.key
        label = "pillar" if key.kind == "DISCOUNT_CURVE" else "tenor"
        destination = discount_dates if key.kind == "DISCOUNT_CURVE" else index_dates
        destination.setdefault(key.qualifier, {})[key.coordinate_value(label)] = pillars[key]
    curve_mode = _coupon_policy(expanded.entrypoint, "useAtParCouponsCurves")
    market = build_ore_sensitivity_market(
        expanded.simulation_file, initial.market, curve_coupon_mode=curve_mode,
        required_index_names=tuple(initial.risk_snapshot.index_forward_curves),
        aligned_discount_dates=discount_dates, aligned_index_dates=index_dates,
        curve_selection=curve_selection)

    states = []
    for shift in shifts:
        key = shift.key
        if key.kind == "FX_SPOT":
            binding = initial.fx_bindings[key]
            value = binding.node_value_from_source(market.market.fx_spots_asof[binding.source_pair])
        elif key.kind == "DISCOUNT_CURVE":
            curve_id = initial.risk_snapshot.currency_discount_curves.get(key.qualifier)
            tenor = key.coordinate_value("pillar")
            expected = f"discount-curve/{curve_id}/{key.qualifier}/{tenor}"
            if not curve_id or not isinstance(shift.source_key, BuiltNodeKey) or shift.source_key.value != expected:
                raise UnsupportedSensitivityError("rate inventory discount node differs from selected source curve")
            value = ore_discount_zero_rate(market, key.qualifier, tenor)
        elif key.kind == "INDEX_CURVE":
            curve_id = initial.risk_snapshot.index_forward_curves.get(key.qualifier)
            tenor = key.coordinate_value("tenor")
            expected = f"index-curve/{curve_id}/{key.qualifier}/{tenor}"
            if not curve_id or not isinstance(shift.source_key, BuiltNodeKey) or shift.source_key.value != expected:
                raise UnsupportedSensitivityError("rate inventory index node differs from selected source curve")
            value = ore_index_zero_rate(market, key.qualifier, tenor)
        else:
            raise UnsupportedSensitivityError("rates/FX inventory contains an unsupported factor family")
        size = shift.target_size or shift.size
        if key.kind == "FX_SPOT" and shift.kind == "relative" and shift.target_size is None:
            # ORE reports the actual absolute move stored by the default
            # scenario generator, even when the configured spot shift is relative.
            size = abs(value) * shift.size
        states.append(MarketRiskRateFxInventoryEntry(shift, value, size))
    return MarketRiskRateFxInventory(tuple(states), omitted)
