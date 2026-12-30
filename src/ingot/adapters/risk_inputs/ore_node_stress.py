"""Bind ORE stress cases to exact simulation curve and FX coordinates."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_sensitivity_curve import sensitivity_discount_curve
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import read_ore_sensitivity_curve_settings
from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket
from ingot.domain import FXForward, RunRequest, Swap
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions.stress import StressCase
from ingot.risk_factors import QuoteKey, RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.stress.curve_nodes import CurveNodeShock, FxSpotShock


def bind_stress_grid(path: Path, request: RunRequest, role: ResolvedMarketRole) -> tuple[
        tuple[str, ...], tuple[str, ...], dict[RiskFactorKey, FxSpotNodeBinding]]:
    """Require every simulated rate and spot to have a selected market source."""
    root = ET.parse(path).getroot()
    markets = root.findall("Market")
    if root.attrib or len(root) != 1 or len(markets) != 1:
        raise UnsupportedSensitivityError("stress simulation input requires one Market block")
    market = markets[0]
    fields = {"BaseCurrency", "Currencies", "YieldCurves", "Indices"}
    if (market.attrib or not {n.tag for n in market} <= fields
            or len({n.tag for n in market}) != len(market)):
        raise UnsupportedSensitivityError("unsupported stress simulation Market fields")
    base = request.context.base_currency
    currency_node = market.find("BaseCurrency")
    if (currency_node is None or currency_node.attrib or len(currency_node)
            or (currency_node.text or "").strip() != base):
        raise UnsupportedSensitivityError("stress simulation currency differs from reporting currency")

    currencies_node = market.find("Currencies")
    indices_node = market.find("Indices")
    if any(node is not None and (
            node.attrib or any(n.tag != tag or n.attrib or len(n) or not (n.text or "").strip()
                               for n in node))
           for node, tag in ((currencies_node, "Currency"), (indices_node, "Index"))):
        raise UnsupportedSensitivityError("invalid stress simulation currency or index list")
    currencies = tuple(n.text.strip() for n in market.findall("Currencies/Currency"))
    if (base not in currencies or len(currencies) != len(set(currencies))
            or any(len(c) != 3 or not c.isascii() or not c.isalpha() or not c.isupper()
                   for c in currencies)):
        raise UnsupportedSensitivityError("stress simulation requires unique reporting and foreign currencies")
    if not set(currencies) <= role.objects["DiscountingCurves"].values.keys():
        raise UnsupportedSensitivityError("stress currency lacks a selected discount curve")

    yield_node = market.find("YieldCurves")
    if yield_node is None or yield_node.attrib or any(
            n.tag != "Configuration" or not n.attrib.keys() <= {"curve"}
            or len({child.tag for child in n}) != len(n)
            or any(child.tag not in {"Tenors", "Interpolation", "Extrapolation"}
                   or child.attrib or len(child) for child in n)
            or (n.get("curve") and any(child.tag != "Tenors" for child in n))
            for n in yield_node):
        raise UnsupportedSensitivityError("unsupported stress simulation yield configuration")
    by_curve, _defaults, _interpolation, _extrapolation, indices = read_ore_sensitivity_curve_settings(path)
    if not by_curve.keys() <= set(currencies).union(indices):
        raise UnsupportedSensitivityError("stress curve configuration has an unselected qualifier")
    if not set(indices) <= role.objects["IndexForwardingCurves"].values.keys():
        raise UnsupportedSensitivityError("stress index lacks a selected forwarding curve")
    for trade in request.portfolio:
        if isinstance(trade, Swap):
            if (len({leg.currency for leg in trade.legs}) != 1
                    or any(leg.currency not in currencies or (leg.index and leg.index not in indices)
                           for leg in trade.legs)):
                raise UnsupportedSensitivityError("stress swap needs selected same-currency curves")
        elif isinstance(trade, FXForward):
            pair = {trade.bought_currency, trade.sold_currency}
            if base not in pair or not pair <= set(currencies):
                raise UnsupportedSensitivityError("stress FX forward requires a reporting-currency spot edge")
        else:
            raise UnsupportedSensitivityError("stress supports only term swaps and deliverable FX forwards")

    references = role.objects["FxSpots"].values
    bindings = {}
    for currency in currencies:
        if currency == base:
            continue
        pair = currency, base
        raw_pair = pair if "".join(pair) in references else pair[::-1]
        if references.get("".join(raw_pair)) != "/".join(("FX", *raw_pair)):
            raise UnsupportedSensitivityError(f"stress spot {currency}/{base} lacks a selected source")
        key = RiskFactorKey("FX_SPOT", "/".join(pair))
        bindings[key] = FxSpotNodeBinding.from_source_quote(pair, QuoteKey("/".join(("FX", "RATE", *raw_pair))))
    return currencies, indices, bindings


def _curve_shock(base, grid, tenors, sizes, relative):
    asof = ql.Date.from_date(base.market.asof)
    times = tuple(grid.day_counter.yearFraction(asof, asof + ql.Period(tenor)) for tenor in tenors)
    return replace(grid, discounts=CurveNodeShock(times, sizes, relative).apply(grid.times, grid.discounts))


def apply_node_stress(base: ORESensitivityMarket, case: StressCase,
                      fx_bindings: Mapping[RiskFactorKey, FxSpotNodeBinding]) -> ORESensitivityMarket:
    """Build a full market state from independent shocks relative to one BASE."""
    if case.name == "BASE" or any((case.par_ir_curves, case.par_cap_floor_volatilities,
                                  case.par_survival_probability)):
        raise UnsupportedSensitivityError("stress requires unique case names and non-par shifts")
    discounts, forwards = dict(base.market.discount_curves), dict(base.market.forwarding_curves)
    discount_grids, index_grids = dict(base.curve_grids), dict(base.index_curve_grids)
    spots = dict(base.market.fx_spots_asof)
    for shift in case.shifts:
        relative = shift.shift_type == "Relative"
        if shift.family == "FxSpots":
            pair = shift.qualifier
            binding = fx_bindings.get(RiskFactorKey("FX_SPOT", f"{pair[:3]}/{pair[3:]}"))
            if binding is None:
                raise UnsupportedSensitivityError(f"stress spot {pair} is absent from the native-oriented FX grid")
            original = binding.node_value_from_source(base.market.fx_spots_asof[binding.source_pair])
            spots[binding.source_pair] = binding.source_value_from_node(
                FxSpotShock(shift.values[0], relative).apply(original))
            continue
        if shift.family == "DiscountCurves":
            grids, curves = discount_grids, discounts
        elif shift.family == "IndexCurves":
            grids, curves = index_grids, forwards
        else:
            raise UnsupportedSensitivityError(f"unsupported node stress family {shift.family}")
        name = shift.qualifier
        if name not in grids:
            raise UnsupportedSensitivityError(f"stress curve {name} is absent from the selected grid")
        grid = _curve_shock(base, grids[name], shift.tenors, shift.values, relative)
        grids[name] = grid
        curves[name] = sensitivity_discount_curve(
            base.market.asof, grid.dates, grid.discounts, grid.day_counter,
            grid.allows_extrapolation, getattr(grid, "fixing_calendar", None), base.interpolation)
    return replace(base, market=replace(base.market, discount_curves=discounts, forwarding_curves=forwards,
                                        fx_spots_asof=spots),
                   curve_grids=discount_grids, index_curve_grids=index_grids)


def stress_market_coordinates(state: ORESensitivityMarket, bindings) -> dict[str, float]:
    """Expose absolute default-date curve factors and native oriented FX spots."""
    result = {}
    for family, grids in (("DiscountCurve", state.curve_grids), ("IndexCurve", state.index_curve_grids)):
        for name, grid in sorted(grids.items()):
            for index, discount in enumerate(grid.discounts):
                result[f"{family}/{name}/{index}"] = discount
    for binding in sorted(bindings.values(), key=lambda b: b.node_pair):
        result[f'FXSpot/{"".join(binding.node_pair)}/0'] = binding.node_value_from_source(
            state.market.fx_spots_asof[binding.source_pair])
    return result
