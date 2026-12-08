"""Semantic source-bound inflation, nominal and FX risk nodes and scenarios."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.risk_inputs.ore_inflation_risk_types import SourceInflationRiskMarket
from ingot.adapters.risk_inputs.ore_sensitivity import _resolve_cross_gamma_pairs
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    ORESensitivityMarket, OREDiscountCurveBump, OREFxSpotBump,
    bump_ore_discount_curve, bump_ore_fx_spot, ore_discount_zero_rate,
)
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationCurve
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class InflationRiskAxes:
    shifts: tuple[ResolvedShift, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    cross_pairs: tuple[tuple[RiskFactorKey, RiskFactorKey], ...]
    inflation_references: Mapping[RiskFactorKey, str]

    def __post_init__(self):
        if len({s.key for s in self.shifts}) != len(self.shifts) or (
                {s.key for s in self.shifts} != set(self.base_nodes)):
            raise ValueError("inflation risk axes are not uniquely bound to source nodes")
        object.__setattr__(self, "base_nodes", MappingProxyType(dict(self.base_nodes)))
        object.__setattr__(self, "inflation_references", MappingProxyType(dict(self.inflation_references)))


def resolve_inflation_risk_axes(state: SourceInflationRiskMarket) -> InflationRiskAxes:
    shifts = list(state.nominal_shifts)
    nodes = {}
    references = {}
    by_family = {(s.family, s.name): s for s in state.shifts}
    for shift in shifts:
        if shift.key.kind == "DISCOUNT_CURVE":
            nodes[shift.key] = ore_discount_zero_rate(state.nominal, shift.key.qualifier,
                                                       shift.key.coordinate_value("pillar"))
        else:
            nodes[shift.key] = ore_index_zero_rate(state.nominal, shift.key.qualifier,
                                                    shift.key.coordinate_value("tenor"))
    for reference, grid in state.inflation_grids.items():
        curve = grid.curve
        zero = curve.kind == "ZC"
        family = "ZeroInflationCurve" if zero else "YoYInflationCurve"
        source = by_family[family, curve.index_name]
        if source.tenors != grid.tenors:
            raise UnsupportedInputError("inflation shift tenors differ from sampled source curve")
        for i, (tenor, rate) in enumerate(zip(grid.tenors, grid.rates, strict=True)):
            key = RiskFactorKey("ZERO_INFLATION_CURVE" if zero else "YOY_INFLATION_CURVE",
                                curve.index_name, {"tenor": tenor})
            identifier = reference.rsplit("/", 1)[1]
            node = BuiltNodeKey(f"{'zero' if zero else 'yoy'}-inflation-curve/{identifier}/{curve.index_name}/{tenor}")
            shifts.append(ResolvedShift(
                key, OREFactorLabel(family, curve.index_name, i), node,
                "ZeroInflationIndexCurves" if zero else "YYInflationIndexCurves",
                "zero_rate" if zero else "yoy_rate", "decimal", curve.currency, "inflation",
                source.size, source.kind, source.scheme,
            ))
            nodes[key] = rate
            references[key] = reference
    for source in state.shifts:
        if source.family != "FXSpot":
            continue
        pair = (source.name[:3], source.name[3:])
        spots = state.portfolio.fx_spots_asof
        resolved = pair if pair in spots else pair[::-1]
        if resolved not in spots or len(source.name) != 6:
            raise UnsupportedInputError("inflation FX axis lacks a selected oriented source quote")
        quote = QuoteKey(f"FX/RATE/{resolved[0]}/{resolved[1]}")
        binding = FxSpotNodeBinding.from_source_quote(pair, quote)
        key = RiskFactorKey("FX_SPOT", "/".join(pair))
        shifts.append(ResolvedShift(
            key, OREFactorLabel("FXSpot", source.name, 0), quote, "FxSpots", "spot",
            "quote_per_base", state.portfolio.base_currency, "fx", source.size,
            source.kind, source.scheme, fx_spot_binding=binding,
        ))
        nodes[key] = binding.node_value_from_source(spots[resolved])
    prefixes = tuple(f"{s.label.ore_type}/{s.label.name}/{s.label.index}" for s in shifts)
    root = ET.parse(state.source_paths["sensitivity_file"]).getroot()
    filters = []
    for item in root.findall("./CrossGammaFilter/Pair"):
        tokens = tuple(t.strip() for t in (item.text or "").split(","))
        if len(tokens) != 2 or not all(tokens):
            raise UnsupportedInputError("invalid inflation source cross-gamma filter")
        covered = [any(p.startswith(t) for p in prefixes) for t in tokens]
        if all(covered):
            filters.append(tokens)
        elif any(covered):
            raise UnsupportedInputError("inflation cross-gamma filter requires an unbound outside risk axis")
    pairs = _resolve_cross_gamma_pairs(tuple(filters), tuple(shifts))
    return InflationRiskAxes(tuple(shifts), nodes, pairs, references)


@dataclass(frozen=True, slots=True)
class InflationNodeState:
    nominal: ORESensitivityMarket
    inflation_curves: Mapping[str, InflationCurve]
    fingerprint: str

    def __post_init__(self):
        object.__setattr__(self, "inflation_curves", MappingProxyType(dict(self.inflation_curves)))


class InflationRiskStates:
    """Rebuild explicitly changed absolute built-rate nodes and oriented FX."""

    def __init__(self, source: SourceInflationRiskMarket, axes: InflationRiskAxes):
        self.source = source
        self.axes = axes
        self.by_key = {s.key: s for s in axes.shifts}
        self.tenors = {(s.family, s.name): s.tenors for s in source.shifts}
        self.identity = stable_digest(tuple(sorted(source.source_hashes.items())))

    def state(self, nodes: Mapping[RiskFactorKey, float]) -> InflationNodeState:
        if set(nodes)-set(self.by_key):
            raise UnsupportedInputError("inflation scenario contains an unbound risk axis")
        nominal = self.source.nominal
        changed = {}
        inflation = {}
        for key, value in nodes.items():
            before = self.axes.base_nodes[key]
            delta = value - before
            if delta == 0:
                continue
            changed[key] = value
            shift = self.by_key[key]
            direction = "up" if delta > 0 else "down"
            size = abs(delta) if shift.kind == "absolute" else abs(delta) / abs(before)
            if key.kind == "DISCOUNT_CURVE":
                nominal = bump_ore_discount_curve(nominal, OREDiscountCurveBump(
                    key.qualifier, key.coordinate_value("pillar"), self.tenors["DiscountCurve", key.qualifier],
                    size, shift.kind, direction))
            elif key.kind == "INDEX_CURVE":
                nominal = bump_ore_index_curve(nominal, OREIndexCurveBump(
                    key.qualifier, key.coordinate_value("tenor"), self.tenors["IndexCurve", key.qualifier],
                    size, shift.kind, direction))
            elif key.kind == "FX_SPOT":
                nominal = bump_ore_fx_spot(nominal, OREFxSpotBump(
                    shift.fx_spot_binding, size, shift.kind, direction))
            else:
                reference = self.axes.inflation_references[key]
                inflation.setdefault(reference, {})[key.coordinate_value("tenor")] = value
        curves = {}
        for reference, grid in self.source.inflation_grids.items():
            new = inflation.get(reference)
            if not new:
                curves[reference] = grid.curve
                continue
            rows = tuple((day, new.get(tenor, rate))
                         for tenor, (day, rate) in zip(grid.tenors, grid.curve.knots[1:], strict=True))
            curves[reference] = replace(grid.curve, knots=((grid.curve.base_date, rows[0][1]), *rows))
        fingerprint = stable_digest((self.identity, tuple((k.sort_key, v) for k, v in
                                    sorted(changed.items(), key=lambda item: item[0].sort_key))))
        return InflationNodeState(nominal, curves, fingerprint)
