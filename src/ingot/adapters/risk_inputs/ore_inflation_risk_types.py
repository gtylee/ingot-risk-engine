"""Typed scoped inflation risk market, source paths and direct rows."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.market_inputs.ore_inflation_market import (
    SourceInflationPortfolio, SourceInflationSwap, _typed_curve,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import ORESensitivityMarket
from ingot.market_builders.inflation_scenarios import InflationRiskGrid
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class InflationShift:
    family: str
    name: str
    tenors: tuple[str, ...]
    size: float
    kind: str
    scheme: str


@dataclass(frozen=True, slots=True)
class InflationRiskRow:
    trade_id: str
    factor: str
    base_npv: float
    shift_size: float
    up_npv: float
    down_npv: float
    delta: float
    gamma: float


@dataclass(frozen=True, slots=True)
class SourceInflationRiskMarket:
    portfolio: SourceInflationPortfolio
    nominal: ORESensitivityMarket
    inflation_grids: Mapping[str, InflationRiskGrid]
    shifts: tuple[InflationShift, ...]
    aligned_pillars: bool
    source_hashes: Mapping[str, str]
    source_paths: Mapping[str, Path]
    par_instruments: tuple
    nominal_shifts: tuple[ResolvedShift, ...]
    compute_gamma: bool

    def __post_init__(self):
        for field in ("inflation_grids", "source_hashes", "source_paths"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))

    def scenario_trade(self, trade: SourceInflationSwap, *,
                       nominal: ORESensitivityMarket | None = None,
                       inflation_curve=None, fx: float | None = None) -> SourceInflationSwap:
        """Bind an original inflation contract to an explicitly shifted scenario."""
        state = (nominal or self.nominal).market
        marker = trade.market.provenance + ":scenario"
        market = replace(
            trade.market,
            discount_curve=_typed_curve(trade.market.discount_curve.curve_id,
                                         state.discount_curves[trade.contract.currency], marker),
            projection_curve=_typed_curve(trade.market.projection_curve.curve_id,
                                           state.forwarding_curves[trade.market.projection_index], marker),
            inflation_curve=inflation_curve or self.inflation_grids[trade.market.inflation_curve.curve_id].curve,
        )
        return replace(trade, market=market, local_to_base_fx=trade.local_to_base_fx if fx is None else fx)
