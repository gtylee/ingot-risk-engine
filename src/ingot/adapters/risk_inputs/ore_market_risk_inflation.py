"""Typed original MarketRisk CPI/YY raw, cross-gamma, and coupled par contribution."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.adapters.risk_inputs.ore_inflation_par import InflationParResult, build_inflation_par_result
from ingot.adapters.risk_inputs.ore_inflation_risk_axes import InflationRiskAxes, resolve_inflation_risk_axes
from ingot.adapters.risk_inputs.ore_inflation_risk_types import SourceInflationRiskMarket
from ingot.adapters.risk_inputs.ore_inflation_risk_valuation import reprice_inflation_raw_trade
from ingot.adapters.risk_inputs.ore_inflation_sensitivity import build_source_inflation_risk_market
from ingot.errors import UnsupportedInputError
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class MarketRiskInflationTrade:
    trade_id: str
    trade_currency: str
    base_to_trade: float
    repricing: RepricingResult
    base_nodes: Mapping[RiskFactorKey,float]
    shifts: tuple[ResolvedShift,...]
    computed_raw_keys: tuple[RiskFactorKey,...]
    source_invariant_keys: tuple[RiskFactorKey,...]
    par_delta_pnl: Mapping[RiskFactorKey,float]
    par_shifts: tuple[ResolvedShift,...]

    def __post_init__(self):
        raw={s.key for s in self.shifts}
        if (raw!=set(self.base_nodes) or raw!=set(self.computed_raw_keys)|set(self.source_invariant_keys)
                or set(self.computed_raw_keys)&set(self.source_invariant_keys)
                or set(self.par_delta_pnl)!={s.key for s in self.par_shifts}):
            raise ValueError("inflation raw/par risk axes or coverage are inconsistent")
        object.__setattr__(self,"base_nodes",MappingProxyType(dict(self.base_nodes)))
        object.__setattr__(self,"par_delta_pnl",MappingProxyType(dict(self.par_delta_pnl)))


@dataclass(frozen=True, slots=True)
class MarketRiskInflationValuation:
    source_sha256: Mapping[str,str]
    state: SourceInflationRiskMarket
    axes: InflationRiskAxes
    trades: tuple[MarketRiskInflationTrade,...]
    par: InflationParResult

    def __post_init__(self):
        object.__setattr__(self,"source_sha256",MappingProxyType(dict(self.source_sha256)))


def _canonical_hashes(state:SourceInflationRiskMarket):
    names={
        "ore_xml":"ore_xml","portfolio_file":"portfolioFile","pricing_engines_file":"pricingEnginesFile",
        "sensitivity_file":"sensitivity","simulation_file":"simulation",
        "curve_config_file":"curveConfigFile","conventions_file":"conventionsFile",
        "market_config_file":"marketConfigFile","market_data_file":"marketDataFile",
        "fixing_data_file":"fixingDataFile","sensitivity_pricing_engines_file":"risk_engines",
    }
    hashes={key:sha256(path.read_bytes()).hexdigest() for key,path in state.source_paths.items()}
    if any(state.source_hashes[names[name]]!=digest for name,digest in hashes.items()):
        raise UnsupportedInputError("inflation raw dependencies changed after assembly")
    return hashes


def reprice_market_risk_inflation_scope(ore_xml:Path) -> MarketRiskInflationValuation:
    """Build the directly priced CPI/YY source slice with all cross-filter axes.

    Nonpayoff axes are retained only when a configured joint scenario requires
    them; zero risk follows from the typed swap market dependencies, not an
    observed zero P&L. The par solve includes actual nominal dependencies.
    """
    state=build_source_inflation_risk_market(ore_xml,include_cross_dependencies=True)
    hashes=_canonical_hashes(state)
    axes=resolve_inflation_risk_axes(state)
    raw=tuple(reprice_inflation_raw_trade(trade,state,axes) for trade in state.portfolio.trades)
    par=build_inflation_par_result(state,axes,raw)
    by_key={s.key:s for s in axes.shifts}
    trades=[]
    for value in raw:
        trade=value.trade
        trade_id=trade.contract.trade_id
        converted=par.par_delta_pnl[trade_id]
        trades.append(MarketRiskInflationTrade(
            trade_id,trade.contract.currency,1.0/trade.local_to_base_fx,value.repricing,
            value.base_nodes,value.shifts,value.computed_raw_keys,value.source_invariant_keys,
            converted,tuple(by_key[k] for k in converted)))
    if _canonical_hashes(state)!=hashes:
        raise UnsupportedInputError("inflation source dependencies changed during repricing")
    return MarketRiskInflationValuation(hashes,state,axes,tuple(trades),par)
