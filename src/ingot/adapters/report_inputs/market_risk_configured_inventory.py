"""Build configured factors from a selected market without trade re-pricing."""
from __future__ import annotations

from pathlib import Path

from ingot.adapters.market_inputs.inventory_sources import InventorySources

from ingot.adapters.risk_inputs.market_risk_equity_vol_inventory import build_configured_equity_volatility_inventory
from ingot.adapters.risk_inputs.market_risk_optionlet_inventory import build_configured_optionlet_inventory
from ingot.adapters.risk_inputs.market_risk_rates_fx_inventory import build_market_risk_rates_fx_inventory
from ingot.adapters.risk_inputs.market_risk_inflation_inventory import build_configured_inflation_inventory
from ingot.adapters.risk_inputs.market_risk_equity_spot_inventory import build_configured_equity_spot_inventory
from ingot.adapters.risk_inputs.market_risk_credit_inventory import build_configured_credit_inventory
from ingot.adapters.risk_inputs.market_risk_fx_vol_inventory import build_configured_fx_vol_inventory
from ingot.adapters.risk_inputs.market_risk_security_spread_inventory import build_configured_security_spread_inventory
from ingot.adapters.risk_inputs.market_risk_credit_vol_inventory import (
    build_configured_base_correlation_inventory, build_configured_cds_vol_inventory,
)
from ingot.adapters.risk_inputs.market_risk_swaption_inventory import build_configured_swaption_inventory
from ingot.reports.native_market_risk import NativeRiskFactorState, render_native_risk_factor_states


def render_configured_factor_inventory(source: Path) -> str:
    """Build factor metadata from selected market, sensitivity, and quote sources."""
    source = Path(source).resolve()
    sources = InventorySources()
    equity_volatility = build_configured_equity_volatility_inventory(source, sources=sources)
    optionlet = build_configured_optionlet_inventory(source, sources=sources)
    inflation = build_configured_inflation_inventory(source)
    equity_spot = build_configured_equity_spot_inventory(source, sources=sources)
    credit = build_configured_credit_inventory(source)
    swaptions = build_configured_swaption_inventory(source)
    rates = build_market_risk_rates_fx_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)
    fx_vol = build_configured_fx_vol_inventory(
        source, trade_ids=(), market_only_par=True)
    security = build_configured_security_spread_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)
    cds_vol = build_configured_cds_vol_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)
    base_corr = build_configured_base_correlation_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)

    sources.require_current()

    states: list[NativeRiskFactorState] = []
    for inventory in (rates.entries, inflation.entries, equity_spot.entries, credit.entries):
        states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size,
                                            x.base_value, x.shift_size) for x in inventory)
    states.extend(NativeRiskFactorState(
        x.shift, x.base_value, x.shift_size,
        x.reported_base if x.reported_base is not None else x.base_value,
        x.reported_shift if x.reported_shift is not None else x.shift_size,
        reported_factor="na" if x.shift.key.coordinate_value("simulation_node") is not None else None)
        for x in optionlet)
    states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size, x.base_value, x.shift_size)
                  for x in equity_volatility)
    states.extend(NativeRiskFactorState(x.shift, x.base_value, x.actual_shift,
                                        x.reported_base, x.reported_shift) for x in fx_vol.entries)
    for inventory in (security, cds_vol, base_corr):
        entries = inventory.entries
        states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size,
                                            x.base_value, x.shift_size) for x in entries)
    states.extend(NativeRiskFactorState(*row) for row in swaptions)
    if len({row.shift.key for row in states}) != len(states):
        raise ValueError("configured sensitivity inventory contains duplicate configured keys")
    return render_native_risk_factor_states(tuple(states))
