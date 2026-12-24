"""Consolidated source-bound original MarketRisk, with honest mixed-product scope."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_basis_swaps import reprice_market_risk_basis_swaps
from ingot.adapters.risk_inputs.market_risk_ccs import reprice_market_risk_ccs
from ingot.adapters.risk_inputs.market_risk_capfloor import reprice_market_risk_capfloor
from ingot.adapters.risk_inputs.market_risk_capfloor_par import build_market_risk_capfloor_par
from ingot.adapters.risk_inputs.market_risk_swaptions import _reprice_market_risk_swaptions_from_ore_xml
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.market_risk_combined_axes import merge_risk_axes, assemble_source_par_matrix
from ingot.adapters.risk_inputs.market_risk_combined_credit import complete_credit_cross_scenarios
from ingot.adapters.risk_inputs.market_risk_combined_inflation import (
    merge_source_inflation_par_matrix, verify_common_par_trade_equations,
)
from ingot.adapters.risk_inputs.ore_market_risk_inflation import reprice_market_risk_inflation_scope
from ingot.adapters.risk_inputs.market_risk_combined_types import (
    CombinedRiskAxis, CombinedParMatrix, CombinedRiskTrade,
)
from ingot.adapters.risk_inputs.market_risk_fx_options import reprice_market_risk_fx_options
from ingot.adapters.risk_inputs.market_risk_source_identity import (
    assert_market_risk_source_subset, assert_market_risk_sources_unchanged,
)
from ingot.adapters.risk_inputs.ore_market_risk_credit import reprice_market_risk_credit_scope
from ingot.adapters.risk_inputs.ore_market_risk_credit_par import build_market_risk_credit_par
from ingot.adapters.risk_inputs.ore_market_risk_equity import reprice_market_risk_equity_scope
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import reprice_market_risk_rates_fx_scope
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class CombinedMarketRiskValuation:
    entrypoint: Path
    source_sha256: Mapping[str, str]
    currency: str
    threshold: float
    source_controls: tuple[tuple[str, str], ...]
    active_outputs: tuple[tuple[str, str], ...]
    active_analytics: tuple[str, ...]
    source_trades: tuple[tuple[str, str], ...]
    excluded_trades: tuple[tuple[str, str], ...]
    configured_factor_entries: tuple[tuple[str, str], ...]
    axes: Mapping[RiskFactorKey, CombinedRiskAxis]
    trades: tuple[CombinedRiskTrade, ...]
    par_matrix: CombinedParMatrix


_CREDIT_HASH_KEYS = {
    "entrypoint": "ore_xml", "portfolioFile": "portfolio_file",
    "pricingEnginesFile": "pricing_engines_file", "sensitivityFile": "sensitivity_file",
    "simulationFile": "simulation_file", "curveConfigFile": "curve_config_file",
    "conventionsFile": "conventions_file", "marketConfigFile": "market_config_file",
    "marketDataFile": "market_data_file", "fixingDataFile": "fixing_data_file",
}


def _validate_credit_hashes(hashes, canonical):
    if (set(k for k, _ in hashes) - _CREDIT_HASH_KEYS.keys()
            or {_CREDIT_HASH_KEYS[k]: v for k, v in hashes} != dict(canonical)):
        raise UnsupportedSensitivityError("credit scope source hashes differ from common rate axes")


def _configured_entries(path):
    controls = {"ComputeGamma", "CrossGammaFilter", "UseSpreadedTermStructures",
                "ParConversionExcludes", "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"}
    root = ET.parse(path).getroot()
    return tuple((family.tag, ",".join(f"{key}={value}" for key, value in sorted(node.attrib.items())))
                 for family in root if family.tag not in controls for node in family)


def _contribution(scope, trade, shifts, *, deferred=()):
    return CombinedRiskTrade(
        scope, trade.trade_id, trade.trade_currency, trade.base_to_trade, trade.repricing,
        trade.par_delta_pnl, tuple(s for s in shifts if s.key in trade.par_delta_pnl),
        tuple(f.shift.key for f in trade.repricing.factors), deferred_dependencies=deferred)


def reprice_combined_market_risk_scope(ore_xml: Path) -> CombinedMarketRiskValuation:
    """Build the verified rate/FX, equity and CDS contribution on one source.

    Each product adapter retains its actual legal/market scope. The combined
    pipeline rejects stale sources and incompatible common risk axes. It
    publishes only verified par conversion blocks, with dependency evidence,
    and does not imply other portfolio products or active reports succeeded.
    """
    entrypoint = Path(ore_xml).resolve()
    rate = reprice_market_risk_rates_fx_scope(entrypoint, include_swap_extensions=True)
    source = rate.source_sha256
    scope = rate.scope
    role = resolve_pricing_configuration(scope.request.market_config_file, scope.request.market_configuration)
    audit = audit_market_risk_entrypoint(entrypoint)
    types = {kind for _, kind in audit.portfolio_trade_types}

    axes, trades = {}, []
    shifts_rate = scope.sensitivity.shifts
    for trade in rate.trades:
        merge_risk_axes(axes, scope="rates_fx_linear", role=role,
                        repricing=trade.repricing, base_nodes=rate.base_nodes)
        trades.append(_contribution("rates_fx_linear", trade, shifts_rate))

    # Share the identical expanded simulation axes and par quotes across
    # every rates/FX contribution, including reset-notional CCS indices.
    setup = _parameters(ET.parse(entrypoint).getroot().find("./Setup"), "Setup")
    portfolio = _safe_input_file(scope.request.input_dir, setup.get("portfolioFile", ""), "portfolio")
    has_cross_currency = any(
        row.findtext("TradeType") == "Swap" and
        len({leg.findtext("Currency") for leg in row.findall("./SwapData/LegData")}) > 1
        for row in ET.parse(portfolio).getroot().findall("./Trade"))
    source_exclusions = {}
    extensions = (
        ("cross_currency_swap", reprice_market_risk_ccs(entrypoint, aligned=rate) if has_cross_currency else None),
        ("floating_swap", reprice_market_risk_basis_swaps(entrypoint, aligned=rate) if "Swap" in types else None),
    )
    for name, extension in extensions:
        if extension is None:
            continue
        if extension.aligned is not rate:
            raise UnsupportedSensitivityError("swap risk extension did not retain the common rate state")
        assert_market_risk_source_subset(rate, extension.source_sha256)
        source_exclusions.update(extension.excluded_trades)
        for trade in extension.trades:
            merge_risk_axes(axes, scope=name, role=role,
                            repricing=trade.repricing, base_nodes=rate.base_nodes)
            trades.append(_contribution(name, trade, shifts_rate))

    fx = reprice_market_risk_fx_options(entrypoint, aligned=rate) if "FxOption" in types else None
    if fx:
        if fx.aligned is not rate:
            raise UnsupportedSensitivityError("FX option scope did not retain the common rate state")
        assert_market_risk_source_subset(rate, fx.source_sha256)
        for surface in fx.volatility:
            assert_market_risk_source_subset(rate, surface.source_sha256)
        display = fx.reported_shift_overrides
        for trade in fx.trades:
            merge_risk_axes(axes, scope="fx_option", role=role, repricing=trade.repricing,
                            base_nodes=fx.base_nodes,
                            reported_shift_overrides=display, reported_base_overrides=display)
            trades.append(_contribution("fx_option", trade, fx.shifts))

    # Caps/floors share the selected rate state but have actual coupled
    # flat-term-volatility par helpers, not the rate-only raw placeholder.
    cap = reprice_market_risk_capfloor(entrypoint, aligned=rate) if "CapFloor" in types else None
    cap_par = None
    if cap:
        if cap.aligned is not rate:
            raise UnsupportedSensitivityError("cap/floor scope does not retain the common rate state")
        assert_market_risk_source_subset(rate, cap.source_sha256)
        cap_par = build_market_risk_capfloor_par(cap)
        if dict(cap_par.source_sha256) != dict(source):
            raise UnsupportedSensitivityError("cap/floor par source receipt differs from common rate state")
        for trade in cap.trades:
            merge_risk_axes(axes, scope="capfloor", role=role, repricing=trade.repricing,
                            base_nodes=cap.base_nodes, reported_shift_overrides=cap.reported_shift_overrides,
                            reported_base_overrides=cap.reported_base_overrides)
            trades.append(_contribution("capfloor", replace(trade,
                par_delta_pnl=cap_par.par_delta_pnl[trade.trade_id]), cap.shifts))

    swaption = (_reprice_market_risk_swaptions_from_ore_xml(entrypoint, aligned=rate)
                if "Swaption" in types else None)
    if swaption:
        if swaption.aligned is not rate:
            raise UnsupportedSensitivityError("swaption scope does not retain the common rate state")
        assert_market_risk_source_subset(rate, swaption.source_sha256)
        for trade in swaption.trades:
            merge_risk_axes(axes, scope="swaption", role=role, repricing=trade.repricing,
                            base_nodes=swaption.base_nodes, reported_shift_overrides=swaption.reported_shift_overrides,
                            reported_base_overrides=swaption.reported_shift_overrides)
            trades.append(_contribution("swaption", trade, swaption.shifts))

    equity = reprice_market_risk_equity_scope(entrypoint) if "EquityOption" in types else ()
    for value in equity:
        if dict(value.source.source_sha256) != dict(source):
            raise UnsupportedSensitivityError("equity scope source hashes differ from common rate axes")
        value.source.require_current()
        merge_risk_axes(axes, scope="equity_option", role=role,
                        repricing=value.pricing.repricing, base_nodes=value.base_nodes)
        trades.append(_contribution("equity_option", value.pricing, value.shifts,
                                    deferred=value.deferred_dependencies))

    credit = (reprice_market_risk_credit_scope(entrypoint) if
              {"CreditDefaultSwap", "IndexCreditDefaultSwap"} & types else ())
    # The mixed market fixture includes credit helpers; when absent the
    # combined result uses the same actual rate matrix without inventing credit.
    if credit:
        for value in credit:
            _validate_credit_hashes(value.source_sha256, source)
            merge_risk_axes(axes, scope="cds", role=role, repricing=value.pricing.result,
                            base_nodes=value.base_nodes)
        credit_par = build_market_risk_credit_par(entrypoint, rates=rate, credit=credit)
        _validate_credit_hashes(credit_par.source_sha256, source)
        for value in credit:
            trade_id, = value.pricing.trade_ids
            augmented, invariant = complete_credit_cross_scenarios(
                value.pricing.result, value.currency, axes, scope.sensitivity.cross_pairs,
                compute_gamma=scope.sensitivity.compute_gamma)
            if value.currency != scope.request.context.base_currency:
                raise UnsupportedSensitivityError("credit reporting conversion not established")
            trades.append(CombinedRiskTrade(
                "cds", trade_id, value.currency, 1., augmented,
                credit_par.par_delta_pnl[trade_id], credit_par.shifts,
                tuple(f.shift.key for f in value.pricing.result.factors), invariant))
    else:
        credit_par = None

    par_matrix = assemble_source_par_matrix(rate, credit_par, equity, axes, capfloor_par=cap_par)
    has_inflation = any(row.findtext("TradeType")=="Swap" and
        any(leg.findtext("LegType") in {"CPI","YY"} for leg in row.findall("./SwapData/LegData"))
        for row in ET.parse(portfolio).getroot().findall("./Trade"))
    if has_inflation:
        inflation = reprice_market_risk_inflation_scope(entrypoint)
        if dict(inflation.source_sha256) != dict(source):
            raise UnsupportedSensitivityError("inflation source hashes differ from common rate axes")
        assert_market_risk_source_subset(rate, tuple((str(path), source[name])
            for name,path in inflation.state.source_paths.items()))
        for trade in inflation.trades:
            merge_risk_axes(axes, scope="inflation_swap", role=role,
                            repricing=trade.repricing, base_nodes=trade.base_nodes)
            trades.append(CombinedRiskTrade("inflation_swap", trade.trade_id, trade.trade_currency,
                trade.base_to_trade, trade.repricing, trade.par_delta_pnl, trade.par_shifts,
                trade.computed_raw_keys, trade.source_invariant_keys))
        par_matrix = merge_source_inflation_par_matrix(par_matrix, inflation, axes, source)
    verify_common_par_trade_equations(par_matrix, tuple(trades))
    selected = {trade.trade_id for trade in trades}
    if len(selected) != len(trades) or not selected <= {trade for trade, _ in audit.portfolio_trade_types}:
        raise UnsupportedSensitivityError("combined risk contains duplicate or unbound source trade IDs")
    excluded = tuple((trade, source_exclusions.get(trade, f"source {kind} outside verified combined product scope"))
                     for trade, kind in audit.portfolio_trade_types if trade not in selected)
    entries = _configured_entries(scope.sensitivity_file)
    assert_market_risk_sources_unchanged(rate)

    return CombinedMarketRiskValuation(
        entrypoint, MappingProxyType(dict(source)), scope.request.context.base_currency,
        scope.threshold, scope.sensitivity_controls, scope.active_outputs, audit.active_analytics,
        audit.portfolio_trade_types, excluded, entries,
        MappingProxyType(axes), tuple(trades), par_matrix)
