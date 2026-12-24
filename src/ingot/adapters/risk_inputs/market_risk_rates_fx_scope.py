"""Select a dependency-closed linear rates/FX risk slice from original ORE."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_trade_input import _parse_leg, _parse_portfolio
from ingot.adapters.ore_run_validation import validate_pricing_engines
from ingot.adapters.ore_input import read_request
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_cross_gamma import cross_gamma_index_dependencies
from ingot.adapters.risk_inputs.market_risk_scope import (
    _active_analytic_nodes, _parameters, _safe_input_file, _output_names,
)
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.ore_par_cross_currency import cross_currency_par_dependencies
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.adapters.risk_inputs.ore_sensitivity import ResolvedSensitivity
from ingot.conventions.indices import resolve_index
from ingot.domain import CapFloorTrade, FXForward, RunRequest, Swap
from ingot.risk_factors import RiskFactorRegistry
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskRatesFxScope:
    entrypoint: Path
    request: RunRequest
    sensitivity_file: Path
    simulation_file: Path
    registry: RiskFactorRegistry
    sensitivity: ResolvedSensitivity
    selected_trade_ids: tuple[str, ...]
    excluded_trades: tuple[tuple[str, str], ...]
    excluded_risk_factors: tuple[str, ...]
    active_outputs: tuple[tuple[str, str], ...]
    sensitivity_controls: tuple[tuple[str, str], ...]
    threshold: float
    align_pillars: bool
    par_sensitivity: bool
    market_only_par: bool = False
    capfloor_only: bool = False


def _select_trades(portfolio_path: Path, requested_ids: tuple[str, ...] | None,
                   *, include_ordinary_ois: bool = False):
    root = ET.parse(portfolio_path).getroot()
    selected, excluded = [], []
    source_ids = tuple(row.get("id") for row in root.findall("./Trade"))
    if not all(source_ids) or len(set(source_ids)) != len(source_ids):
        raise UnsupportedSensitivityError("source risk portfolio lacks unique trade IDs")
    known_ids = set(source_ids)
    if requested_ids is not None and (len(set(requested_ids)) != len(requested_ids)
                                      or not set(requested_ids) <= known_ids):
        raise UnsupportedSensitivityError("unknown or duplicate selected risk trades")
    for node in root.findall("./Trade"):
        trade_id = node.get("id")
        if requested_ids is not None and trade_id not in requested_ids:
            excluded.append((trade_id, "not selected by caller"))
            continue
        kind = node.findtext("TradeType")
        reason = None
        if kind not in {"Swap", "FxForward"}:
            reason = "outside the selected linear rates/FX product and risk families"
        else:
            try:
                if kind == "Swap" and include_ordinary_ois and _ordinary_ois_swap(node):
                    data = node.find("./SwapData")
                    envelope = node.find("./Envelope")
                    cp = ((envelope.findtext("./CounterParty") or "UNKNOWN").strip()
                          if envelope is not None else "UNKNOWN")
                    ns = ((envelope.findtext("./NettingSetId") or cp).strip()
                          if envelope is not None else "UNKNOWN")
                    legs = tuple(_parse_leg(leg) for leg in data.findall("./LegData"))
                    if len({(leg.currency, leg.start, leg.end, leg.notional) for leg in legs}) != 1:
                        raise ValueError("term/OIS swap legs must share currency, dates, and constant notional")
                    trade = Swap(trade_id, cp, ns, legs)
                else:
                    trade, = _parse_portfolio(portfolio_path, trade_ids=(trade_id,))
                if isinstance(trade, Swap):
                    if (len(trade.legs) != 2 or len({leg.currency for leg in trade.legs}) != 1
                            or {leg.leg_type for leg in trade.legs} != {"float", "fixed"}
                            or any(leg.index and resolve_index(leg.index).overnight for leg in trade.legs)) and not (
                            include_ordinary_ois and _ordinary_ois_swap(node)):
                        raise ValueError("requires single-currency fixed/term-floating swap")
                elif not isinstance(trade, FXForward):
                    raise ValueError("unsupported typed product")
            except (ValueError, RuntimeError) as exc:
                reason = f"unsupported linear trade terms: {exc}"
        if reason:
            if requested_ids is not None:
                raise UnsupportedSensitivityError(f"cannot select {trade_id}: {reason}")
            excluded.append((trade_id, reason))
        else:
            selected.append(trade)
    return tuple(selected), tuple(excluded)


def _ordinary_ois_swap(node: ET.Element) -> bool:
    """Recognize the narrowly supported plain term/overnight two-float swap."""
    data = node.find("./SwapData")
    legs = data.findall("./LegData") if data is not None else []
    if (node.findtext("TradeType") != "Swap" or data is None or data.attrib
            or len(data) != 2 or len(legs) != 2
            or any(leg.findtext("LegType") != "Floating" for leg in legs)
            or len({leg.findtext("Currency") for leg in legs}) != 1
            or any(leg.attrib for leg in legs)):
        return False
    indices = []
    for leg in legs:
        floating = leg.find("./FloatingLegData")
        if (floating is None or floating.attrib or floating.find("./Gearings") is not None
                or floating.find("./Caps") is not None or floating.find("./Floors") is not None
                or len(leg.findall("./Notionals/Notional")) != 1
                or len(floating.findall("./Spreads/Spread")) != 1
                or any(child.tag not in {"Index", "Spreads", "IsInArrears", "FixingDays"}
                       for child in floating)
                or floating.findtext("IsInArrears") not in {"false", "False", "FALSE"}):
            return False
        indices.append((floating.findtext("Index") or "").strip())
    try:
        return sum(resolve_index(name).overnight for name in indices) == 1
    except ValueError:
        return False


def _option_only_dependencies(portfolio_path: Path, base_currency: str):
    """Resolve currencies, FX pairs, and projection indices from option contracts."""
    root = ET.parse(portfolio_path).getroot()
    currencies, pairs, indices = {base_currency}, set(), set()
    types = {node.findtext("TradeType") for node in root.findall("./Trade")}
    if not types & {"FxOption", "Swaption"}:
        raise UnsupportedSensitivityError("zero-rate market slice requires an FX option or swaption")
    if types & {"Swap", "FxForward", "CapFloor"}:
        raise UnsupportedSensitivityError("zero-rate option slice cannot include linear or cap/floor trades")
    for node in root.findall("./Trade"):
        trade_type = node.findtext("TradeType")
        trade_id = node.get("id", "")
        if trade_type == "FxOption":
            data = node.find("./FxOptionData")
            bought = (data.findtext("BoughtCurrency") or "").strip().upper() if data is not None else ""
            sold = (data.findtext("SoldCurrency") or "").strip().upper() if data is not None else ""
            if len(bought) != 3 or len(sold) != 3 or bought == sold:
                raise UnsupportedSensitivityError(f"FX option {trade_id} has invalid currencies")
            currencies.update((bought, sold))
            pairs.add(frozenset((bought, sold)))
        elif trade_type == "Swaption":
            legs = node.findall("./SwaptionData/LegData")
            if not legs:
                raise UnsupportedSensitivityError(f"swaption {trade_id} has no underlying legs")
            for leg in legs:
                currency = (leg.findtext("Currency") or "").strip().upper()
                if len(currency) != 3:
                    raise UnsupportedSensitivityError(f"swaption {trade_id} has an invalid leg currency")
                currencies.add(currency)
                index = (leg.findtext("./FloatingLegData/Index") or "").strip()
                if leg.find("./FloatingLegData") is not None:
                    if not index:
                        raise UnsupportedSensitivityError(f"swaption {trade_id} has an unnamed projection index")
                    if resolve_index(index).currency != currency:
                        raise UnsupportedSensitivityError(f"swaption {trade_id} index currency differs from leg")
                    indices.add(index)
    return currencies, pairs, indices

def build_market_risk_rates_fx_scope(
    ore_xml: Path, *, trade_ids: tuple[str, ...] | None = None,
    additional_index_names: tuple[str, ...] = (), include_swap_extensions: bool = False,
    additional_currencies: tuple[str, ...] = (),
    include_ordinary_ois: bool = False,
    market_only_par: bool = False,
    capfloor_only: bool = False,
) -> MarketRiskRatesFxScope:
    """Resolve selected plain swaps/FX forwards plus all par curve dependencies."""
    entrypoint = Path(ore_xml).resolve()
    source = ET.parse(entrypoint).getroot()
    setup = source.find("./Setup")
    if setup is None or source.tag != "ORE":
        raise UnsupportedSensitivityError("rates/FX risk requires the ORE entrypoint")
    config = _parameters(setup, "Setup")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input" else entrypoint.parent
    input_dir = (case_root / config.get("inputPath", "Input")).resolve()
    portfolio_path = _safe_input_file(input_dir, config.get("portfolioFile", ""), "selected portfolio")
    nodes = _active_analytic_nodes(source)
    by_kind = {node.get("type"): node for node in nodes}
    if not {"npv", "sensitivity"} <= set(by_kind):
        raise UnsupportedSensitivityError("rates/FX risk requires active NPV and sensitivity")
    controls = _parameters(by_kind["sensitivity"], "sensitivity analytic")
    sensitivity_file = _safe_input_file(input_dir, controls.get("sensitivityConfigFile", ""), "sensitivity config")
    simulation_file = _safe_input_file(input_dir, controls.get("marketConfigFile", ""), "sensitivity market")
    par, align = par_controls(controls)
    capfloor_trade_ids: tuple[str, ...] = ()
    capfloor_trades = ()
    if capfloor_only:
        if trade_ids is not None or par or include_swap_extensions or include_ordinary_ois:
            raise UnsupportedSensitivityError(
                "cap/floor aligned scope requires all source cap/floor trades and raw sensitivity")
        source_trades = ET.parse(portfolio_path).getroot().findall("./Trade")
        if not source_trades or any(node.findtext("TradeType") != "CapFloor" for node in source_trades):
            raise UnsupportedSensitivityError("cap/floor aligned scope requires a cap/floor-only source portfolio")
        capfloor_trade_ids = tuple((node.get("id") or "").strip() for node in source_trades)
        if any(not value for value in capfloor_trade_ids) or len(set(capfloor_trade_ids)) != len(capfloor_trade_ids):
            raise UnsupportedSensitivityError("cap/floor aligned scope requires unique source trade IDs")
        capfloor_trades = _parse_portfolio(portfolio_path, trade_ids=capfloor_trade_ids)
        if not all(isinstance(trade, CapFloorTrade) for trade in capfloor_trades):
            raise UnsupportedSensitivityError("cap/floor aligned scope requires typed cap/floor terms")
        selected, excluded = (), ()
    else:
        selected, excluded = _select_trades(portfolio_path, trade_ids,
                                            include_ordinary_ois=include_ordinary_ois)
    if market_only_par and (trade_ids != () or selected):
        raise UnsupportedSensitivityError("market-only factor inventory requires an explicit empty trade selection")
    fx_ids = tuple(trade.trade_id for trade in selected if isinstance(trade, FXForward))
    if par and not fx_ids and not market_only_par:
        raise UnsupportedSensitivityError("expanded cross-currency risk slice requires selected FX forwards")
    if capfloor_only:
        base_currency = (source.findtext("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']") or "").strip().upper()
        option_currencies = {trade.currency for trade in capfloor_trades}
        option_pairs = {frozenset((base_currency, trade.currency))
                        for trade in capfloor_trades if trade.currency != base_currency}
        option_indices = {trade.index for trade in capfloor_trades}
    elif par or market_only_par:
        option_currencies, option_pairs, option_indices = set(), set(), set()
    else:
        option_currencies, option_pairs, option_indices = _option_only_dependencies(
            portfolio_path,
            (source.findtext("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']") or "").strip().upper())
    if market_only_par:
        configured_spots = ET.parse(sensitivity_file).getroot().findall("./FxSpots/FxSpot")
        pairs = tuple((node.get("ccypair") or "").strip().upper() for node in configured_spots)
        if any(len(pair) != 6 or not pair.isalpha() or pair[:3] == pair[3:] for pair in pairs):
            raise UnsupportedSensitivityError("configured FX inventory requires valid source currency pairs")
        option_pairs = {frozenset((pair[:3], pair[3:])) for pair in pairs}
        option_currencies = {currency for pair in pairs for currency in (pair[:3], pair[3:])}
    # The ordinary request's public pricing slice rejects non-base swaps.
    # Resolve the same file and FX settlements first, then attach parsed,
    # engine-validated plain swap terms to the risk-only typed request.
    request = read_request(entrypoint, analytic_scope=frozenset({"npv"}),
                           trade_ids=fx_ids if par and not market_only_par else (),
                           allow_empty_portfolio=not par or market_only_par,
                           allow_external_pricing_engines=not par or market_only_par)
    if par and not market_only_par:
        validate_pricing_engines(setup, request.input_dir,
                                 {"Swap", "FxForward"} if any(isinstance(t, Swap) for t in selected)
                                 else {"FxForward"})
    if request.imply_todays_fixings:
        raise UnsupportedSensitivityError("implied today's fixings are outside this explicit risk scope")
    request = replace(request, portfolio=selected)
    currencies = {request.context.base_currency} | option_currencies
    indices = set(option_indices)
    for trade in selected:
        if isinstance(trade, Swap):
            currencies.update(leg.currency for leg in trade.legs)
            indices.update(leg.index for leg in trade.legs if leg.index)
        else:
            currencies.update((trade.bought_currency, trade.sold_currency))
    sim_root = ET.parse(simulation_file).getroot()
    declared_indices = {node.text for node in sim_root.findall("./Market/Indices/Index")}
    declared_currencies = {(node.text or "").strip() for node in sim_root.findall("./Market/Currencies/Currency")}
    if (len(set(additional_currencies)) != len(additional_currencies)
            or any(name not in declared_currencies for name in additional_currencies)):
        raise UnsupportedSensitivityError("additional risk currencies must be source-declared in the simulation market")
    currencies.update(additional_currencies)
    if (len(set(additional_index_names)) != len(additional_index_names)
            or any(name not in declared_indices or resolve_index(name).currency not in currencies
                   for name in additional_index_names)):
        raise UnsupportedSensitivityError("additional risk indices must be source-declared for selected currencies")
    indices.update(additional_index_names)
    if include_swap_extensions:
        # The additional swap adapters consume only selected-currency
        # cross-currency and all-floating swaps on the same simulation market.
        # Resolve their source-declared indices before constructing the
        # common par matrix. Missing source indices still fail closed in
        # the extension; we never invent a fallback projection curve.
        configured_indices = {
            item.get("index") for item in ET.parse(sensitivity_file).getroot().findall("./IndexCurves/IndexCurve")
        }
        for trade in ET.parse(portfolio_path).getroot().findall("./Trade"):
            if trade.findtext("TradeType") != "Swap":
                continue
            legs = trade.findall("./SwapData/LegData")
            leg_currencies = {leg.findtext("Currency") for leg in legs}
            types = {leg.findtext("LegType") for leg in legs}
            if (not legs or not leg_currencies <= currencies
                    or (len(leg_currencies) == 1 and types != {"Floating"})):
                continue
            needed = {leg.findtext("./FloatingLegData/Index") for leg in legs
                      if leg.findtext("LegType") == "Floating"}
            if needed <= declared_indices and needed <= configured_indices:
                indices.update(needed)
    sim_base = sim_root.findtext("./Market/BaseCurrency")
    if sim_base != request.context.base_currency:
        raise UnsupportedSensitivityError("expanded rates/FX simulation base differs from reporting base")
    if par:
        currencies, par_indices = cross_currency_par_dependencies(
            sensitivity_file, request.conventions_file, currencies, sim_base)
        indices.update(par_indices)
    indices = cross_gamma_index_dependencies(sensitivity_file, currencies, indices)
    pairs = ({frozenset((sim_base, currency)) for currency in currencies if currency != sim_base}
             if par else option_pairs)
    risk = resolve_market_risk_sensitivity_scope(
        sensitivity_file, audit_market_risk_entrypoint(entrypoint), request,
        pairs, currencies, indices)
    handled = {
        f"DiscountCurves/ccy={currency}/control=ParConversion" for currency in currencies
    } | {f"IndexCurves/index={index}/control=ParConversion" for index in indices}
    excluded_factors = tuple(value for value in risk.excluded_risk_factors if value not in handled)
    outputs = tuple(item for node in nodes for item in _output_names(node))
    if len({name.casefold() for _, name in outputs}) != len(outputs):
        raise UnsupportedSensitivityError("active risk outputs collide")
    threshold = float(controls.get("outputSensitivityThreshold", "0.0"))
    if not isfinite(threshold) or threshold < 0:
        raise UnsupportedSensitivityError("sensitivity output threshold must be finite and nonnegative")
    return MarketRiskRatesFxScope(
        entrypoint, request, sensitivity_file, simulation_file, risk.registry, risk.sensitivity,
        capfloor_trade_ids if capfloor_only else tuple(t.trade_id for t in selected),
        excluded, excluded_factors, outputs, tuple(controls.items()), threshold,
        align, par, market_only_par, capfloor_only)
