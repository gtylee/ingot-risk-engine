"""Original ORE FX-option risk, using the already aligned rates/FX market."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET
from math import isfinite, sqrt

import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.market_risk_fx_volatility import (
    FxRiskVolatility, build_market_risk_fx_volatility,
)
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, MarketRiskRatesFxTrade, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates, par_risk_trade
from ingot.adapters.risk_inputs.market_risk_source_identity import (
    assert_market_risk_sources_unchanged, market_risk_engine_files,
)
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.products.fx_option import FxOptionContract
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class SourceFxOption:
    contract: FxOptionContract
    premium_amount: float
    premium_currency: str | None
    premium_date: date | None


@dataclass(frozen=True, slots=True)
class MarketRiskFxOptionsValuation:
    aligned: MarketRiskRatesFxValuation
    trades: tuple[MarketRiskRatesFxTrade, ...]
    volatility: tuple[FxRiskVolatility, ...]
    shifts: tuple[ResolvedShift, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    source_sha256: tuple[tuple[str, str], ...]

    @property
    def reported_shift_overrides(self) -> Mapping[RiskFactorKey, float]:
        """Native CSV zero sentinel for unrepresentable displayed ATM shift size."""
        return MappingProxyType({shift.key: 0.0 for surface in self.volatility
            if not surface.native_shift_size_available for shift in surface.shifts})


def _require_fields(node, required, optional, label):
    tags = tuple(child.tag for child in node)
    if (node.attrib or any(child.attrib for child in node) or not set(required) <= set(tags) or set(tags) - set(required) - set(optional)
            or len(tags) != len(set(tags))):
        raise UnsupportedSensitivityError(f"unsupported or ambiguous {label} fields")


def _read_fx_options(aligned, trade_ids):
    assert_market_risk_sources_unchanged(aligned)
    scope = aligned.scope
    root = ET.parse(scope.entrypoint).getroot()
    setup = _parameters(root.find("./Setup"), "Setup")
    path = _safe_input_file(scope.request.input_dir, setup.get("portfolioFile", ""), "selected portfolio")
    engine_path, sensitivity_engine = market_risk_engine_files(scope)
    portfolio_bytes = path.read_bytes()
    engine_bytes = engine_path.read_bytes()
    sensitivity_engine_bytes = sensitivity_engine.read_bytes()
    price_rows = ET.fromstring(engine_bytes).findall("./Product[@type='FxOption']")
    sensitivity_rows = ET.fromstring(sensitivity_engine_bytes).findall("./Product[@type='FxOption']")
    def valid_engine(row, *, template_required):
        if (row.attrib != {"type": "FxOption"}
                or row.findtext("Model", "").strip() != "GarmanKohlhagen"
                or row.findtext("Engine", "").strip() != "AnalyticEuropeanEngine"
                or len(row.findall("./ModelParameters/Parameter"))
                or set(child.tag for child in row) != {"Model", "ModelParameters", "Engine", "EngineParameters"}):
            return False
        params = row.findall("./EngineParameters/Parameter")
        if template_required:
            return len(params) == 1 and params[0].get("name") == "SensitivityTemplate" and bool(params[0].text)
        return not params or (len(params) == 1 and params[0].get("name") == "SensitivityTemplate" and bool(params[0].text))
    if (len(price_rows) != 1 or len(sensitivity_rows) != 1
            or not valid_engine(price_rows[0], template_required=False)
            or not valid_engine(sensitivity_rows[0], template_required=True)):
        raise UnsupportedSensitivityError("FX risk requires matching Garman-Kohlhagen pricing and sensitivity engines")
    result = []
    seen = set()
    for node in ET.fromstring(portfolio_bytes).findall("./Trade"):
        if node.findtext("TradeType") != "FxOption":
            continue
        trade_id = node.get("id")
        if not trade_id or trade_id in seen:
            raise UnsupportedSensitivityError("FX option risk needs unique source IDs")
        seen.add(trade_id)
        if trade_ids is not None and trade_id not in trade_ids:
            continue
        data = node.find("./FxOptionData")
        if data is None:
            raise UnsupportedSensitivityError("missing source FX option terms")
        _require_fields(data, {"OptionData", "BoughtCurrency", "BoughtAmount", "SoldCurrency", "SoldAmount"}, (), "FX option")
        option = data.find("./OptionData")
        _require_fields(option, {"LongShort", "OptionType", "Style", "Settlement", "PayOffAtExpiry", "ExerciseDates"},
                        {"PremiumAmount", "PremiumCurrency", "PremiumPayDate"}, "FX option exercise")
        if any(len(child) for child in data if child.tag != "OptionData") or any(
                len(child) for child in option if child.tag != "ExerciseDates"):
            raise UnsupportedSensitivityError("unsupported nested FX option terms")
        dates = option.findall("./ExerciseDates/ExerciseDate")
        if (len(dates) != 1 or dates[0].attrib or len(dates[0]) or len(option.find("./ExerciseDates")) != 1
                or option.findtext("Style") != "European" or option.findtext("Settlement") != "Cash"
                or option.findtext("PayOffAtExpiry", "").casefold() not in {"false", "n", "0"}
                or option.findtext("LongShort") not in {"Long", "Short"}):
            raise UnsupportedSensitivityError("only source European cash-settled FX option terms supported")
        contract = FxOptionContract(trade_id, date.fromisoformat(dates[0].text),
            option.findtext("OptionType"), data.findtext("BoughtCurrency"), float(data.findtext("BoughtAmount")),
            data.findtext("SoldCurrency"), float(data.findtext("SoldAmount")),
            1 if option.findtext("LongShort") == "Long" else -1)
        premium_nodes = tuple(option.find(name) for name in ("PremiumAmount", "PremiumCurrency", "PremiumPayDate"))
        if all(n is None for n in premium_nodes):
            premium, ccy, pay_date = 0., None, None
        elif any(n is None for n in premium_nodes):
            raise UnsupportedSensitivityError("FX option premium terms are incomplete")
        else:
            premium = float(premium_nodes[0].text)
            ccy = premium_nodes[1].text.strip().upper()
            pay_date = date.fromisoformat(premium_nodes[2].text)
            if (not isfinite(premium) or premium < 0 or ccy not in {contract.bought_currency, contract.sold_currency}):
                raise UnsupportedSensitivityError("FX option premium must identify a supported positive currency amount")
        result.append(SourceFxOption(contract, premium, ccy, pay_date))
    if not result or (trade_ids is not None and set(trade_ids) != {row.contract.trade_id for row in result}):
        raise UnsupportedSensitivityError("selected source FX option trades absent")
    hashes = [(str(path), sha256(portfolio_bytes).hexdigest()),
              (str(engine_path), sha256(engine_bytes).hexdigest())]
    if sensitivity_engine != engine_path:
        hashes.append((str(sensitivity_engine), sha256(sensitivity_engine_bytes).hexdigest()))
    return tuple(result), tuple(hashes)


def _value(option, market, variance):
    contract = option.contract
    bought, sold = contract.bought_currency, contract.sold_currency
    base = market.base_currency
    spot = fx_spot_conversion_factor(market.fx_spots_asof, bought, sold)
    value = 0.0
    if contract.expiry > market.asof:
        expiry = ql.Date.from_date(contract.expiry)
        foreign_df = float(market.discount_curves[bought].discount(expiry))
        domestic_df = float(market.discount_curves[sold].discount(expiry))
        forward = spot * foreign_df / domestic_df
        unit = ql.blackFormula(ql.Option.Call if contract.option_type == "Call" else ql.Option.Put,
                               contract.strike, forward, sqrt(variance), domestic_df)
        value = unit * contract.bought_amount * fx_spot_conversion_factor(market.fx_spots_asof, sold, base)
    if option.premium_date is not None and option.premium_date > market.asof:
        df = market.discount_curves[option.premium_currency].discount(ql.Date.from_date(option.premium_date))
        value -= option.premium_amount * df * fx_spot_conversion_factor(market.fx_spots_asof,
                                                                        option.premium_currency, base)
    return float(value * contract.position)


def reprice_market_risk_fx_options(ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
                                   trade_ids: tuple[str, ...] | None = None) -> MarketRiskFxOptionsValuation:
    """Native configured rate, FX spot and ATM-vol expiry risk on FX options.

    The existing aligned valuation is an optional caller-provided market
    state, useful when several product adapters share a single source run.
    With no supplied state the actual entrypoint's linear risk closure is
    independently built. No reference results are read by this adapter.
    """
    entrypoint = Path(ore_xml).resolve()
    if aligned is None:
        aligned = reprice_market_risk_rates_fx_scope(entrypoint)
    elif not isinstance(aligned, MarketRiskRatesFxValuation) or aligned.scope.entrypoint != entrypoint:
        raise UnsupportedSensitivityError("FX option extension needs the same aligned source entrypoint")
    scope = aligned.scope
    if trade_ids is not None and (not trade_ids or len(set(trade_ids)) != len(trade_ids)):
        raise UnsupportedSensitivityError("selected FX option IDs must be non-empty and unique")
    options, hashes = _read_fx_options(aligned, trade_ids)
    market = aligned.market.market
    vols = {}
    all_base = dict(aligned.base_nodes)
    all_shifts = list(scope.sensitivity.shifts)
    option_pairs = {}
    for option in options:
        contract = option.contract
        currencies = {contract.bought_currency, contract.sold_currency}
        if not currencies <= market.discount_curves.keys() or market.base_currency not in currencies:
            raise UnsupportedSensitivityError("FX option currencies outside aligned one-pair market scope")
        matching = [s for s in scope.sensitivity.shifts if s.key.kind == "FX_SPOT"
                    and set(s.fx_spot_binding.node_pair) == currencies]
        if len(matching) != 1:
            raise UnsupportedSensitivityError("FX option requires one explicit aligned FX spot node")
        pair = "".join(matching[0].fx_spot_binding.node_pair)
        option_pairs[contract.trade_id] = pair
        if pair not in vols:
            vol = build_market_risk_fx_volatility(scope, pair, pricing_market=market)
            vols[pair] = vol
            all_shifts.extend(vol.shifts)
            all_base.update(vol.base_nodes)
    # The bounded source scope has configured cross-gamma filters only for
    # the already aligned rates. Do not silently omit new FX vol cross axes.
    root = ET.parse(scope.sensitivity_file).getroot()
    for row in root.findall("./CrossGammaFilter/Pair"):
        if any(part.strip().startswith("FXVolatility") for part in (row.text or "").split(",")):
            raise UnsupportedSensitivityError("FX volatility cross-gamma filter outside this slice")
    needed = tuple(s.key for s in scope.sensitivity.shifts if s.key.kind in {"DISCOUNT_CURVE", "FX_SPOT"})
    states = AlignedRiskStates(aligned, needed)
    results = []
    for option in options:
        contract = option.contract
        vol = vols[option_pairs[contract.trade_id]]
        variance_cache, value_cache = {}, {}
        expiry = ql.Date.from_date(contract.expiry)

        def evaluator(nodes):
            vol_coordinate = tuple(nodes[s.key] for s in vol.shifts)
            coord = states.coordinates(nodes), vol_coordinate
            identity = stable_digest((states.identity, contract.trade_id, tuple(vol.source_sha256), coord))
            if coord in value_cache:
                return ScenarioValuation(value_cache[coord], identity, reused=1)
            state = states.state(nodes).market
            if vol_coordinate not in variance_cache:
                variance_cache[vol_coordinate] = (vol.variance(expiry, nodes, contract.strike)
                    if contract.expiry > market.asof else 0.)
            value = _value(option, state, variance_cache[vol_coordinate])
            value_cache[coord] = value
            return ScenarioValuation(value, identity, rebuilt=1)

        raw = reprice_factor_sensitivities(shifts=tuple(all_shifts), base_values=all_base,
             compute_gamma=scope.sensitivity.compute_gamma, evaluate=evaluator,
             cross_pairs=scope.sensitivity.cross_pairs)
        results.append(par_risk_trade(aligned, contract.trade_id, contract.sold_currency, raw))
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes):
        raise UnsupportedSensitivityError("FX option legal/engine sources changed during repricing")
    return MarketRiskFxOptionsValuation(aligned, tuple(results), tuple(vols.values()), tuple(all_shifts),
                                        MappingProxyType(all_base), hashes)
