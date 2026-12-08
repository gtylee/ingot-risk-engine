"""Selected native European equity option risk on independent raw inputs."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.ore_equity_risk_curves import build_equity_risk_curves
from ingot.adapters.risk_inputs.ore_equity_risk_nodes import (
    EquityRiskNodeSpec, equity_volatility_at_expiry, resolve_equity_risk_nodes, source_dividend_rate,
)
from ingot.adapters.risk_inputs.ore_equity_risk_source import EquityRiskSource, EquityRiskTerms, build_equity_risk_source
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve, ore_index_zero_rate,
)
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_par_cross_currency import cross_currency_par_dependencies
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars, resolve_par_instruments
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, OREFxSpotBump, build_ore_sensitivity_market, bump_ore_discount_curve,
    bump_ore_fx_spot, ore_discount_zero_rate,
)
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquityOptionMarket, EquitySpotQuote
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market.native_inputs import DatedCurve
from ingot.market.ql_conventions import _day_counter
from ingot.market_graph.cache import stable_digest
from ingot.products.equity_option import price_equity_option
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import MarketRiskRatesFxTrade
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_conversion import ParJacobian, convert_zero_to_par, extract_par_jacobian
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class EquityOptionRiskValuation:
    source: EquityRiskSource
    terms: EquityRiskTerms
    equity_spec: EquityRiskNodeSpec
    pricing: MarketRiskRatesFxTrade
    base_nodes: Mapping[RiskFactorKey, float]
    shifts: tuple[ResolvedShift, ...]
    par_rates: Mapping[RiskFactorKey, float]
    jacobian: ParJacobian | None
    ordinary_npv: float
    dividend_rate: float
    deferred_dependencies: tuple[str, ...]


def _clock(curve):
    name = curve.dayCounter().name()
    if name.startswith("Actual/360"):
        return "A360"
    if name.startswith("Actual/365"):
        return "A365"
    raise UnsupportedSensitivityError("equity point valuation requires a supported curve clock")


def _dated(identifier: str, currency: str, asof, expiry, curve, source_identity) -> DatedCurve:
    return DatedCurve(identifier, currency, ((asof, 1.0), (expiry, float(curve.discount(ql.Date.from_date(expiry))))),
                      _clock(curve), provenance=source_identity)


def _price(terms, spec, market, forecast, dividend_rate, spot, vol, source_identity):
    contract = terms.contract
    asof, expiry = market.asof, contract.expiry
    q_asof, q_expiry = ql.Date.from_date(asof), ql.Date.from_date(expiry)
    dividend_df = exp(-dividend_rate * _day_counter(spec.dividend_clock).yearFraction(q_asof, q_expiry))
    ccy = contract.currency
    discount = market.discount_curves[ccy]
    selected = EquityOptionMarket(
        "source-equity-sensitivity",
        EquitySpotQuote(spec.spot_quote, spec.underlying, ccy, asof, spot),
        _dated(f"discount/{ccy}", ccy, asof, expiry, discount, source_identity),
        DatedCurve(f"dividend/{spec.underlying}", ccy, ((asof, 1.0), (expiry, dividend_df)),
                   spec.dividend_clock, provenance=source_identity),
        EquityBlackVolatilityPoint(spec.vol_quote, spec.underlying, ccy, asof, expiry,
                                   contract.strike, vol, spec.vol_clock),
        source_identity, forecast_curve=_dated(f"forecast/{spec.forecast_curve}", ccy,
                                               asof, expiry, forecast, source_identity))
    local = price_equity_option(contract, selected).npv
    if terms.premium and terms.premium_date > asof:
        local -= contract.position * terms.premium * discount.discount(ql.Date.from_date(terms.premium_date))
    return local * fx_spot_conversion_factor(market.fx_spots_asof, ccy, market.base_currency)


def _reprice(source: EquityRiskSource, terms: EquityRiskTerms) -> EquityOptionRiskValuation:
    spec = resolve_equity_risk_nodes(source, terms)
    request = source.request
    local, base = spec.currency, request.context.base_currency
    if local == base:
        raise UnsupportedSensitivityError("this equity par report slice requires a configured FX conversion pair")
    role = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    currencies, indices = cross_currency_par_dependencies(source.sensitivity_file, request.conventions_file,
                                                           {local}, base)
    if currencies - {local, base}:
        raise UnsupportedSensitivityError("equity rate-par closure spans more than one FX pair")
    scoped = resolve_market_risk_sensitivity_scope(
        source.sensitivity_file, audit_market_risk_entrypoint(source.entrypoint), request,
        {frozenset((local, base))}, currencies, indices)
    rate_fx = scoped.sensitivity.shifts
    rates = tuple(s for s in rate_fx if s.key.kind != "FX_SPOT")
    if any(s.kind != "absolute" or s.scheme != "forward" for s in rates):
        raise UnsupportedSensitivityError("equity curve risk requires absolute forward rate shifts")
    projection_ids = {}
    for name in indices:
        ref = role.objects["IndexForwardingCurves"].values.get(name, "")
        if not ref.startswith("Yield/") or len(ref.split("/")) != 3:
            raise UnsupportedSensitivityError("equity par helper projection curve missing")
        projection_ids[name] = ref.split("/")[-1]
    raw = build_equity_risk_curves(source, {local, base}, {spec.forecast_curve},
                                   projections=projection_ids, equity_quote_ids=spec.quote_ids)
    source_market = raw.market
    if not spec.quote_ids <= raw.raw_quotes.keys():
        raise UnsupportedSensitivityError("selected equity spot, forward or volatility quote missing")
    market_data = raw.raw_quotes
    source_spot, source_vol = market_data[spec.spot_quote], market_data[spec.vol_quote]
    if source_spot <= 0 or source_vol <= 0:
        raise UnsupportedSensitivityError("raw equity spot and volatility must be positive")
    source_identity = stable_digest((source.source_sha256,
        tuple((key, market_data[key]) for key in sorted(spec.quote_ids))))
    asof = ql.Date.from_date(request.context.asof)
    forecast = raw.source_curves[spec.forecast_curve]
    dividend = source_dividend_rate(spec, asof, forecast, market_data)
    curve_mode = _coupon_policy(source.entrypoint, "useAtParCouponsCurves")
    trade_mode = _coupon_policy(source.entrypoint, "useAtParCouponsTrades")
    instruments = resolve_par_instruments(source.sensitivity_file, request.conventions_file,
                                           rates, source_market.index_overrides, base_currency=base)
    discount_dates, index_dates = {}, {}
    if source.align_pillars:
        _, pillars = par_quotes_and_pillars(instruments, source_market, at_par=trade_mode, value=False)
        for instrument in instruments:
            grid = discount_dates if instrument.key.kind == "DISCOUNT_CURVE" else index_dates
            grid.setdefault(instrument.key.qualifier, {})[instrument.tenor] = pillars[instrument.key]
    sim = build_ore_sensitivity_market(source.simulation_file, source_market, curve_coupon_mode=curve_mode,
                                       required_index_names=tuple(indices),
                                       aligned_discount_dates=discount_dates, aligned_index_dates=index_dates)
    base_nodes, tenors = {}, {}
    for shift in rate_fx:
        key = shift.key
        if key.kind == "FX_SPOT":
            binding = shift.fx_spot_binding
            base_nodes[key] = binding.node_value_from_source(sim.market.fx_spots_asof[binding.source_pair])
        else:
            is_discount = key.kind == "DISCOUNT_CURVE"
            tenor = key.coordinate_value("pillar" if is_discount else "tenor")
            base_nodes[key] = (ore_discount_zero_rate if is_discount else ore_index_zero_rate)(
                sim, key.qualifier, tenor)
            tenors.setdefault((key.kind, key.qualifier), []).append(tenor)
    base_nodes.update({s.key: source_spot if s.key.kind == "EQUITY_SPOT" else source_vol for s in spec.shifts})
    all_shifts = (*rate_fx, *spec.shifts)

    def state(nodes):
        market = sim
        for shift in rate_fx:
            key = shift.key
            before = base_nodes[key]
            change = nodes.get(key, before) - before
            if change == 0:
                continue
            direction = "up" if change > 0 else "down"
            size = abs(change) if shift.kind == "absolute" else abs(change / before)
            if key.kind == "FX_SPOT":
                market = bump_ore_fx_spot(market, OREFxSpotBump(shift.fx_spot_binding, size, shift.kind, direction))
            elif key.kind == "DISCOUNT_CURVE":
                market = bump_ore_discount_curve(market, OREDiscountCurveBump(
                    key.qualifier, key.coordinate_value("pillar"), tuple(tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
            else:
                market = bump_ore_index_curve(market, OREIndexCurveBump(
                    key.qualifier, key.coordinate_value("tenor"), tuple(tenors[(key.kind, key.qualifier)]),
                    size, shift.kind, direction))
        return market.market

    def evaluate(nodes):
        market = state(nodes)
        vol = equity_volatility_at_expiry(spec, asof, ql.Date.from_date(terms.contract.expiry), nodes)
        value = _price(terms, spec, market, forecast, dividend, nodes[spec.shifts[0].key], vol, source_identity)
        return ScenarioValuation(value, stable_digest((source_identity, tuple(nodes.values()))), rebuilt=1)

    result = reprice_factor_sensitivities(
        shifts=all_shifts, base_values=base_nodes, compute_gamma=scoped.sensitivity.compute_gamma,
        evaluate=evaluate, cross_pairs=scoped.sensitivity.cross_pairs)
    raw_nodes = {s.key: base_nodes[s.key] for s in rates}
    raw_sizes = {s.key: s.size for s in rates}
    raw_pnl = {f.shift.key: f.delta_pnl for f in result.factors if f.shift.key in raw_nodes}
    converted = {f.shift.key: f.delta_pnl for f in result.factors if f.shift.key not in raw_nodes}
    par_rates, jac = {}, None
    # Native optimiseRiskFactors excludes entirely inactive rate blocks.
    # Do not claim a par matrix for a zero-valued, non-responsive option.
    if any(abs(v) > source.threshold for v in raw_pnl.values()):
        def par_quotes(nodes):
            return par_quotes_and_pillars(instruments, state(nodes), at_par=trade_mode)[0]
        par_rates = par_quotes(raw_nodes)
        jac = extract_par_jacobian(raw_nodes, tuple(raw_nodes), raw_sizes, par_quotes,
                                   scoped.registry, selected_market=role, difference_scheme="forward")
        converted.update(convert_zero_to_par(jac, scoped.registry, raw_pnl, raw_sizes, raw_sizes,
                                             selected_market=role))
    else:
        converted.update(raw_pnl)
    base_to_trade = fx_spot_conversion_factor(sim.market.fx_spots_asof, base, local)
    ordinary = _price(terms, spec, source_market, forecast, dividend, source_spot, source_vol, source_identity)
    if not all(isfinite(v) for v in converted.values()):
        raise UnsupportedSensitivityError("equity par conversion produced nonfinite risk")
    return EquityOptionRiskValuation(
        source, terms, spec, MarketRiskRatesFxTrade(terms.contract.trade_id, local, base_to_trade,
                                                   result, MappingProxyType(converted)),
        MappingProxyType(base_nodes), tuple(all_shifts), MappingProxyType(par_rates), jac, ordinary,
        dividend, (f"equity forecast curve {spec.forecast_curve} retained at source value; no separate forecast-node risk",
                   "source SimulateDividendYield is false; no dividend node shock generated"))


def reprice_market_risk_equity_scope(ore_xml: Path) -> tuple[EquityOptionRiskValuation, ...]:
    """Reprice the original source European equity options; other trades remain excluded."""
    source = build_equity_risk_source(ore_xml)
    result = tuple(_reprice(source, terms) for terms in source.terms)
    source.require_current()
    return result
