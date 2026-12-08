"""Cross-currency swap risk on the shared aligned ORE simulation market."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, MarketRiskRatesFxTrade, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates, par_risk_trade
from ingot.adapters.risk_inputs.market_risk_source_identity import assert_market_risk_sources_unchanged
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import resolve_ore_fx_fixing_conventions
from ingot.cashflows.amounts import signed_coupon_amount, discounted_cashflow_value
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.indices import make_index
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.products.ccs import CCSContract, ResetNotional
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskCCSValuation:
    aligned: MarketRiskRatesFxValuation
    trades: tuple[MarketRiskRatesFxTrade, ...]
    source_sha256: tuple[tuple[str, str], ...]
    excluded_trades: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _Reset:
    spec: ResetNotional
    value_date: ql.Date
    reference_value_date: ql.Date


@dataclass(frozen=True, slots=True)
class _Coupon:
    row: object
    payment: ql.Date
    forward_start: ql.Date | None
    forward_end: ql.Date | None
    index_accrual: float | None
    reset: _Reset | None


@dataclass(frozen=True, slots=True)
class _Principal:
    row: object
    payment: ql.Date
    reset: _Reset | None


def _read_book(scope, trade_ids):
    setup = _parameters(ET.parse(scope.entrypoint).getroot().find("./Setup"), "Setup")
    port = _safe_input_file(scope.request.input_dir, setup.get("portfolioFile", ""), "selected portfolio")
    engines = _safe_input_file(scope.request.input_dir, setup.get("pricingEnginesFile", ""), "pricing engines")
    controls = dict(scope.sensitivity_controls)
    if _safe_input_file(scope.request.input_dir, controls.get("pricingEnginesFile", setup.get("pricingEnginesFile", "")),
                        "sensitivity engines") != engines:
        raise UnsupportedSensitivityError("CCS pricing and sensitivity engines differ")
    raw_port, raw_engines, raw_conventions = (path.read_bytes() for path in
        (port, engines, scope.request.conventions_file))
    entries = ET.fromstring(raw_engines).findall("./Product[@type='CrossCurrencySwap']")
    if (len(entries) != 1 or entries[0].findtext("Model") != "DiscountedCashflows"
            or entries[0].findtext("Engine") != "DiscountingCrossCurrencySwapEngine"
            or entries[0].findall("./ModelParameters/Parameter")
            or any(row.get("name") != "SensitivityTemplate" for row in entries[0].findall("./EngineParameters/Parameter"))):
        raise UnsupportedSensitivityError("source CCS needs DiscountingCrossCurrencySwapEngine")
    selected = ET.Element("Portfolio")
    for row in ET.fromstring(raw_port).findall("./Trade"):
        if row.findtext("TradeType") == "Swap" and len({leg.findtext("Currency")
                for leg in row.findall("./SwapData/LegData")}) > 1:
            if trade_ids is None or row.get("id") in trade_ids:
                selected.append(row)
    if not len(selected) or (trade_ids is not None and set(trade_ids) != {r.get("id") for r in selected}):
        raise UnsupportedSensitivityError("selected CCS trades absent")
    book = compile_exposure_ccs(ET.tostring(selected, encoding="utf-8"), raw_conventions)
    hashes = tuple((str(path), sha256(raw).hexdigest()) for path, raw in
        ((port,raw_port),(engines,raw_engines),(scope.request.conventions_file,raw_conventions)))
    conventions = resolve_ore_fx_fixing_conventions(raw_conventions, {
        row.reset_notional.source_fx_index for t in book.contracts for row in t.coupons if row.reset_notional})
    return book, conventions, hashes


def _reset(reset, conventions, asof):
    if reset is None:
        return None
    convention = conventions[reset.source_fx_index]
    value_date = convention.fixing_calendar.advance(ql.Date.from_date(reset.fixing_date),
                                                       convention.settlement_days, ql.Days)
    reference_value_date = convention.fixing_calendar.advance(
        convention.fixing_calendar.adjust(ql.Date.from_date(asof)),
        convention.settlement_days, ql.Days)
    return _Reset(reset, value_date, reference_value_date)


def _prepare(contract: CCSContract, market, conventions, at_par):
    coupons, principals = [], []
    for row in contract.coupons:
        if row.payment_date <= market.asof:
            continue
        start = end = accrual = None
        if row.index is not None:
            index = make_index(row.index, override=market.index_overrides.get(row.index))
            start, end, accrual = ql_ibor_coupon_projection_period(index,
                ql.Date.from_date(row.fixing_date), ql.Date.from_date(row.accrual_end),
                fixing_days=index.fixingDays(), at_par=at_par)
        coupons.append(_Coupon(row, ql.Date.from_date(row.payment_date), start, end, accrual,
                               _reset(row.reset_notional, conventions, market.asof)))
    for row in contract.principal_events:
        if row.payment_date > market.asof:
            principals.append(_Principal(row, ql.Date.from_date(row.payment_date), _reset(row.reset_notional, conventions, market.asof)))
    return tuple(coupons), tuple(principals)


def _reset_fx(reset: _Reset, market):
    spec = reset.spec
    key = (spec.source_fx_index, spec.fixing_date)
    old_fixing = market.fixings.get(key) if spec.fixing_date <= market.asof else None
    if old_fixing is not None:
        return old_fixing
    if spec.fixing_date < market.asof:
        raise UnsupportedSensitivityError(f"missing source historical FX reset fixing {key}")
    first, second = spec.fx_base_currency, spec.fx_quote_currency
    # Today's-market and ScenarioSimMarket FX risk quotes retain native
    # settlement-lag spot values (MarketImpl::fxSpotImpl). FxIndex forecasts
    # on fixing value dates relative to today's reference settlement date,
    # so both discount ratios are needed, including under short-end shocks.
    spot = fx_spot_conversion_factor(market.fx_spots_asof, first, second)
    if reset.value_date < reset.reference_value_date:
        raise UnsupportedSensitivityError("FX reset value date precedes spot settlement")
    source, target = market.discount_curves[first], market.discount_curves[second]
    return (spot * source.discount(reset.value_date) * target.discount(reset.reference_value_date)
            / (target.discount(reset.value_date) * source.discount(reset.reference_value_date)))


def _value(prepared, market):
    coupons, principals = prepared
    totals = []
    fx_reset_cache = {}

    def fx_reset(reset):
        key = reset.spec
        if key not in fx_reset_cache:
            fx_reset_cache[key] = _reset_fx(reset, market)
        return fx_reset_cache[key]

    for coupon in coupons:
        row = coupon.row
        notional = row.fixed_notional if coupon.reset is None else row.reset_notional.amount(fx_reset(coupon.reset))
        if row.index is None:
            rate = row.fixed_rate
        else:
            fixing = market.fixings.get((row.index, row.fixing_date)) if row.fixing_date <= market.asof else None
            if fixing is None:
                if row.fixing_date < market.asof:
                    raise UnsupportedSensitivityError(f"missing CCS historical fixing {row.index} {row.fixing_date}")
                curve = market.forwarding_curves[row.index]
                fixing = (curve.discount(coupon.forward_start) / curve.discount(coupon.forward_end) - 1.) / coupon.index_accrual
            rate = fixing + row.spread
        total = signed_coupon_amount(notional, row.accrual, rate, row.payer)
        totals.append(discounted_cashflow_value(total, market.discount_curves[row.currency].discount(coupon.payment),
            fx_spot_conversion_factor(market.fx_spots_asof, row.currency, market.base_currency)))
    for event in principals:
        row = event.row
        total = row.signed_amount(fx_reset(event.reset) if event.reset else None)
        totals.append(discounted_cashflow_value(total, market.discount_curves[row.currency].discount(event.payment),
            fx_spot_conversion_factor(market.fx_spots_asof, row.currency, market.base_currency)))
    return float(fsum(totals))


def reprice_market_risk_ccs(ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
                           trade_ids: tuple[str, ...] | None = None) -> MarketRiskCCSValuation:
    """Price every source CCS whose complete discount/index/FX risk closure is built."""
    entrypoint = Path(ore_xml).resolve()
    if aligned is None:
        aligned = reprice_market_risk_rates_fx_scope(entrypoint)
    elif not isinstance(aligned, MarketRiskRatesFxValuation) or aligned.scope.entrypoint != entrypoint:
        raise UnsupportedSensitivityError("CCS extension needs same source entrypoint")
    assert_market_risk_sources_unchanged(aligned)
    scope = aligned.scope
    book, conventions, hashes = _read_book(scope, trade_ids)
    market = aligned.market.market
    at_par = _coupon_policy(scope.entrypoint, "useAtParCouponsTrades")
    rows, excluded = [], []
    for contract in book.contracts:
        currencies = set(contract.currencies)
        indices = {row.index for row in contract.coupons if row.index}
        if not currencies <= market.discount_curves.keys() or not indices <= market.forwarding_curves.keys():
            excluded.append((contract.trade_id, "missing configured discount or projection curve closure: "
                + ",".join(sorted((currencies-market.discount_curves.keys()) | (indices-market.forwarding_curves.keys())))))
            continue
        prepared = _prepare(contract, market, conventions, at_par)
        shifts = scope.sensitivity.shifts
        needed = tuple(s.key for s in shifts if
            (s.key.kind == "DISCOUNT_CURVE" and s.key.qualifier in currencies)
            or (s.key.kind == "INDEX_CURVE" and s.key.qualifier in indices) or s.key.kind == "FX_SPOT")
        states = AlignedRiskStates(aligned, needed)
        values = {}

        def evaluate(nodes):
            coordinate = states.coordinates(nodes)
            identity = stable_digest((states.identity, contract.trade_id, hashes, coordinate))
            if coordinate in values:
                return ScenarioValuation(values[coordinate], identity, reused=1)
            value = _value(prepared, states.state(nodes).market)
            values[coordinate] = value
            return ScenarioValuation(value, identity, rebuilt=1)

        raw = reprice_factor_sensitivities(shifts=shifts, base_values=aligned.base_nodes,
            compute_gamma=scope.sensitivity.compute_gamma, cross_pairs=scope.sensitivity.cross_pairs,
            evaluate=evaluate)
        rows.append(par_risk_trade(aligned, contract.trade_id, contract.currencies[0], raw))
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path,digest in hashes):
        raise UnsupportedSensitivityError("CCS source changed during repricing")
    return MarketRiskCCSValuation(aligned, tuple(rows), hashes, tuple(excluded))
