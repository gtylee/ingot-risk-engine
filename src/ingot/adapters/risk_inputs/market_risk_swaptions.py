"""Configured raw European physical swaption rates and ATM volatility risk."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar, _period
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.product_inputs.ore_physical_exercise import (
    CashObservationExerciseContract, PhysicalExerciseContract,
    resolve_ore_cash_exercise_trade, resolve_ore_physical_exercise_trade,
)
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.market_risk_source_identity import (
    assert_market_risk_sources_unchanged, market_risk_engine_files,
)
from ingot.adapters.risk_inputs.market_risk_swaption_volatility import (
    SwaptionRiskVolatility, build_market_risk_swaption_volatility,
)
from ingot.adapters.risk_inputs.market_risk_swaption_center import configured_swaption_smile_center
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxTrade, MarketRiskRatesFxValuation, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates, par_risk_trade
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.lifecycle.exercise import ExerciseSettlement, ExerciseStyle, SettlementMethod
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.products.bermudan_swaption import _schedules
from ingot.products.multileg_swaption import MultiLegSwaptionSpec, OptionLeg, price_multileg_swaption
from ingot.products.swap_leg_builder import build_nonstandard_swap
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskSwaptionsValuation:
    aligned: MarketRiskRatesFxValuation
    trades: tuple[MarketRiskRatesFxTrade, ...]
    volatility: tuple[SwaptionRiskVolatility, ...]
    shifts: tuple[ResolvedShift, ...]
    base_nodes: Mapping[RiskFactorKey, float]
    source_sha256: tuple[tuple[str, str], ...]
    pricing_npvs: Mapping[str, float]

    @property
    def reported_shift_overrides(self) -> Mapping[RiskFactorKey, float]:
        """Native CSV zero sentinel for target shifts absent from full grid."""
        return MappingProxyType({shift.key: 0.0 for vol in self.volatility
            if not vol.native_shift_size_available for shift in vol.shifts})


def _contracts(aligned, trade_ids, *, ore_xml_compatibility: bool = False):
    assert_market_risk_sources_unchanged(aligned)
    scope = aligned.scope
    setup = _parameters(ET.parse(scope.entrypoint).getroot().find("./Setup"), "Setup")
    p = _safe_input_file(scope.request.input_dir, setup.get("portfolioFile", ""), "selected portfolio")
    e, sensitivity_engine = market_risk_engine_files(scope)
    portfolio, engines = p.read_bytes(), e.read_bytes()
    sensitivity_engines = sensitivity_engine.read_bytes()
    price_rows = ET.fromstring(engines).findall("./Product[@type='EuropeanSwaption']")
    sensitivity_rows = ET.fromstring(sensitivity_engines).findall("./Product[@type='EuropeanSwaption']")
    if (len(price_rows) != 1 or len(sensitivity_rows) != 1
            or not _valid_swaption_engine_row(price_rows[0], template_required=False)
            or not _valid_swaption_engine_row(sensitivity_rows[0], template_required=True)):
        raise UnsupportedSensitivityError("requires matching normal European swaption pricing and sensitivity engines")
    # The aligned rate states intentionally use the source default shifts.
    # Never apply a trade-specific template to volatility while silently
    # leaving its keyed rate/spot overrides unapplied.
    template = _selected_sensitivity_template(
        price_rows[0], sensitivity_rows[0], ore_xml_compatibility=ore_xml_compatibility)
    risk = ET.parse(scope.sensitivity_file).getroot()
    for section in ("DiscountCurves", "IndexCurves", "FxSpots"):
        if any(n.get("key") == template for n in risk.findall(f"./{section}/*/*")):
            raise UnsupportedSensitivityError("swaption template uses unrepresented rate/spot overrides")
    contracts = []
    for trade in ET.fromstring(portfolio).findall("./Trade"):
        if trade.findtext("TradeType") != "Swaption" or (
                trade_ids is not None and trade.get("id") not in trade_ids):
            continue
        try:
            contract_source = deepcopy(trade)
            for exercise_date in contract_source.findall("./SwaptionData/OptionData/ExerciseDates/ExerciseDate"):
                value = (exercise_date.text or "").strip()
                if len(value) == 8 and value.isdigit():
                    exercise_date.text = datetime.strptime(value, "%Y%m%d").date().isoformat()
            for floating in contract_source.findall("./SwaptionData/LegData/FloatingLegData"):
                arrears = (floating.findtext("IsInArrears") or "false").strip().casefold()
                if arrears not in {"false", "n", "0"}:
                    raise ValueError("in-arrears underlying coupons are outside this swaption slice")
                fixing = floating.findtext("FixingDays")
                index_name = (floating.findtext("Index") or "").strip()
                if fixing is not None and int(fixing) != make_index(index_name).fixingDays():
                    raise ValueError("underlying fixing days differ from the selected index convention")
                for field in ("IsInArrears", "FixingDays"):
                    node = floating.find(field)
                    if node is not None:
                        floating.remove(node)
            settlement = (contract_source.findtext("./SwaptionData/OptionData/Settlement") or "Cash").strip()
            resolver = (resolve_ore_cash_exercise_trade if settlement in {"Cash", "C"}
                        else resolve_ore_physical_exercise_trade)
            contract = resolver(contract_source, asof=scope.request.context.asof,
                calendar_resolver=_calendar, day_counter_resolver=day_counter, index_resolver=make_index)
        except (ValueError, RuntimeError) as exc:
            raise UnsupportedSensitivityError(f"unsupported source swaption {trade.get('id')}: {exc}") from exc
        terms = contract.terms
        if (terms.style != ExerciseStyle.EUROPEAN or terms.exercise_fees or terms.mid_coupon_exercise
                or terms.notice_dates != terms.effective_exercise_dates or terms.option_payment_dates != terms.effective_exercise_dates):
            raise UnsupportedSensitivityError("only full European single-date swaption risk")
        contracts.append(contract)
    if not contracts or (trade_ids is not None and set(trade_ids) != {c.trade_id for c in contracts}):
        raise UnsupportedSensitivityError("selected swaption risk trades absent")
    hashes = [(str(p), sha256(portfolio).hexdigest()), (str(e), sha256(engines).hexdigest())]
    if sensitivity_engine != e:
        hashes.append((str(sensitivity_engine), sha256(sensitivity_engines).hexdigest()))
    return tuple(contracts), template, tuple(hashes)


def _valid_swaption_engine_row(row, *, template_required: bool) -> bool:
    if (row.attrib != {"type": "EuropeanSwaption"}
            or row.findtext("Model", "").strip() != "BlackBachelier"
            or row.findtext("Engine", "").strip() != "BlackBachelierSwaptionEngine"
            or len(row.findall("./ModelParameters/Parameter"))
            or set(child.tag for child in row) != {"Model", "ModelParameters", "Engine", "EngineParameters"}):
        return False
    params = row.findall("./EngineParameters/Parameter")
    if template_required:
        return len(params) == 1 and params[0].get("name") == "SensitivityTemplate" and bool(params[0].text)
    # ORE's pricing-engine template is optional. Missing and whitespace-empty
    # values both bind the trade to the unkeyed/default sensitivity settings.
    return not params or (len(params) == 1 and params[0].get("name") == "SensitivityTemplate")


def _selected_sensitivity_template(pricing_row, sensitivity_row, *, ore_xml_compatibility: bool):
    """Select the volatility shift template at the appropriate API boundary.

    Direct adapter callers retain the explicit sensitivity-local selector.
    The ORE XML report route instead mirrors the pinned native
    PricingAnalytic, which constructs SensitivityAnalysis from the top-level
    pricing engine and does not consume the sensitivity-local selector.
    """
    selected_row = pricing_row if ore_xml_compatibility else sensitivity_row
    params = selected_row.findall("./EngineParameters/Parameter")
    if ore_xml_compatibility:
        # The empty identifier is ORE's default/unkeyed template. Keep it
        # distinct from a local sensitivity template such as SwaptionOnly.
        if not params:
            return ""
        if len(params) != 1 or params[0].get("name") != "SensitivityTemplate":
            raise UnsupportedSensitivityError("ORE XML swaption sensitivity template is malformed")
        return (params[0].text or "").strip()
    if (len(params) != 1 or params[0].get("name") != "SensitivityTemplate"
            or not (params[0].text or "").strip()):
        raise UnsupportedSensitivityError("requires unambiguous swaption sensitivity template")
    return (params[0].text or "").strip()


def _value(contract: PhysicalExerciseContract | CashObservationExerciseContract, market, volatility):
    u = contract.underlying
    currency, index = u.currency, u.projection_index_id
    discount = ql.YieldTermStructureHandle(market.discount_curves[currency])
    projection = ql.YieldTermStructureHandle(market.forwarding_curves[index])
    fixed, floating = _schedules(u, allow_resolved=True)
    swap = build_nonstandard_swap(u, fixed, floating, forwarding_curve=projection)
    terms = contract.terms
    settlement_type = ql.Settlement.Cash if terms.settlement == ExerciseSettlement.CASH else ql.Settlement.Physical
    settlement_method = {
        SettlementMethod.PAR_YIELD_CURVE: ql.Settlement.ParYieldCurve,
        SettlementMethod.COLLATERALIZED_CASH_PRICE: ql.Settlement.CollateralizedCashPrice,
        SettlementMethod.PHYSICAL_OTC: ql.Settlement.PhysicalOTC,
    }.get(terms.settlement_method)
    if settlement_method is None:
        raise UnsupportedSensitivityError("swaption settlement method is outside this source slice")
    result = price_multileg_swaption(MultiLegSwaptionSpec(
        ql.Date.from_date(market.asof), ql.Date.from_date(contract.terms.notice_dates[0]),
        (OptionLeg(tuple(swap.fixedLeg()), u.payer), OptionLeg(tuple(swap.floatingLeg()), not u.payer)),
        discount, volatility, settlement_type, settlement_method, 1.0 if contract.long else -1.,
        abs(contract.signed_premium), ql.Date.from_date(contract.premium_date) if contract.signed_premium else None))
    return result.total_pv * fx_spot_conversion_factor(market.fx_spots_asof, currency, market.base_currency)


def _strike_spread(contract, market, scope, source):
    """Return the source cube coordinate around its configured swap-index fixing."""
    u = contract.underlying
    fixed, _ = _schedules(u, allow_resolved=True)
    fixed_rates = u.fixed_rates or (u.fixed_rate,)
    if len(set(fixed_rates)) != 1:
        raise UnsupportedSensitivityError("non-flat fixed rates are outside source strike-spread risk")
    start, end = fixed[0], fixed[-1]
    months = (end.year() - start.year()) * 12 + end.month() - start.month()
    term = ql.Period(months, ql.Months)
    if months <= 0 or abs(end - (start + term)) > 7:
        raise UnsupportedSensitivityError("source swaption risk requires a whole-month underlying term")
    expiry = ql.Date.from_date(contract.terms.notice_dates[0])
    center = configured_swaption_smile_center(scope, market, source, u.currency, expiry, term)
    return expiry, term, float(fixed_rates[0] - center)


def _volatility_structure(source, expiry, term, spread, nodes):
    value = source.volatility(expiry, term, spread, nodes)
    return ql.ConstantSwaptionVolatility(source.source_surface.referenceDate(),
        source.source_surface.calendar(), source.source_surface.businessDayConvention(),
        value, source.source_surface.dayCounter(), ql.Normal)


def _source_volatility_structure(source, expiry, term, spread):
    """Use the raw pricing cube for ordinary NPV, before simulation-grid rebuild."""
    value = source.source_volatility(expiry, term, spread)
    return ql.ConstantSwaptionVolatility(source.source_surface.referenceDate(),
        source.source_surface.calendar(), source.source_surface.businessDayConvention(),
        value, source.source_surface.dayCounter(), ql.Normal)


def reprice_market_risk_swaptions(ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
                                  trade_ids: tuple[str, ...] | None = None) -> MarketRiskSwaptionsValuation:
    """Reprice a direct adapter request using its explicit local selector."""
    return _reprice_market_risk_swaptions(
        ore_xml, aligned=aligned, trade_ids=trade_ids, ore_xml_compatibility=False)


def _reprice_market_risk_swaptions_from_ore_xml(
    ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
    trade_ids: tuple[str, ...] | None = None,
) -> MarketRiskSwaptionsValuation:
    """Apply the pinned ORE XML sensitivity-template binding for report orchestration."""
    return _reprice_market_risk_swaptions(
        ore_xml, aligned=aligned, trade_ids=trade_ids, ore_xml_compatibility=True)


def _reprice_market_risk_swaptions(
    ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
    trade_ids: tuple[str, ...] | None = None, ore_xml_compatibility: bool,
) -> MarketRiskSwaptionsValuation:
    """Reprice raw European physical swaptions on aligned ORE risk states.

    Pricing market NPVs are separate from simulation-grid base NPVs. This
    bounded normal/ATM adapter has no model calibration or reference-output
    dependency, and never treats a reconstructed curve as a source curve.
    """
    entry = Path(ore_xml).resolve()
    if aligned is None:
        aligned = reprice_market_risk_rates_fx_scope(entry)
    elif not isinstance(aligned, MarketRiskRatesFxValuation) or aligned.scope.entrypoint != entry:
        raise UnsupportedSensitivityError("swaption risk requires same aligned entrypoint")
    if trade_ids is not None and (not trade_ids or len(set(trade_ids)) != len(trade_ids)):
        raise UnsupportedSensitivityError("swaption IDs must be nonempty and unique")
    scope = aligned.scope
    contracts, template, hashes = _contracts(
        aligned, trade_ids, ore_xml_compatibility=ore_xml_compatibility)
    market = aligned.market.market
    all_nodes, all_shifts, vols = dict(aligned.base_nodes), list(scope.sensitivity.shifts), {}
    for contract in contracts:
        u = contract.underlying
        if u.currency not in market.discount_curves or u.projection_index_id not in market.forwarding_curves:
            raise UnsupportedSensitivityError("swaption named curve outside aligned market")
        if not any(s.key.kind == "DISCOUNT_CURVE" and s.key.qualifier == u.currency
                   for s in scope.sensitivity.shifts) or not any(
                    s.key.kind == "INDEX_CURVE" and s.key.qualifier == u.projection_index_id
                    for s in scope.sensitivity.shifts):
            raise UnsupportedSensitivityError("swaption discount/projection risk axis outside aligned market")
        if u.currency not in vols:
            vol = build_market_risk_swaption_volatility(scope, u.currency, template)
            vols[u.currency] = vol
            all_nodes.update(vol.base_nodes)
            all_shifts.extend(vol.shifts)
    for row in ET.parse(scope.sensitivity_file).getroot().findall("./CrossGammaFilter/Pair"):
        if any(part.strip().startswith("SwaptionVolatility") for part in (row.text or "").split(",")):
            raise UnsupportedSensitivityError("swaption vol cross filter outside scope")
    # Unaligned original pricing curves are distinct from the sensitivity grid.
    curve_mode = _coupon_policy(entry, "useAtParCouponsCurves")
    trade_mode = _coupon_policy(entry, "useAtParCouponsTrades")
    with source_curve_ql_state(market.asof, at_par_coupons=curve_mode):
        raw_market = build_market_risk_cross_currency_market(entry, scope.request, scope.sensitivity.shifts).market
    pricing, results = {}, []
    with source_curve_ql_state(market.asof, at_par_coupons=trade_mode):
        for contract in contracts:
            u = contract.underlying
            vol = vols[u.currency]
            expiry, term, spread = _strike_spread(contract, raw_market, scope, vol)
            pricing[contract.trade_id] = _value(contract, raw_market,
                _source_volatility_structure(vol, expiry, term, spread))
            needed = tuple(s.key for s in scope.sensitivity.shifts if
                (s.key.kind == "DISCOUNT_CURVE" and s.key.qualifier == u.currency)
                or (s.key.kind == "INDEX_CURVE" and s.key.qualifier == u.projection_index_id)
                or s.key.kind == "FX_SPOT")
            states = AlignedRiskStates(aligned, needed)
            values = {}

            def evaluate(nodes):
                vc = tuple(nodes[s.key] for s in vol.shifts)
                coord = states.coordinates(nodes), vc
                identity = stable_digest((states.identity, contract.trade_id, vol.source_sha256, hashes, coord))
                if coord in values:
                    return ScenarioValuation(values[coord], identity, reused=1)
                scenario_market = states.state(nodes).market
                value = _value(contract, scenario_market,
                    _volatility_structure(vol, expiry, term, spread, nodes))
                values[coord] = value
                return ScenarioValuation(value, identity, rebuilt=1)

            raw = reprice_factor_sensitivities(shifts=all_shifts, base_values=all_nodes,
                compute_gamma=scope.sensitivity.compute_gamma, evaluate=evaluate,
                cross_pairs=scope.sensitivity.cross_pairs)
            results.append(par_risk_trade(aligned, contract.trade_id, u.currency, raw))
    assert_market_risk_sources_unchanged(aligned)
    hashes = tuple(dict(hashes + tuple(pair for vol in vols.values() for pair in vol.source_sha256)).items())
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes):
        raise UnsupportedSensitivityError("swaption sources changed during repricing")
    return MarketRiskSwaptionsValuation(aligned, tuple(results), tuple(vols.values()), tuple(all_shifts),
        MappingProxyType(all_nodes), hashes, MappingProxyType(pricing))
