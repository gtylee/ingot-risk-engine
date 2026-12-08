"""Additional same-currency floating/overnight swap legs on aligned risk nodes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_trade_input import _parse_leg
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.risk_inputs.market_risk_source_identity import assert_market_risk_sources_unchanged
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import (
    MarketRiskRatesFxValuation, MarketRiskRatesFxTrade, reprice_market_risk_rates_fx_scope,
)
from ingot.adapters.risk_inputs.rates_fx_extension_state import AlignedRiskStates, par_risk_trade
from ingot.cashflows.amounts import signed_coupon_amount
from ingot.cashflows.schedules import ScheduleTerms, compile_schedule, _calendar
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.conventions.indices import make_index, resolve_index
from ingot.cashflows.overnight import OvernightPeriod, OvernightCoupon, value_overnight_coupon
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_graph.cache import stable_digest
from ingot.sensitivity.repricing import ScenarioValuation, reprice_factor_sensitivities
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class MarketRiskBasisSwapValuation:
    aligned: MarketRiskRatesFxValuation
    trades: tuple[MarketRiskRatesFxTrade, ...]
    excluded_trades: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _FloatingRiskCoupon:
    currency: str
    index: str
    payment: ql.Date
    start: ql.Date
    end: ql.Date
    index_accrual: float
    fixing: object
    coupon_accrual: float
    notional: float
    payer: bool
    spread: float
    gearing: float
    overnight: bool
    historical_compound_factor: float = 1.0


def _geared_leg(raw):
    """Resolve exactly one constant gearing, then use the shared leg parser."""
    node = ET.fromstring(ET.tostring(raw))
    floating = node.find("./FloatingLegData")
    gearings = floating.findall("./Gearings")
    gearing = 1.0
    if gearings:
        if len(gearings) != 1 or gearings[0].attrib or len(gearings[0]) != 1:
            raise UnsupportedSensitivityError("floating risk supports only constant gearing")
        value = gearings[0][0]
        if value.tag != "Gearing" or len(value) or value.attrib:
            raise UnsupportedSensitivityError("unsupported time-dependent floating gearing")
        gearing = float(value.text)
        if not isfinite(gearing):
            raise UnsupportedSensitivityError("nonfinite floating gearing")
        floating.remove(gearings[0])
    overnight = resolve_index(floating.findtext("Index")).overnight
    in_arrears = False
    if overnight:
        flag = floating.find("IsInArrears")
        if flag is None:
            in_arrears = True  # native ORE default for overnight legs
        else:
            value = (flag.text or "").strip().casefold()
            if flag.attrib or len(flag) or value not in {"true", "false", "y", "n", "1", "0"}:
                raise UnsupportedSensitivityError("invalid overnight arrears flag")
            in_arrears = value in {"true", "y", "1"}
            floating.remove(flag)  # the generic term-leg parser does not own overnight computation dates
    return _parse_leg(node), gearing, in_arrears


def _overnight_prefix(index, start, end, market, index_name, payment):
    """Resolve past observation product and future telescopic start from named index."""
    if not index.isValidFixingDate(start) or not index.isValidFixingDate(end):
        raise UnsupportedSensitivityError("overnight observation boundary must be a valid fixing date")
    asof = ql.Date.from_date(market.asof)
    if start > asof:
        return start, 1.0
    schedule = ql.Schedule(start, end, ql.Period("1D"), index.fixingCalendar(),
        index.businessDayConvention(), index.businessDayConvention(), ql.DateGeneration.Backward, False)
    periods, history = [], {}
    future_start = start
    for left,right in zip(tuple(schedule),tuple(schedule)[1:]):
        key = (index_name, left.to_date())
        if left > asof or (left == asof and key not in market.fixings):
            break
        if key not in market.fixings:
            raise UnsupportedSensitivityError(f"missing historical overnight observation {key}")
        periods.append(OvernightPeriod(left.to_date(), right.to_date(), left.to_date()))
        history[left.to_date()] = market.fixings[key]
        future_start = right
    if not periods:
        return start, 1.0
    name = index.dayCounter().name()
    basis = 360 if name == "Actual/360" else 365 if name == "Actual/365 (Fixed)" else None
    if basis is None:
        raise UnsupportedSensitivityError("overnight observation day count unsupported")
    value = value_overnight_coupon(OvernightCoupon(index_name, tuple(periods), payment, 1.0, basis),
        market.asof, history, {}, today_fixing="historical" if market.asof in history else "projected")
    return future_start, 1.0 + value.amount


def _prepare(leg, gearing, in_arrears, market, at_par):
    if leg.index not in market.forwarding_curves:
        raise UnsupportedSensitivityError(f"index {leg.index} has no simulation-market projection closure")
    index = make_index(leg.index, override=market.index_overrides.get(leg.index))
    overnight = isinstance(index, ql.OvernightIndex)
    fixing_days = leg.fixing_days if leg.fixing_days_explicit else index.fixingDays()
    compiled = compile_schedule(ScheduleTerms(leg.start, leg.end, leg.tenor, leg.calendar,
        leg.convention, leg.term_convention, leg.schedule_rule, leg.end_of_month,
        leg.payment_lag, leg.payment_calendar, leg.payment_convention, leg.day_count,
        leg.notional, leg.payer, index_name=leg.index, spread=leg.spread,
        first_date=leg.first_date, next_to_last_date=leg.next_to_last_date,
        fixing_days=fixing_days))
    rows = []
    for i, row in enumerate(compiled):
        if row.payment_date <= market.asof:
            continue
        start, end = ql.Date.from_date(row.accrual_start), ql.Date.from_date(row.accrual_end)
        historical_factor = 1.0
        if overnight:
            if fixing_days != 0:
                raise UnsupportedSensitivityError("overnight risk supports only zero fixing lag")
            # QuantExt OvernightLeg in advance observes the previous coupon
            # interval (the first preceding period is calendar constructed).
            if not in_arrears:
                end = start
                start = (ql.Date.from_date(compiled[i-1].accrual_start) if i else
                         _calendar(leg.calendar).adjust(start - ql.Period(leg.tenor), ql.Preceding))
            tau = float(index.dayCounter().yearFraction(start, end))
            start, historical_factor = _overnight_prefix(index, start, end, market, leg.index, row.payment_date)
            fixing = None
        else:
            fixing_day = index.fixingCalendar().advance(start, -fixing_days, ql.Days)
            start, end, tau = ql_ibor_coupon_projection_period(index, fixing_day, end,
                fixing_days=fixing_days, at_par=at_par)
            fixing = fixing_day.to_date()
        rows.append(_FloatingRiskCoupon(leg.currency, leg.index, ql.Date.from_date(row.payment_date),
            start, end, tau, fixing, row.coupon_accrual, row.notional, row.payer,
            row.spread, gearing, overnight, historical_factor))
    return tuple(rows)


def _value(rows, market):
    pv = []
    for row in rows:
        curve = market.forwarding_curves[row.index]
        if row.overnight:
            # Full compound product under a deterministic forward curve;
            # spread is outside the product and gearing applies to interest.
            forecast_factor = 1.0 if row.start == row.end else curve.discount(row.start) / curve.discount(row.end)
            rate = (row.historical_compound_factor * forecast_factor - 1.) / row.index_accrual
        else:
            rate = market.fixings.get((row.index, row.fixing)) if row.fixing <= market.asof else None
            if rate is None:
                if row.fixing < market.asof:
                    raise UnsupportedSensitivityError("missing historical floating swap risk fixing")
                rate = (curve.discount(row.start) / curve.discount(row.end) - 1.) / row.index_accrual
        amount = signed_coupon_amount(row.notional, row.coupon_accrual, row.gearing*rate + row.spread, row.payer)
        pv.append(amount * market.discount_curves[row.currency].discount(row.payment)
                  * fx_spot_conversion_factor(market.fx_spots_asof, row.currency, market.base_currency))
    return float(fsum(pv))


def reprice_market_risk_basis_swaps(ore_xml: Path, *, aligned: MarketRiskRatesFxValuation | None = None,
                                   trade_ids: tuple[str, ...] | None = None) -> MarketRiskBasisSwapValuation:
    """Additional same-currency floating-floating or one-leg swap source scope."""
    entrypoint = Path(ore_xml).resolve()
    if aligned is None:
        aligned = reprice_market_risk_rates_fx_scope(entrypoint)
    elif not isinstance(aligned, MarketRiskRatesFxValuation) or aligned.scope.entrypoint != entrypoint:
        raise UnsupportedSensitivityError("floating risk extension needs same aligned source")
    assert_market_risk_sources_unchanged(aligned)
    scope = aligned.scope
    setup = _parameters(ET.parse(scope.entrypoint).getroot().find("./Setup"), "Setup")
    portfolio = _safe_input_file(scope.request.input_dir, setup.get("portfolioFile", ""), "portfolio")
    engines = _safe_input_file(scope.request.input_dir, setup.get("pricingEnginesFile", ""), "pricing engines")
    controls = dict(scope.sensitivity_controls)
    if _safe_input_file(scope.request.input_dir, controls.get("pricingEnginesFile", setup.get("pricingEnginesFile", "")),
                        "sensitivity engines") != engines:
        raise UnsupportedSensitivityError("floating swap pricing and risk engines differ")
    raw_portfolio, raw_engines = portfolio.read_bytes(), engines.read_bytes()
    configured = ET.fromstring(raw_engines).findall("./Product[@type='Swap']")
    if (len(configured) != 1 or configured[0].findtext("Model") != "DiscountedCashflows"
            or configured[0].findtext("Engine") != "DiscountingSwapEngine"
            or configured[0].findall("./ModelParameters/Parameter")
            or any(row.get("name") != "SensitivityTemplate" for row in configured[0].findall("./EngineParameters/Parameter"))):
        raise UnsupportedSensitivityError("floating risk requires source DiscountingSwapEngine")
    hashes = ((str(portfolio), sha256(raw_portfolio).hexdigest()), (str(engines), sha256(raw_engines).hexdigest()))
    market = aligned.market.market
    mode = _coupon_policy(scope.entrypoint, "useAtParCouponsTrades")
    declared_sim_indices = {node.text for node in ET.parse(scope.simulation_file).getroot().findall("./Market/Indices/Index")}
    rows, excluded, selected_ids = [], [], []
    for trade in ET.fromstring(raw_portfolio).findall("./Trade"):
        tid = trade.get("id")
        data = trade.find("./SwapData")
        if (trade.findtext("TradeType") != "Swap" or data is None
                or (trade_ids is not None and tid not in trade_ids)):
            continue
        raw_legs = data.findall("./LegData")
        if not raw_legs or any(l.findtext("LegType") != "Floating" for l in raw_legs):
            continue
        currencies = {leg.findtext("Currency") for leg in raw_legs}
        if len(currencies) != 1:
            continue
        selected_ids.append(tid)
        ccy = next(iter(currencies))
        indices = {leg.findtext("./FloatingLegData/Index") for leg in raw_legs}
        # ORE ScenarioSimMarket simply has no source index object in that case;
        # no fictitious flat or inferred forward curve is introduced.
        if not indices <= declared_sim_indices:
            excluded.append((tid, "source simulation market omits index " + ",".join(sorted(indices-declared_sim_indices))))
            continue
        if not indices <= market.forwarding_curves.keys() or ccy not in market.discount_curves:
            excluded.append((tid, "required discount or projection closure outside selected market"))
            continue
        if len(data) != len(raw_legs) or data.attrib:
            raise UnsupportedSensitivityError("unsupported source floating swap fields")
        prepared = tuple(coupon for raw in raw_legs for coupon in _prepare(*_geared_leg(raw), market, mode))
        shifts = scope.sensitivity.shifts
        needed = tuple(s.key for s in shifts if
            (s.key.kind == "DISCOUNT_CURVE" and s.key.qualifier == ccy)
            or (s.key.kind == "INDEX_CURVE" and s.key.qualifier in indices) or s.key.kind == "FX_SPOT")
        states = AlignedRiskStates(aligned, needed)
        cache = {}

        def evaluate(nodes):
            coord = states.coordinates(nodes)
            identity = stable_digest((states.identity, tid, hashes, coord))
            if coord in cache:
                return ScenarioValuation(cache[coord], identity, reused=1)
            cache[coord] = _value(prepared, states.state(nodes).market)
            return ScenarioValuation(cache[coord], identity, rebuilt=1)

        raw = reprice_factor_sensitivities(shifts=shifts, base_values=aligned.base_nodes,
            compute_gamma=scope.sensitivity.compute_gamma, cross_pairs=scope.sensitivity.cross_pairs, evaluate=evaluate)
        rows.append(par_risk_trade(aligned, tid, ccy, raw))
    if trade_ids is not None and set(trade_ids) != set(selected_ids):
        raise UnsupportedSensitivityError("selected additional floating swap trades absent")
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path,digest in hashes):
        raise UnsupportedSensitivityError("floating swap source changed during repricing")
    return MarketRiskBasisSwapValuation(aligned, tuple(rows), tuple(excluded), hashes)
