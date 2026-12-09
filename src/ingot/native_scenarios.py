"""In-memory single-currency LGM scenarios, exact swap marks and static XVA."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from typing import Mapping

import numpy as np

from ingot.cashflows.native_swaps import native_swap_schedule
from ingot.cashflows.schedules import compile_schedule
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.conventions.indices import make_index, resolve_index
from ingot.curve_views import curve_fingerprint
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure import (
    CreditInputs, TradeMarkCube, NettingAssignments, deflate_marks,
    numeraire_paths_from_scenario, aggregate_exposures, aggregate_raw_exposures,
    compute_cva_dva,
)
from ingot.market.native_scenario_curves import NativeScenarioCurve, process_time
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_swap_paths import (
    IndexPeriod, IndexBackfill, LgmSwapPathBindings, price_lgm_swap_path_marks,
)
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.cross_asset_paths import simulate_cross_asset_paths
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint
from ingot.simulation.sobol_bridge import SobolBridgeStream


def _compile(request: AnalyticsRequest) -> tuple[CashflowSpec, ...]:
    return compile_native_swap_cashflows(request.portfolio.trades, request.settings)


def compile_native_swap_cashflows(trades, settings) -> tuple[CashflowSpec, ...]:
    """Shared native indexed swap schedule compilation."""
    if settings.include_settlement_date_flows:
        raise UnsupportedAnalyticsError("native XVA uses ex-payment marks, excluding today's settlements")
    if settings.use_at_par_coupons_trades:
        raise UnsupportedAnalyticsError("native LGM currently supports indexed term coupons, not at-par coupons")
    flows = []
    for trade in trades:
        if not isinstance(trade, Swap) or len(trade.legs) < 2:
            raise UnsupportedAnalyticsError("native LGM requires swaps with at least two legs")
        for number, leg in enumerate(trade.legs, 1):
            terms = native_swap_schedule(leg)
            if leg.leg_type == "fixed" and leg.spread != 0:
                raise UnsupportedAnalyticsError("native LGM does not support a fixed leg spread")
            if leg.leg_type == "float" and resolve_index(leg.index).overnight:
                raise UnsupportedAnalyticsError("native LGM overnight path coupons are not yet supported")
            for coupon in compile_schedule(terms):
                index = coupon.index_dates
                flows.append(CashflowSpec(
                    trade.trade_id, number, coupon.number, coupon.payment_date,
                    coupon.accrual_start, coupon.accrual_end, coupon.coupon_accrual,
                    coupon.notional, coupon.payer, leg.currency,
                    fixed_rate=coupon.fixed_rate, index=leg.index if index else None,
                    spread=coupon.spread, fixing_date=index.fixing_date if index else None,
                    index_maturity_date=index.maturity_date if index else None,
                    index_value_date=index.value_date if index else None,
                    index_accrual=index.index_accrual if index else None,
                    index_day_count=index.convention.day_count if index else None,
                    coupon_day_count=terms.coupon_day_count,
                ))
    return tuple(flows)


def _market(request: AnalyticsRequest, flows: tuple[CashflowSpec, ...],
            curves: Mapping[str, DatedDiscountCurveInput]) -> LgmScenarioMarket:
    model = request.model
    if request.scenario is None or model is None:
        raise UnsupportedAnalyticsError("simulation requires explicit model and scenario configuration")
    ccy = request.context.base_currency
    if model.currencies != (ccy,) or model.fx_factors:
        raise UnsupportedAnalyticsError("native LGM scenarios currently require one reporting currency")
    market, _ = build_native_lgm_market(request, flows, curves, initial_fx_spots={})
    return market


def build_native_lgm_market(request, flows: tuple[CashflowSpec, ...],
                            curves: Mapping[str, DatedDiscountCurveInput], *,
                            initial_fx_spots: Mapping[str, float],
                            additional_payment_dates=()):
    """Exact native event grid, dated curves, ordered stream and LGM state.

    Existing single-currency public route retains its original guard and
    fingerprint. Opt-in cross-currency source supplies oriented FX spots.
    """
    asof, ccy = request.context.asof, request.context.base_currency
    config, model = request.scenario, request.model
    if config is None or model is None:
        raise UnsupportedAnalyticsError("simulation requires explicit model and scenario configuration")
    currencies = model.currencies
    if any(model.model_discount_curves[code] != request.market_configuration.discount_curves[code]
           for code in currencies):
        raise UnsupportedAnalyticsError(
            "native LGM requires the model discount curve to be the selected pricing discount curve")
    params = tuple((code, model.rate_parameters[code]) for code in currencies)
    if any(not p.provenance.startswith("manual-") for _, p in params):
        raise UnsupportedAnalyticsError(
            "native LGM requires explicitly supplied parameters; calibrated-source linkage is not yet supported")
    if config.observation_dates[0] != asof:
        raise ValueError("scenario observations must start on valuation date")
    payment_dates = {flow.pay_date for flow in flows if flow.pay_date > asof}
    payment_dates.update(d for d in additional_payment_dates if d > asof)
    if payment_dates and max(payment_dates) > config.observation_dates[-1]:
        raise ValueError("scenario observation horizon must cover all future payments")
    dates = set(config.observation_dates) | payment_dates
    dates.update(flow.fixing_date for flow in flows if flow.pay_date > asof
                 and flow.fixing_date is not None and flow.fixing_date > asof)
    grid_dates = tuple(sorted(dates))
    grid = SimulationGrid(grid_dates,
        tuple(process_time(model.process_clock, asof, day) for day in grid_dates),
        model.process_clock)
    discount_ids = {code:model.model_discount_curves[code] for code in currencies}
    index_ids = {flow.index for flow in flows if flow.index is not None and flow.pay_date > asof}
    projection_ids = {index: request.market_configuration.projection_curves[index]
                      for index in index_ids}
    index_ccys = {flow.index:flow.currency for flow in flows if flow.index in index_ids}
    through = max((grid_dates[-1], *(flow.index_maturity_date for flow in flows
                  if flow.index_maturity_date is not None and flow.pay_date > asof)))
    views = {ref: NativeScenarioCurve(curves[ref], model.process_clock, through)
             for ref in set(discount_ids.values()) | set(projection_ids.values())}
    model_curves = tuple((code,views[discount_ids[code]]) for code in currencies)
    spec = CrossAssetLgmSpec(ccy, currencies, params, model_curves,
                             model.fx_factors, model.correlation, "LGM", model.process_clock)
    path_ids = tuple(range(config.path_count))
    stream = SobolBridgeStream(config.seed, grid.model_times, spec.factor_order, path_ids, "lgm")
    samples = simulate_cross_asset_paths(spec, grid, stream, config.path_count,
        initial_rate_states={code:0.0 for code in currencies}, initial_fx_spots=initial_fx_spots)
    states = {code:samples.rate(code) for code in currencies}
    models = {code:LGM1F(p) for code,p in params}
    numeraires = {code:np.vstack([models[code].numeraire(t,states[code][i],views[discount_ids[code]])
                        for i,t in enumerate(grid.model_times)]) for code in currencies}
    fx = {factor.pair:np.exp(samples.fx_log_spot(factor.pair)) for factor in model.fx_factors}
    fps = {ref: curve_fingerprint(curve, grid_dates, grid.model_times)
           for ref, curve in views.items()}
    for code,ref in discount_ids.items():
        if code in fps and fps[code] != fps[ref]:
            raise ValueError("curve identifiers cannot conflict with the model currency binding")
        fps[code] = fps[ref]
    param_fps = {code:parameter_fingerprint(p) for code,p in params}
    # Preserve exact historical single-currency identity. The wider source
    # additionally fingerprints ordered FX factors and oriented input spots.
    if currencies==(ccy,) and not model.fx_factors:
        parameter_identity=param_fps[ccy]
    else:
        parameter_identity=(tuple(param_fps.items()),model.fx_factors,
                            tuple((f.pair,initial_fx_spots[f.pair]) for f in model.fx_factors))
    fingerprints = (request.context, request.market_configuration.configuration_id,
                    tuple(sorted(fps.items())), tuple(sorted(projection_ids.items())),
                    parameter_identity, config.seed, stream.algorithm,
                    grid_dates, grid.model_times, path_ids, model.correlation)
    model_identity = sha256(repr(fingerprints).encode()).hexdigest()
    identity = ScenarioIdentity(f"native-lgm:{model_identity}", ccy, ccy, "LGM",
                                asof, grid.model_clock, path_ids)
    paths = ScenarioPaths(states, fx, numeraires, grid, path_ids,
                          ccy, ccy, "LGM", identity, param_fps,
                          model_identity, fps, _grid_fingerprint(grid))
    market = LgmScenarioMarket(paths, spec,
        {code:LgmCurveBinding(code,ref,views[ref]) for code,ref in discount_ids.items()},
        {index:LgmCurveBinding(index_ccys[index],ref,views[ref]) for index,ref in projection_ids.items()})
    return market,samples


def _bindings(request: AnalyticsRequest, flows: tuple[CashflowSpec, ...],
              market: LgmScenarioMarket) -> LgmSwapPathBindings:
    asof = request.context.asof
    indices, leg_days, periods, backfills, observed = {}, {}, {}, {}, {}
    legs = {(trade.trade_id, i): leg for trade in request.portfolio.trades if isinstance(trade,Swap)
            for i, leg in enumerate(trade.legs, 1)}
    for flow in flows:
        if flow.index is None or flow.pay_date <= asof:
            continue
        name, fixing = flow.index, flow.fixing_date
        if name not in indices:
            indices[name] = make_index(name)
        leg = legs[(flow.trade_id, flow.leg_no)]
        leg_days[(flow.trade_id, flow.leg_no)] = (
            leg.fixing_days if leg.fixing_days_explicit else indices[name].fixingDays())
        period = IndexPeriod(flow.index_value_date, flow.index_maturity_date, flow.index_accrual)
        if fixing <= asof:
            key = (name, fixing)
            if fixing == asof and request.settings.today_fixing == "projected":
                observed[key] = float(market.forward_rate(
                    name, asof, period.value_date, period.maturity_date, period.accrual)[0])
            else:
                if key not in request.market.fixings:
                    raise ValueError(f"missing historical swap fixing: {key}")
                observed[key] = request.market.fixings[key]
        else:
            key = (flow.trade_id, flow.leg_no, flow.cashflow_no)
            periods[key] = period
            # Shared swap kernel's update record also supports exact-event
            # fixings: the update and forecast occur on the fixing date itself.
            backfills[key] = IndexBackfill(fixing, fixing, period)
    return LgmSwapPathBindings(market, flows, indices, leg_days, observed, periods, backfills,
                               AsOfFixingTreatment.RESOLVED_AT_T0)


def _netting(request: AnalyticsRequest) -> NettingAssignments:
    counterparties = {}
    for trade in request.portfolio.trades:
        existing = counterparties.setdefault(trade.netting_set, trade.counterparty)
        if existing != trade.counterparty:
            raise ValueError("a netting set cannot mix counterparties")
    return NettingAssignments(tuple(trade.trade_id for trade in request.portfolio.trades),
                              tuple(trade.netting_set for trade in request.portfolio.trades))


def native_credit_inputs(request: AnalyticsRequest, dates: tuple[date, ...], clock_id: str,
                         netting_sets: tuple[str, ...]) -> dict[str, CreditInputs]:
    """Sample explicit static credit using the exact event-grid clock and netting."""
    if request.credit is None:
        raise UnsupportedAnalyticsError("XVA requires explicit static netting-set credit configuration")
    configured = {row.netting_set: row for row in request.credit.netting_sets}
    if set(configured) != set(netting_sets):
        raise ValueError("credit inputs must cover each portfolio netting set exactly")
    result = {}
    counterparties = {trade.netting_set: trade.counterparty for trade in request.portfolio.trades}
    for netting, config in configured.items():
        if (counterparties[netting] != config.counterparty
                or config.counterparty_curve.reference_date != dates[0]):
            raise ValueError("credit counterparty/reference date differs from netting set")
        cp, own = config.counterparty_curve, config.own_curve
        # Survival curves retain their own dated clocks; the sampled values
        # bind to the same effective date axis as the scenario profile.
        credit = CreditInputs(
            dates, tuple(cp.survival(d) for d in dates), tuple(own.survival(d) for d in dates),
            config.counterparty_recovery, config.own_recovery, clock_id,
            f"native:{netting};{cp.provenance};{own.provenance}")
        result[netting] = credit
    return result


def _xva(request: AnalyticsRequest, exposure: NativeExposureResult) -> NativeXvaResult:
    credits = native_credit_inputs(request, exposure.raw_cube.dates, exposure.raw_cube.clock_id,
                                   tuple(exposure.profiles))
    return NativeXvaResult({netting: compute_cva_dva(exposure.deflated_profiles[netting], credit)
                            for netting, credit in credits.items()})


def run_native_scenario(request: AnalyticsRequest,
                        curves: Mapping[str, DatedDiscountCurveInput]
                        ) -> tuple[ScenarioPaths, NativeExposureResult | None, NativeXvaResult | None]:
    """Generate one compatible state and net before positive/negative parts."""
    flows = _compile(request)
    market = _market(request, flows, curves)
    paths = market.paths
    if not (request.analytics.exposure or request.analytics.xva):
        return paths, None, None
    marks = price_lgm_swap_path_marks(_bindings(request, flows, market))
    exposure = native_exposure_from_marks(request,paths,marks.marks)
    xva = _xva(request, exposure) if request.analytics.xva else None
    return paths, exposure, xva


def native_exposure_from_marks(request,paths,marks):
    """Shared exact netting, once-only domestic deflation, native profiles."""
    assignments = _netting(request)
    if set(marks)!=set(assignments.trade_ids):
        raise ValueError("native marks must exactly cover portfolio trade IDs")
    raw = TradeMarkCube(assignments.trade_ids, paths.grid.calendar_dates,
                        np.stack([marks[trade].T for trade in assignments.trade_ids]),
                        paths.base_currency, paths.grid.model_clock, paths.path_ids, paths.identity)
    deflated = deflate_marks(raw, numeraire_paths_from_scenario(paths, paths.measure_currency))
    quantile = request.scenario.pfe_quantile
    return NativeExposureResult(
        raw, deflated, assignments, aggregate_raw_exposures(raw, assignments, quantile=quantile),
        aggregate_exposures(deflated, assignments, quantile=quantile),
        request.scenario.observation_dates)
