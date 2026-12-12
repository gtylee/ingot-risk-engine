"""In-memory single-currency LGM scenarios, exact swap marks and static XVA."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from typing import Mapping

import numpy as np

from ingot.cashflows.native_path_book import (
    NativeSwapPathBook, OvernightPathCoupon, compile_native_swap_path_book,
)
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.conventions.registry import IndexConventionRegistry
from ingot.curve_views import curve_fingerprint
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure import CreditInputs, NettingAssignments
from ingot.exposure.native import (
    CounterpartyMarkAssignment, netting_assignments, credit_inputs_for_assignments,
    exposure_from_mark_assignments, xva_for_assignments,
)
from ingot.market.native_scenario_curves import NativeScenarioCurve, process_time
from ingot.native_scenario_roles import (
    additional_role_bindings, validate_materialized_curve_roles, curve_query_horizons,
)
from ingot.native_lgm_generation import PreparedNativeLgmMarket
from ingot.native_coupon_bindings import (
    bind_native_swap_paths, native_swap_fixing_days,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.scenario_pricing.lgm_yield_roles import yield_role_fingerprint_key
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, price_lgm_swap_path_marks,
)
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths
from ingot.simulation.sobol_bridge import SobolBridgeStream


def _compile(request: AnalyticsRequest) -> tuple[CashflowSpec, ...]:
    return compile_native_swap_cashflows(request.portfolio.trades, request.settings,
                                         request.market.index_conventions)


def compile_native_swap_cashflows(trades, settings,
                                 conventions: IndexConventionRegistry = IndexConventionRegistry()
                                 ) -> tuple[CashflowSpec, ...]:
    """Term-only graph compiler; NumPy path pricing opts in separately."""
    return compile_native_swap_path_book(trades, settings, conventions).term_cashflows


def _prepare_swap_market(
    request: AnalyticsRequest,
    flows: tuple[CashflowSpec, ...],
    curves: Mapping[str, DatedDiscountCurveInput],
    *,
    overnight_coupons: tuple[OvernightPathCoupon, ...] = (),
) -> PreparedNativeLgmMarket:
    model = request.model
    if request.scenario is None or model is None:
        raise UnsupportedAnalyticsError("simulation requires explicit model and scenario configuration")
    ccy = request.context.base_currency
    if model.currencies != (ccy,) or model.fx_factors:
        raise UnsupportedAnalyticsError("native LGM scenarios currently require one reporting currency")
    return prepare_native_lgm_market(request, flows, curves, initial_fx_spots={},
                                     overnight_coupons=overnight_coupons)


def _market(request: AnalyticsRequest, flows: tuple[CashflowSpec, ...],
            curves: Mapping[str, DatedDiscountCurveInput], *, overnight_coupons=()) -> LgmScenarioMarket:
    market, _ = _prepare_swap_market(request, flows, curves,
                                     overnight_coupons=overnight_coupons).generate()
    return market


def prepare_native_swap_scenario(
    request: AnalyticsRequest,
    curves: Mapping[str, DatedDiscountCurveInput],
) -> tuple[NativeSwapPathBook, PreparedNativeLgmMarket]:
    """Compile the same swap source book and market plan for both API routes."""
    book = compile_native_swap_path_book(request.portfolio.trades, request.settings,
                                         request.market.index_conventions, allow_overnight=True)
    return book, _prepare_swap_market(request, book.term_cashflows, curves,
                                      overnight_coupons=book.overnight_coupons)


def prepare_native_lgm_market(request, flows: tuple[CashflowSpec, ...],
                            curves: Mapping[str, DatedDiscountCurveInput], *,
                            initial_fx_spots: Mapping[str, float],
                            additional_payment_dates=(),
                            additional_curve_query_dates=(),
                            additional_yield_curves: Mapping[str, str] | None = None,
                            overnight_coupons=()):
    """Resolve exact native event grid and source bindings without drawing paths.

    Existing routes retain the original identity when no extra yield roles
    or query horizons are needed. Actual payment/reset/expiry events enter
    the Sobol grid; extra curve-query dates extend deterministic curve views
    only. Additional roles use the same local currency factor, not a
    separately simulated funding or security process.
    """
    asof, ccy = request.context.asof, request.context.base_currency
    config, model = request.scenario, request.model
    if config is None or model is None:
        raise UnsupportedAnalyticsError("simulation requires explicit model and scenario configuration")
    currencies = model.currencies
    if model.measure_currency != ccy or request.market.asof != asof:
        raise ValueError("native LGM context, measure currency and market asof must agree")
    if any(model.model_discount_curves[code] != request.market_configuration.discount_curves.get(code)
           for code in currencies):
        raise UnsupportedAnalyticsError(
            "native LGM requires the model discount curve to be the selected pricing discount curve")
    params = tuple((code, model.rate_parameters[code]) for code in currencies)
    if any(not p.provenance.startswith("manual-") for _, p in params):
        raise UnsupportedAnalyticsError(
            "native LGM requires explicitly supplied parameters; calibrated-source linkage is not yet supported")
    if config.observation_dates[0] != asof:
        raise ValueError("scenario observations must start on valuation date")
    flows = tuple(flows)
    if any(not isinstance(flow, CashflowSpec) for flow in flows):
        raise TypeError("native LGM grid requires compiled CashflowSpec coupon rows")
    overnight_coupons = tuple(overnight_coupons)
    if any(not isinstance(c,OvernightPathCoupon) for c in overnight_coupons):
        raise TypeError("native LGM requires typed overnight path coupon geometry")
    live_overnight = tuple(c for c in overnight_coupons if c.pay_date > asof)
    if (overnight_coupons and len({(c.trade_id,c.leg_no,c.cashflow_no) for c in (*flows,*overnight_coupons)})
            != len(flows)+len(overnight_coupons)):
        raise ValueError("native LGM coupon identities must be unique")
    extra_payments = tuple(additional_payment_dates)
    if any(type(day) is not date for day in extra_payments):
        raise ValueError("native LGM additional payments require calendar dates")
    live_flows = tuple(flow for flow in flows if flow.pay_date > asof)
    if any(flow.currency not in currencies for flow in (*live_flows,*live_overnight)):
        raise ValueError("live coupon payment currency is not an ordered model currency")
    if any(flow.fixing_date is not None and flow.fixing_date > flow.pay_date
           for flow in live_flows):
        raise ValueError("coupon fixing cannot follow its payment on native LGM grid")
    payment_dates = {flow.pay_date for flow in live_flows}
    payment_dates.update(d for d in extra_payments if d > asof)
    payment_dates.update(c.pay_date for c in live_overnight)
    if payment_dates and max(payment_dates) > config.observation_dates[-1]:
        raise ValueError("scenario observation horizon must cover all future payments")
    dates = set(config.observation_dates) | payment_dates
    dates.update(flow.fixing_date for flow in live_flows
                 if flow.fixing_date is not None and flow.fixing_date > asof)
    dates.update(d for c in live_overnight for d in c.fixing_dates if d > asof)
    grid_dates = tuple(sorted(dates))
    grid = SimulationGrid(grid_dates,
        tuple(process_time(model.process_clock, asof, day) for day in grid_dates),
        model.process_clock)
    discount_ids = {code:model.model_discount_curves[code] for code in currencies}
    index_ccys = {}
    for flow in live_flows:
        if flow.index is None:
            continue
        index = request.market.index_conventions.resolve(flow.index)
        if index.overnight:
            raise UnsupportedAnalyticsError("native LGM overnight path coupons are not yet supported")
        if index.currency != flow.currency:
            raise ValueError("coupon index currency differs from selected payment currency")
        if (flow.fixing_date is None or flow.index_value_date is None
                or flow.index_maturity_date is None or flow.index_accrual is None):
            raise ValueError("native LGM requires explicit resolved term-coupon index geometry")
        index_ccys[flow.index] = flow.currency
    for coupon in live_overnight:
        index = request.market.index_conventions.resolve(coupon.index)
        if not index.overnight or index.currency != coupon.currency:
            raise ValueError("overnight coupon index differs from its selected payment currency")
        index_ccys[coupon.index] = coupon.currency
    projection_ids = {}
    for index in index_ccys:
        if index not in request.market_configuration.projection_curves:
            raise ValueError(f"native LGM requires explicit projection role for {index!r}")
        projection_ids[index] = request.market_configuration.projection_curves[index]
    additional = additional_role_bindings(additional_yield_curves, currencies)
    roles = (*discount_ids.items(), *((index_ccys[index], ref) for index,ref in projection_ids.items()),
             *((code, ref) for ref, code in additional.items()))
    validate_materialized_curve_roles(request.market, curves, roles, asof)
    expected_pairs = {factor.pair for factor in model.fx_factors}
    if (not isinstance(initial_fx_spots, Mapping) or set(initial_fx_spots) != expected_pairs
            or any(isinstance(value, bool) or not np.isfinite(value) or value <= 0.0
                   for value in initial_fx_spots.values())):
        raise ValueError("native LGM requires positive oriented initial spots for every modeled FX pair")
    through = max((grid_dates[-1], *(flow.index_maturity_date for flow in live_flows
                  if flow.index_maturity_date is not None),
                  *(c.value_dates[-1] for c in live_overnight)))
    refs = set(discount_ids.values()) | set(projection_ids.values()) | set(additional)
    horizons = curve_query_horizons(refs, through, asof, additional_curve_query_dates)
    views = {ref: NativeScenarioCurve(curves[ref], model.process_clock, horizons[ref])
             for ref in refs}
    model_curves = tuple((code,views[discount_ids[code]]) for code in currencies)
    spec = CrossAssetLgmSpec(ccy, currencies, params, model_curves,
                             model.fx_factors, model.correlation, "LGM", model.process_clock)
    path_ids = tuple(range(config.path_count))
    stream = SobolBridgeStream(config.seed, grid.model_times, spec.factor_order, path_ids, "lgm")
    fps = {ref: curve_fingerprint(curve, grid_dates, grid.model_times)
           for ref, curve in views.items()}
    for code,ref in discount_ids.items():
        if code in fps and fps[code] != fps[ref]:
            raise ValueError("curve identifiers cannot conflict with the model currency binding")
        fps[code] = fps[ref]
    for ref, code in additional.items():
        receipt_key = yield_role_fingerprint_key(ref, code)
        if receipt_key in fps:
            raise ValueError("curve identifiers cannot conflict with reserved native yield-role receipts")
        fps[receipt_key] = fps[ref]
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
    if additional:
        fingerprints += (("additional-yield-roles", tuple(sorted(additional.items()))),)
    if request.market.index_conventions:
        fingerprints += (request.market.index_conventions.identity,)
    if overnight_coupons:
        fingerprints += (("native-compounded-overnight",
                          tuple(sorted({c.rate_basis for c in overnight_coupons}))),)
    model_identity = sha256(repr(fingerprints).encode()).hexdigest()
    identity = ScenarioIdentity(f"native-lgm:{model_identity}", ccy, ccy, "LGM",
                                asof, grid.model_clock, path_ids)
    return PreparedNativeLgmMarket(
        spec=spec, grid=grid, stream=stream, initial_fx_spots=initial_fx_spots,
        paths_identity=identity, model_spec_fingerprint=model_identity,
        model_fingerprints=param_fps, curve_fingerprints=fps,
        index_convention_identity=request.market.index_conventions.identity,
        discount_curves={code:LgmCurveBinding(code,ref,views[ref]) for code,ref in discount_ids.items()},
        projection_curves={index:LgmCurveBinding(index_ccys[index],ref,views[ref])
                           for index,ref in projection_ids.items()},
        additional_yield_curves={ref:LgmCurveBinding(code,ref,views[ref]) for ref,code in additional.items()})


def build_native_lgm_market(request, flows: tuple[CashflowSpec, ...],
                            curves: Mapping[str, DatedDiscountCurveInput], *,
                            initial_fx_spots: Mapping[str, float],
                            additional_payment_dates=(),
                            additional_curve_query_dates=(),
                            additional_yield_curves: Mapping[str, str] | None = None,
                            overnight_coupons=()):
    """Generate the ordinary native market through the shared exact source plan."""
    prepared = prepare_native_lgm_market(
        request, flows, curves, initial_fx_spots=initial_fx_spots,
        additional_payment_dates=additional_payment_dates,
        additional_curve_query_dates=additional_curve_query_dates,
        additional_yield_curves=additional_yield_curves,
        overnight_coupons=overnight_coupons)
    return prepared.generate()


def _bindings(request: AnalyticsRequest, flows: tuple[CashflowSpec, ...],
              market: LgmScenarioMarket, *, overnight_coupons=()) -> LgmSwapPathBindings:
    """Bind the common term ledger and optional native daily observations."""
    registry = request.market.index_conventions
    return bind_native_swap_paths(
        flows=flows, market=market, fixing_days_by_leg=native_swap_fixing_days(request.portfolio.trades,registry),
        fixings=request.market.fixings, today_fixing=request.settings.today_fixing,
        index_conventions=registry, overnight_coupons=overnight_coupons)


def _counterparty_assignments(request):
    return tuple(CounterpartyMarkAssignment(
        trade_id=trade.trade_id, netting_set=trade.netting_set, counterparty=trade.counterparty)
        for trade in request.portfolio.trades)


def _netting(request: AnalyticsRequest) -> NettingAssignments:
    return netting_assignments(_counterparty_assignments(request))


def native_credit_inputs(request: AnalyticsRequest, dates: tuple[date, ...], clock_id: str,
                         netting_sets: tuple[str, ...]) -> dict[str, CreditInputs]:
    """Sample explicit static credit using the exact event-grid clock and netting."""
    if request.credit is None:
        raise UnsupportedAnalyticsError("XVA requires explicit static netting-set credit configuration")
    assignments = _counterparty_assignments(request)
    if set(netting_sets) != {row.netting_set for row in assignments}:
        raise ValueError("credit inputs must cover each portfolio netting set exactly")
    return credit_inputs_for_assignments(credit=request.credit, assignments=assignments,
        dates=dates, clock_id=clock_id)


def _xva(request: AnalyticsRequest, exposure: NativeExposureResult) -> NativeXvaResult:
    if request.credit is None:
        raise UnsupportedAnalyticsError("XVA requires explicit static netting-set credit configuration")
    return xva_for_assignments(credit=request.credit, exposure=exposure,
        assignments=_counterparty_assignments(request))


def run_native_scenario(request: AnalyticsRequest,
                        curves: Mapping[str, DatedDiscountCurveInput]
                        ) -> tuple[ScenarioPaths, NativeExposureResult | None, NativeXvaResult | None]:
    """Generate one compatible state and net before positive/negative parts."""
    book, market_plan = prepare_native_swap_scenario(request, curves)
    market, _ = market_plan.generate()
    paths = market.paths
    if not (request.analytics.exposure or request.analytics.xva):
        return paths, None, None
    marks = price_lgm_swap_path_marks(_bindings(request, book.term_cashflows, market,
                                               overnight_coupons=book.overnight_coupons))
    exposure = native_exposure_from_marks(request,paths,marks.marks)
    xva = _xva(request, exposure) if request.analytics.xva else None
    return paths, exposure, xva


def native_exposure_from_marks(request,paths,marks):
    """Shared exact netting, once-only domestic deflation, native profiles."""
    return exposure_from_mark_assignments(paths=paths, marks=marks,
        assignments=_counterparty_assignments(request), quantile=request.scenario.pfe_quantile,
        observations=request.scenario.observation_dates)
