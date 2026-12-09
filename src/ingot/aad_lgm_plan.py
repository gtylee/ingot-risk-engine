"""Prepare existing native LGM market and exact event/coupon geometry for AAD."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256

from ingot.cashflows.native_path_book import OvernightPathCoupon, compile_native_swap_path_book
from ingot.cashflows.resolved_curve_selection import prepare_physical_curves
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.valuation_ir import CurveBinding, ValuationIR
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.kernels import CreditInputs, NettingAssignments
from ingot.native_scenarios import _compile, _market, _bindings, _netting, native_credit_inputs
from ingot.market.native_inputs import DatedCurve
from ingot.numerical.lgm_path_geometry import ConditionalBondGeometry, NumeraireGeometry
from ingot.numerical.log_discount import PhysicalCurveNodes
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_swap_paths import (CashflowKey, FixingKey, IndexPeriod, IndexBackfill,
                                                    iter_swap_path_contributions)
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.simulation.lgm import LGM1F


class _GeometryRecorder:
    """Record exactly the conditional bond requests from the existing coupon loop."""
    def __init__(self, market, physical):
        self.market, self.physical = market, physical
        self.model = LGM1F(dict(market.spec.rate_params)[market.measure_currency])
        self.bonds = {}

    def _bond(self, curve_id, valuation, maturity):
        key = curve_id, valuation, maturity
        if key not in self.bonds:
            row, t, end = self.market._coordinates(self.market.measure_currency, valuation, maturity)
            curve = self.physical[curve_id]
            self.bonds[key] = ConditionalBondGeometry(
                curve_id, valuation, maturity, row, self.model.H(t), self.model.H(end),
                self.model.zeta(t), curve.point(valuation), curve.point(maturity))
        return 1.0

    def forward_rate(self, index, valuation, value_date, maturity, accrual):
        ref = self.market.projection_curves[index].reference
        self._bond(ref, valuation, value_date)
        self._bond(ref, valuation, maturity)
        return 0.0

    def cashflow_mark(self, currency, amount, valuation, payment):
        return self._bond(self.market.discount_curves[currency].reference, valuation, payment)


def _resolve_lgm_source(r, *, allow_overnight=False):
    """Shared validated native state/physical-curve preparation (transient)."""
    if not isinstance(r, AnalyticsRequest):
        raise TypeError("typed native AnalyticsRequest required")
    if (not r.analytics.simulation or not r.analytics.exposure or not r.analytics.xva
            or r.analytics.sensitivity or r.analytics.calibration or r.credit is None
            or r.model is None or r.scenario is None
            or any(not isinstance(t, Swap) for t in r.portfolio.trades)):
        raise UnsupportedAnalyticsError("LGM AAD requires native single-currency vanilla swaps with explicit simulation/exposure/XVA")
    ccy = r.context.base_currency
    if r.model.currencies != (ccy,) or r.model.fx_factors:
        raise UnsupportedAnalyticsError("LGM AAD supports one own-currency frozen rate state only")
    if r.settings.use_at_par_coupons_trades or r.settings.include_settlement_date_flows:
        raise UnsupportedAnalyticsError("LGM AAD supports indexed term coupons and ex-payment event marks")
    if any(not isinstance(c, DatedCurve) for c in r.market.curves):
        raise UnsupportedAnalyticsError("LGM AAD requires explicit dated curves; quote/model recalibration is not part of this slice")
    overnight = ()
    if allow_overnight:
        book = compile_native_swap_path_book(r.portfolio.trades,r.settings,
                     r.market.index_conventions,allow_overnight=True)
        flows,overnight = book.term_cashflows,book.overnight_coupons
    else:
        flows = _compile(r)
    live = tuple(f for f in (*flows,*overnight) if f.pay_date > r.context.asof)
    if any(f.currency != ccy for f in live):
        raise UnsupportedAnalyticsError("LGM AAD requires all live coupons in the reporting currency")
    if not live:
        raise UnsupportedAnalyticsError("LGM AAD requires live swap payments")
    if (r.settings.today_fixing == "projected"
            and any((r.context.asof in f.fixing_dates if isinstance(f,OvernightPathCoupon)
                     else f.index is not None and f.fixing_date == r.context.asof) for f in live)):
        raise UnsupportedAnalyticsError("LGM AAD requires explicit observed today fixing or strictly future fixing")
    discount_id = r.market_configuration.discount_curves[ccy]
    projection_ids = tuple(sorted((index, r.market_configuration.projection_curves[index])
                        for index in {f.index for f in live if f.index is not None}))
    bindings = (CurveBinding(ccy,"discount",discount_id), *(
        CurveBinding(ccy,"projection",ref,index) for index,ref in projection_ids))
    selection, physical, times, rates = prepare_physical_curves(
        r.context,r.market,r.market_configuration.configuration_id,bindings,measure="LGM")
    native_curves = {c.curve_id:c.resolve(r.context.asof) for c in r.market.curves}
    market = _market(r,flows,native_curves,overnight_coupons=overnight)
    native_bindings = _bindings(r,flows,market,overnight_coupons=overnight)
    dates, path_ids = market.paths.grid.calendar_dates, market.paths.path_ids
    if native_bindings.asof_fixing_treatment is not AsOfFixingTreatment.RESOLVED_AT_T0:
        raise UnsupportedAnalyticsError("LGM AAD requires exact native event-grid fixing treatment")
    return (selection, physical, times, rates, market, native_bindings,
            flows, dates, path_ids, projection_ids, discount_id)


@dataclass(frozen=True, slots=True)
class PreparedLgmXva:
    """Source-derived, immutable, single-currency static-credit LGM risk plan.

    The existing simulator generates state once. With frozen own-currency LGM
    parameters these states do not depend on dated curve zero rates; the graph
    recomputes conditional discounts and numeraires under every risk input.
    No QL handle or mutable market view is retained.
    """
    request: AnalyticsRequest
    selection: ValuationIR = field(init=False)
    node_times: tuple[float, ...] = field(init=False)
    zero_rates: tuple[float, ...] = field(init=False)
    physical_curves: tuple[PhysicalCurveNodes, ...] = field(init=False)
    scenario_identity: ScenarioIdentity = field(init=False)
    dates: tuple[date, ...] = field(init=False)
    path_ids: tuple[int, ...] = field(init=False)
    model_times: tuple[float, ...] = field(init=False)
    state: Float64Array = field(init=False, repr=False)
    cashflows: tuple[CashflowSpec, ...] = field(init=False)
    observed_fixings: tuple[tuple[FixingKey, float], ...] = field(init=False)
    index_periods: tuple[tuple[CashflowKey, IndexPeriod], ...] = field(init=False)
    index_backfills: tuple[tuple[CashflowKey, IndexBackfill], ...] = field(init=False)
    assignments: NettingAssignments = field(init=False)
    credits: tuple[tuple[str, CreditInputs], ...] = field(init=False)
    bond_geometry: tuple[ConditionalBondGeometry, ...] = field(init=False)
    numeraire_geometry: tuple[NumeraireGeometry, ...] = field(init=False)
    projection_ids: tuple[tuple[str, str], ...] = field(init=False)
    discount_id: str = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        r = self.request
        (selection, physical, times, rates, market, native_bindings, flows, dates,
         path_ids, projection_ids, discount_id) = _resolve_lgm_source(r)
        ccy = r.context.base_currency
        record = _GeometryRecorder(market,physical)
        for _ in iter_swap_path_contributions(flows,dates,record,native_bindings.observed_fixings,
                    native_bindings.index_periods,native_bindings.index_backfills,native_bindings.asof_fixing_treatment):
            pass
        numeraires = tuple(NumeraireGeometry(day,i,record.model.H(time),record.model.zeta(time),
                        physical[discount_id].point(day)) for i,(day,time) in enumerate(zip(dates,market.paths.grid.model_times,strict=True)))
        assignments = _netting(r)
        nets = tuple(dict.fromkeys(assignments.netting_sets))
        credits = native_credit_inputs(r,dates,market.paths.grid.model_clock,nets)
        state = Float64Array.from_values(market.paths.rate_states[ccy],(len(dates),len(path_ids)),name="frozen LGM state")
        attributes = {
            "selection":selection,"node_times":times,"zero_rates":rates,"physical_curves":tuple(physical.values()),
            "scenario_identity":market.paths.identity,"dates":dates,"path_ids":path_ids,"model_times":market.paths.grid.model_times,
            "state":state,"cashflows":flows,"observed_fixings":tuple(native_bindings.observed_fixings.items()),
            "index_periods":tuple(native_bindings.index_periods.items()),"index_backfills":tuple(native_bindings.index_backfills.items()),
            "assignments":assignments,"credits":tuple(credits.items()),"bond_geometry":tuple(record.bonds.values()),
            "numeraire_geometry":numeraires,"projection_ids":projection_ids,"discount_id":discount_id,
        }
        for name,value in attributes.items():
            object.__setattr__(self,name,value)
        payload = (selection.identity,market.paths.identity,r.model,r.scenario,flows,self.observed_fixings,
                   self.index_periods,self.index_backfills,assignments,self.credits,self.bond_geometry,numeraires,
                   sha256(state.array.tobytes()).hexdigest())
        object.__setattr__(self,"identity",sha256(repr(payload).encode()).hexdigest())

    @property
    def risk_axis(self):
        return self.selection.risk_axis


def prepare_lgm_xva(request: AnalyticsRequest) -> PreparedLgmXva:
    return PreparedLgmXva(request)
