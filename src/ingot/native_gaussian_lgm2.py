"""Typed native Gaussian two-factor swap XVA on an actual calibrated curve."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.calibration.gaussian_lgm2 import GaussianCalibrationResult
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.cashflows.native_path_book import compile_native_swap_path_book
from ingot.curve_views import curve_fingerprint
from ingot.domain.analytics_request import Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeScenarioConfiguration
from ingot.domain.trades import Swap
from ingot.exposure.native import (CounterpartyMarkAssignment, exposure_from_mark_assignments,
                                   validate_credit_coverage, xva_for_assignments)
from ingot.market.native_inputs import DatedCurve, MarketInputs, MarketConfiguration
from ingot.market.native_scenario_curves import NativeScenarioCurve, process_time
from ingot.native_coupon_bindings import bind_native_swap_paths, native_swap_fixing_days
from ingot.scenario_pricing.gaussian_lgm2_market import GaussianLgm2ScenarioMarket
from ingot.scenario_pricing.lgm_market import LgmCurveBinding
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
from ingot.simulation.gaussian_lgm2 import GaussianLgm2, GaussianLgm2Parameters, simulate_gaussian_lgm2
from ingot.simulation.grid import SimulationGrid


def gaussian_curve_view(curve:DatedCurve,asof:date,clock:str):
    """Canonical dated curve view owned by the native Gaussian model."""
    if not isinstance(curve,DatedCurve):
        raise TypeError("Gaussian model requires materialized dated curves")
    return NativeScenarioCurve(curve.resolve(asof),clock,curve.knots[-1][0])._continuous


@dataclass(frozen=True,slots=True)
class GaussianLgm2XvaRequest:
    context:ValuationContext
    portfolio:Portfolio
    market:MarketInputs
    market_configuration:MarketConfiguration
    model:GaussianLgm2Parameters | GaussianCalibrationResult
    scenario:NativeScenarioConfiguration
    credit:NativeCreditConfiguration
    settings:ValuationSettings=ValuationSettings()
    coupon_pricing:str="model_consistent_term"

    @property
    def parameters(self):
        return self.model.parameters if isinstance(self.model,GaussianCalibrationResult) else self.model

    @property
    def assignments(self):
        return tuple(CounterpartyMarkAssignment(trade_id=t.trade_id,netting_set=t.netting_set,
            counterparty=t.counterparty) for t in self.portfolio.trades)

    def __post_init__(self):
        for value,cls in ((self.context,ValuationContext),(self.portfolio,Portfolio),
            (self.market,MarketInputs),(self.market_configuration,MarketConfiguration),
            (self.scenario,NativeScenarioConfiguration),(self.credit,NativeCreditConfiguration),
            (self.settings,ValuationSettings),(self.parameters,GaussianLgm2Parameters)):
            if not isinstance(value,cls):
                raise TypeError("typed Gaussian two-factor XVA arguments required")
        code=self.context.base_currency;asof=self.context.asof
        if not (asof==self.market.asof==self.parameters.asof==self.scenario.observation_dates[0]):
            raise ValueError("model, market, context and observation as-of must agree")
        if any(not isinstance(t,Swap) or {l.currency for l in t.legs}!={code} for t in self.portfolio.trades):
            raise ValueError("Gaussian two-factor XVA currently supports local-currency swaps only")
        if self.settings.include_settlement_date_flows or self.settings.use_at_par_coupons_trades:
            raise ValueError("Gaussian two-factor native marks require indexed coupons and ex-payment valuation")
        if set(self.market_configuration.discount_curves)!={code}:
            raise ValueError("one explicitly selected local discount role required")
        if any(not isinstance(c,DatedCurve) for c in self.market.curves):
            raise ValueError("materialize the market curves before simulation")
        if self.coupon_pricing not in {"market_curve","model_consistent_term"}:
            raise ValueError("unsupported Gaussian coupon valuation mode")
        if (isinstance(self.model,GaussianLgm2Parameters)
            and self.model.provenance.startswith("calibrated-")):
            raise ValueError("calibrated parameters require their calibration receipt")
        if isinstance(self.model,GaussianCalibrationResult) and not self.model.success:
            raise ValueError("unsuccessful calibration cannot be used for XVA")
        validate_credit_coverage(credit=self.credit,assignments=self.assignments,asof=asof)


def prepare_gaussian_lgm2_market(request:GaussianLgm2XvaRequest):
    """Compile once, generate exact shared states, bind existing coupon kernel."""
    if not isinstance(request,GaussianLgm2XvaRequest):
        raise TypeError("typed Gaussian LGM2 XVA request required")
    p=request.parameters;code=request.context.base_currency;asof=request.context.asof
    registry=request.market.index_conventions
    book=compile_native_swap_path_book(request.portfolio.trades,request.settings,registry,allow_overnight=True)
    if book.overnight_coupons and request.coupon_pricing=="model_consistent_term":
        raise ValueError("model-consistent coupon mode currently supports fixed and indexed term swaps")
    flows=tuple(f for f in (*book.term_cashflows,*book.overnight_coupons) if f.pay_date>asof)
    dates=set(request.scenario.observation_dates)
    dates.update(f.pay_date for f in flows)
    if max(dates)>request.scenario.observation_dates[-1]:
        raise ValueError("scenario horizon must cover all payments")
    dates.update(f.fixing_date for f in book.term_cashflows if f.pay_date>asof
                 and f.fixing_date is not None and f.fixing_date>asof)
    dates.update(d for c in book.overnight_coupons if c.pay_date>asof for d in c.fixing_dates if d>asof)
    dates=tuple(sorted(dates))
    grid=SimulationGrid(dates,tuple(process_time(p.clock,asof,d) for d in dates),p.clock)
    selected={c.curve_id:c for c in request.market.curves}
    discount_id=request.market_configuration.discount_curves[code]
    def get(ref):
        if ref not in selected or selected[ref].currency!=code:
            raise ValueError("Gaussian curve requires explicit local role")
        return gaussian_curve_view(selected[ref],asof,p.clock)
    discount=get(discount_id)
    indices={f.index for f in flows if f.index is not None}
    roles={name:request.market_configuration.projection_curves[name] for name in sorted(indices)}
    views={ref:(discount if ref==discount_id else get(ref)) for ref in set(roles.values())}
    if isinstance(request.model,GaussianCalibrationResult):
        if source_curve_digest(discount)!=request.model.source_curve_digest:
            raise ValueError("calibrated model discount curve receipt differs from the request")
        if request.model.projection_curve_digest is not None:
            # Scope: a single calibrated projection role. Multiple named roles
            # may alias this identical physical curve, not vary independently.
            digests={source_curve_digest(v) for v in views.values()}
            if digests!={request.model.projection_curve_digest}:
                raise ValueError("calibrated model projection receipt differs from the request")
        elif any(ref!=discount_id for ref in roles.values()):
            raise ValueError("single-curve calibrated model cannot silently add secondary curves")
    fingerprints={ref:curve_fingerprint(v,grid.calendar_dates,grid.model_times) for ref,v in views.items()}
    fingerprints[discount_id]=curve_fingerprint(discount,grid.calendar_dates,grid.model_times)
    model=GaussianLgm2(p)
    paths=simulate_gaussian_lgm2(model,discount,grid,currency=code,
        path_count=request.scenario.path_count,seed=request.scenario.seed,
        index_convention_identity=registry.identity,curve_fingerprints=fingerprints)
    market=GaussianLgm2ScenarioMarket(model,paths,LgmCurveBinding(code,discount_id,discount),
        {name:LgmCurveBinding(code,ref,views[ref]) for name,ref in roles.items()},
        coupon_pricing=request.coupon_pricing)
    bindings=bind_native_swap_paths(book.term_cashflows,market,
        fixing_days_by_leg=native_swap_fixing_days(request.portfolio.trades,registry),
        fixings=request.market.fixings,today_fixing=request.settings.today_fixing,
        index_conventions=registry,overnight_coupons=book.overnight_coupons)
    return paths,market,bindings


def run_gaussian_lgm2_xva(request:GaussianLgm2XvaRequest):
    """Native exact-event rate swaps, legally netted PFE and static CVA/DVA."""
    paths,market,bindings=prepare_gaussian_lgm2_market(request)
    marks=price_lgm_swap_path_marks(bindings).marks
    exposure=exposure_from_mark_assignments(paths=paths.scenario,marks=marks,
        assignments=request.assignments,quantile=request.scenario.pfe_quantile,
        observations=request.scenario.observation_dates)
    xva=xva_for_assignments(credit=request.credit,exposure=exposure,assignments=request.assignments)
    return paths,exposure,xva
