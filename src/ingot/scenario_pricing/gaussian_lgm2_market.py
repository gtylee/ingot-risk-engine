"""Two-factor implementation of the existing exact-event rate-market contract."""
from __future__ import annotations

from contextlib import contextmanager
from types import MappingProxyType

import numpy as np

from ingot.market.native_scenario_curves import process_time
from ingot.curve_views import curve_fingerprint
from ingot.scenario_pricing.lgm_market import LgmCurveBinding
from ingot.simulation.gaussian_lgm2 import GaussianLgm2, GaussianLgm2Paths


class GaussianLgm2ScenarioMarket:
    """Single-currency conditional bonds and forwards for shared coupon kernels.

    Curves each retain their physical source identity. The deterministic
    multiplicative forwarding basis uses the same two stochastic loadings.
    No ORE monthly interpolation/backfill, no one-factor state approximation.
    """
    def __init__(self,model,paths,discount,projections,*,coupon_pricing="market_curve"):
        if not isinstance(model,GaussianLgm2) or not isinstance(paths,GaussianLgm2Paths):
            raise TypeError("typed two-factor model and paths required")
        if model.parameters.fingerprint!=paths.parameter_fingerprint:
            raise ValueError("model and two-factor path fingerprint differ")
        self.model=model
        self.two_factor_paths=paths
        self.paths=paths.scenario
        self.measure_currency=self.paths.measure_currency
        if not isinstance(discount,LgmCurveBinding) or discount.currency!=self.measure_currency:
            raise ValueError("two-factor discount role must match the reporting currency")
        self.discount=discount
        self.discount_curves=MappingProxyType({self.measure_currency:discount})
        if any(not isinstance(b,LgmCurveBinding) or b.currency!=self.measure_currency for b in projections.values()):
            raise ValueError("two-factor projection roles must be local")
        self.projection_curves=MappingProxyType(dict(projections))
        if coupon_pricing not in {"market_curve","model_consistent_term"}:
            raise ValueError("unsupported Gaussian coupon valuation mode")
        self.coupon_pricing=coupon_pricing
        for b in (discount,*self.projection_curves.values()):
            fingerprint=curve_fingerprint(b.curve,self.paths.grid.calendar_dates,self.paths.grid.model_times)
            if self.paths.curve_fingerprints.get(b.reference)!=fingerprint:
                raise ValueError("conditional curve differs from the simulated source receipt")
        self.conditional_curve_grid=None
        self.conditional_projection_curves=MappingProxyType({})
        self.conditional_discount_curves=MappingProxyType({})
        self._positions={d:i for i,d in enumerate(self.paths.grid.calendar_dates)}
        self._cache=None
        self._cache_date=None

    @contextmanager
    def reuse_bonds_by_row(self):
        if self._cache is not None:
            raise RuntimeError("nested Gaussian market cache session")
        self._cache={}
        try:
            yield
        finally:
            self._cache=None
            self._cache_date=None

    def conditional_bond(self,currency,valuation_date,maturity_date,*,curve=None):
        if currency!=self.measure_currency or valuation_date not in self._positions:
            raise ValueError("conditional bond requires local currency and exact event date")
        t=self.paths.grid.model_times[self._positions[valuation_date]]
        T=process_time(self.paths.grid.model_clock,self.paths.grid.calendar_dates[0],maturity_date)
        curve=self.discount.curve if curve is None else curve
        if all(curve is not b.curve for b in (self.discount,*self.projection_curves.values())):
            raise ValueError("conditional curve must be an exact bound market role")
        key=(id(curve),maturity_date)
        if self._cache is not None:
            if valuation_date!=self._cache_date:
                self._cache.clear()
                self._cache_date=valuation_date
            if key in self._cache:
                return self._cache[key]
        values=self.model.bond(t,T,self.two_factor_paths.factor_states[self._positions[valuation_date]],curve)
        if not np.isfinite(values).all() or np.any(values<=0):
            raise ArithmeticError("invalid conditional Gaussian bond")
        values.setflags(write=False)
        if self._cache is not None:
            self._cache[key]=values
        return values

    def forward_rate(self,index,valuation_date,value_date,maturity_date,accrual):
        if index not in self.projection_curves or not np.isfinite(accrual) or accrual<=0:
            raise ValueError("explicit projection and positive index accrual required")
        b=self.projection_curves[index]
        return (self.conditional_bond(b.currency,valuation_date,value_date,curve=b.curve)
                /self.conditional_bond(b.currency,valuation_date,maturity_date,curve=b.curve)-1.)/accrual

    def cashflow_mark(self,currency,amount,valuation_date,payment_date):
        return amount*self.conditional_bond(currency,valuation_date,payment_date)

    def projected_coupon_rate(self,flow,source):
        """Value one unobserved term coupon, optionally with exact model convexity."""
        p=source.period
        value=self.forward_rate(source.index,source.valuation_date,p.value_date,p.maturity_date,p.accrual)
        if self.coupon_pricing=="market_curve":
            return value
        clock=self.paths.grid.model_clock;asof=self.paths.grid.calendar_dates[0]
        def time(day): return process_time(clock,asof,day)
        start=time(source.valuation_date);end=time(flow.fixing_date)
        hv,hm,hp=(self.model.loading(time(d)) for d in
                  (p.value_date,p.maturity_date,flow.pay_date))
        exponent=(hm-hv)@self.model.covariance(start,end)@(hm-hp)
        return (np.exp(exponent)*(1.+p.accrual*value)-1.)/p.accrual
