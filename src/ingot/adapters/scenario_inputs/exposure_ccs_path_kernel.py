"""Bounded stochastic path valuation for the original EUR/USD CCS contracts.

The implementation uses exact Gaussian exponential moments under the supplied
EUR domestic account measure. FX reset amounts and at-par index coupons stay
path dependent through their fixing dates. Projection curves and fixing data
are bound to the pinned raw Exposure inputs. Native scenario-date FX settlement
parity remains gated because supplied paths carry no scenario yield curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite
from types import MappingProxyType
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.adapters.ore_exposure_market import (ExposureMarketAssembly,
    _PINNED_FIXINGS_SHA256)
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.domestic_transition import (DomesticGaussianSpec,
    domestic_transition, innovation_cross_covariance)
from ingot.simulation.lgm import DiscountCurve, LGM1F, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.products.ccs import CCSCoupon, CCSContractBook, CCSPrincipalEvent
from ingot.products.gaussian_moments import gaussian_exponential_moment
from ingot.adapters.product_inputs.ore_ccs import _CONVENTIONS_SHA256, _PORTFOLIO_SHA256

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathError
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _qd, _py, _index

_FX_WEIGHT = np.array((0.0, 0.0, 1.0, -1.0, 1.0))

def _projection_rate_terms(coupon: CCSCoupon, projection: DiscountCurve,
                           discount: DiscountCurve, model: LGM1F,
                           model_time: float) -> tuple[float, float, float]:
    if coupon.index is None or coupon.fixing_date is None:
        raise ExposureCCSPathError("floating coupon index and fixing date are required")
    index = _index(coupon.index)
    fixing = _qd(coupon.fixing_date)
    value_date = index.valueDate(fixing)
    # ORE and the source Exposure legs use a two business day coupon fixing lag.
    next_fixing = index.fixingCalendar().advance(_qd(coupon.accrual_end), -2, ql.Days)
    projection_end = index.fixingCalendar().advance(
        next_fixing, index.fixingDays(), ql.Days)
    value = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
    end = date(projection_end.year(), projection_end.month(), projection_end.dayOfMonth())
    vt, et = projection.time_from_date(value), projection.time_from_date(end)
    if not (model_time <= vt < et) or coupon.fixing_date > value:
        raise ExposureCCSPathError("at-par index projection dates are not ordered")
    tau = index.dayCounter().yearFraction(value_date, projection_end)
    if tau <= 0:
        raise ExposureCCSPathError("at-par index accrual is nonpositive")
    hv, he = model.H(vt), model.H(et)
    fixing_time = discount.time_from_date(coupon.fixing_date)
    a = (projection.discount(vt) / projection.discount(et)
         * exp(0.5 * (he * he - hv * hv) * model.zeta(fixing_time)))
    return a, he - hv, tau

class _MomentCache:
    def __init__(self, spec: DomesticGaussianSpec, paths: DomesticGaussianPaths,
                 reset_adjustments: Mapping[date, float]):
        self.spec, self.paths = spec, paths
        self.reset_adjustments = reset_adjustments
        date_index = {day: i for i, day in enumerate(paths.grid.calendar_dates)}
        self.reset_adjustments_by_time = {
            paths.grid.model_times[date_index[day]]: value
            for day, value in reset_adjustments.items() if day in date_index}
        self.transitions = {}
        self.cross = {}
        self.models = {"EUR": LGM1F(spec.domestic), "USD": LGM1F(spec.foreign)}

    def _transition(self, t: float, end: float):
        key = (t, end)
        if key not in self.transitions:
            self.transitions[key] = domestic_transition(self.spec, t, end, 0.0, 0.0)
        return self.transitions[key]

    def _cov(self, t: float, end_a: float, wa: np.ndarray,
             end_b: float, wb: np.ndarray) -> float:
        key = (t, end_a, end_b)
        if key not in self.cross:
            self.cross[key] = np.asarray(innovation_cross_covariance(
                self.spec, t, end_a, t, end_b))
        return float(wa @ self.cross[key] @ wb)

    def expectation(self, row: int, terms: Mapping[tuple[str, float], float]) -> np.ndarray:
        """Pathwise E[exp(sum(coeff * Gaussian endpoint)) | state at grid row]."""
        t = self.paths.grid.model_times[row]
        xd, xf = self.paths.rate_domestic[row], self.paths.rate_foreign[row]
        logfx = self.paths.log_fx_spot[row]
        variables = []
        for (kind, end), coefficient in terms.items():
            if abs(coefficient) < 1e-16:
                continue
            if end <= t:
                raise ExposureCCSPathError("known Gaussian fixing must be factored from the expectation")
            moment = self._transition(t, end)
            covariance = np.asarray(moment.covariance)
            if kind == "EUR_RATE":
                weight = np.array((1., 0., 0., 0., 0.))
                mean = xd + moment.mean[0]
            elif kind == "USD_RATE":
                weight = np.array((0., 1., 0., 0., 0.))
                mean = xf + moment.mean[1]
            elif kind in {"FX", "FX_RESET"}:
                weight = _FX_WEIGHT
                hd = self.spec.domestic
                hf = self.spec.foreign
                md, mf = self.models["EUR"], self.models["USD"]
                mean = (logfx + moment.mean[2] - moment.mean[3] + moment.mean[4]
                        - 0.5 * covariance[4, 4]
                        + (md.H(end) - md.H(t)) * xd
                        - (mf.H(end) - mf.H(t)) * xf)
                if kind == "FX_RESET":
                    mean += np.log(self.reset_adjustments_by_time[end])
            elif kind == "DOMESTIC_ACCOUNT":
                weight = np.array((0., 0., 1., 0., 0.))
                mean = (moment.mean[2]
                        + (self.models["EUR"].H(end)-self.models["EUR"].H(t))*xd)
            else:
                raise ExposureCCSPathError(f"unsupported Gaussian moment variable {kind}")
            variables.append((kind, end, weight, coefficient, mean, covariance))
        if not variables:
            return np.ones(len(self.paths.identity.path_ids))
        means = np.stack([np.asarray(variable[4], dtype=float) for variable in variables], axis=-1)
        coefficients = np.asarray([variable[3] for variable in variables], dtype=float)
        covariance = np.zeros((len(variables), len(variables)))
        for i, (kind_a, end_a, wa, ca, _, cov_a) in enumerate(variables):
            for j, (kind_b, end_b, wb, cb, _, _) in enumerate(variables):
                covariance[i, j] = (float(wa @ cov_a @ wb) if end_a == end_b
                                    else self._cov(t, end_a, wa, end_b, wb))
        return gaussian_exponential_moment(means, covariance, coefficients)

def _event_rate(coupon: CCSCoupon, row: int, date_index: Mapping[date, int],
                paths: DomesticGaussianPaths, projection: DiscountCurve,
                discount: DiscountCurve, model: LGM1F,
                observed: Mapping[tuple[str, date], float],
                terms_cache: dict[str, tuple[float, float, float]]) -> np.ndarray | float:
    if coupon.fixed_rate is not None:
        return coupon.fixed_rate
    if coupon.index is None or coupon.fixing_date is None:
        raise ExposureCCSPathError("source floating coupon lost its index fixing")
    asof, day = paths.grid.calendar_dates[0], paths.grid.calendar_dates[row]
    if coupon.fixing_date <= asof:
        return float(observed[coupon.index, coupon.fixing_date])
    if day >= coupon.fixing_date:
        fixing_row = date_index[coupon.fixing_date]
        fixing_time = paths.grid.model_times[fixing_row]
        key = f"{coupon.trade_id}:{coupon.leg_no}:{coupon.number}"
        if key not in terms_cache:
            terms_cache[key] = _projection_rate_terms(coupon, projection, discount,
                                                       model, fixing_time)
        a, b, tau = terms_cache[key]
        state = (paths.rate_domestic if coupon.currency == "EUR"
                 else paths.rate_foreign)[fixing_row]
        return (a * np.exp(b * state) - 1.0) / tau
    return None

def _fx_reset_adjustments(book: CCSContractBook,
                          curves: Mapping[str, DiscountCurve],
                          asof: date) -> dict[date, float]:
    """Align the t0 model spot with ORE's fixing-date/value-date convention.

    The correction uses pinned as-of USD/EUR source curves. A scenario-date ORE
    fixing comparison needs scenario discount curves, which domestic path objects
    do not carry; this frozen correction does not claim that parity.
    """
    calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    reference = _qd(asof)
    spot_value = calendar.advance(calendar.adjust(reference), 2, ql.Days)
    def ratio(day: ql.Date) -> float:
        domestic = curves["EUR"].discount(curves["EUR"].time_from_date(
            date(day.year(), day.month(), day.dayOfMonth())))
        foreign = curves["USD"].discount(curves["USD"].time_from_date(
            date(day.year(), day.month(), day.dayOfMonth())))
        return foreign / domestic
    spot_ratio = ratio(spot_value)
    result = {}
    reset_dates = {coupon.reset_notional.fixing_date
                   for contract in book.contracts for coupon in contract.coupons
                   if coupon.reset_notional is not None}
    reset_dates.update(event.reset_notional.fixing_date
                       for contract in book.contracts for event in contract.principal_events
                       if event.reset_notional is not None)
    for fixing_day in reset_dates:
        fixing = _qd(fixing_day)
        value_day = calendar.advance(fixing, 2, ql.Days)
        result[fixing_day] = ratio(value_day) / (spot_ratio * ratio(fixing))
        if not isfinite(result[fixing_day]) or result[fixing_day] <= 0:
            raise ExposureCCSPathError("invalid source FX reset settlement adjustment")
    return result
