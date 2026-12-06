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
from ingot.adapters.product_inputs.ore_ccs import _CONVENTIONS_SHA256, _PORTFOLIO_SHA256

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import (
    ExposureCCSPathError, CCSCashflowPathLedger, ExposureCCSPathValues,
    _path_arrays_fingerprint)
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _validate, _py
from ingot.adapters.scenario_inputs.exposure_ccs_path_kernel import (
    _MomentCache, _event_rate, _fx_reset_adjustments, _projection_rate_terms)

def price_exposure_ccs_paths(
    book: CCSContractBook, paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams, discount_curves: Mapping[str, DiscountCurve],
    projection_curves: Mapping[str, DiscountCurve], *, initial_fx_spot: float,
    source_market: ExposureMarketAssembly,
) -> ExposureCCSPathValues:
    """Price source CCS flows pathwise under the EUR domestic bank account.

    Marks are exact conditional Gaussian exponential moments for the supplied
    LGM/FX model and the source at-par coupon rule. FX reset coupons retain the
    covariance between their reset fixing, index fixing and payment numeraire.
    The result is a path valuation diagnostic; it does not calculate CVA/XVA.
    """
    indices, spec, observed_fixings, projection_fingerprints, fixing_source_sha256 = _validate(
        book, paths, models, discount_curves, projection_curves, initial_fx_spot,
        source_market)
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    asof = dates[0]
    reset_adjustments = _fx_reset_adjustments(book, discount_curves, asof)
    moment_cache = _MomentCache(spec, paths, reset_adjustments)
    lgm = {"EUR": LGM1F(models.ir_params["EUR"]),
           "USD": LGM1F(models.ir_params["USD"])}
    marks = {contract.trade_id: np.zeros(paths.log_fx_spot.shape) for contract in book.contracts}
    paid = {contract.trade_id: np.zeros(paths.log_fx_spot.shape) for contract in book.contracts}
    ledger: list[CCSCashflowPathLedger] = []
    rate_terms: dict[str, tuple[float, float, float]] = {}

    def fx_at_reset(reset, row: int) -> np.ndarray | None:
        if reset is None:
            return None
        if reset.fixing_date <= asof:
            source = float(observed_fixings[reset.source_fx_index, reset.fixing_date])
            if source <= 0:
                raise ExposureCCSPathError("historical source FX fixing must be positive")
            return np.full(len(paths.identity.path_ids), 1.0/source)
        if dates[row] >= reset.fixing_date:
            return (paths.fx_spot[indices[reset.fixing_date]]
                    * reset_adjustments[reset.fixing_date])
        return None

    def add_expected_mark(trade_id: str, pay_date: date, currency: str, row: int,
                          coupon: CCSCoupon | None = None,
                          event: CCSPrincipalEvent | None = None) -> None:
        day, t = dates[row], times[row]
        pay_t = times[indices[pay_date]]
        base_terms: dict[tuple[str, float], float] = {("DOMESTIC_ACCOUNT", pay_t): -1.0}
        if currency == "USD":
            base_terms[("FX", pay_t)] = base_terms.get(("FX", pay_t), 0.0) + 1.0
        elif currency != "EUR":
            raise ExposureCCSPathError(f"unsupported CCS cashflow currency {currency}")

        reset = coupon.reset_notional if coupon is not None else (
            event.reset_notional if event is not None else None)
        reset_value = fx_at_reset(reset, row)
        if reset is None:
            notional_factor = (coupon.fixed_notional if coupon is not None
                               and coupon.fixed_notional is not None else 1.0)
            reset_fix_time = None
        elif reset_value is not None:
            notional_factor = reset.foreign_amount * reset_value
            reset_fix_time = None
        else:
            notional_factor = reset.foreign_amount
            reset_fix_time = times[indices[reset.fixing_date]]
            base_terms[("FX_RESET", reset_fix_time)] = base_terms.get(
                ("FX_RESET", reset_fix_time), 0.0) + 1.0

        if event is not None:
            direction = event.leg_direction * (-1.0 if event.payer else 1.0)
            if event.fixed_notional is not None:
                notional_factor = direction * event.fixed_notional
            else:
                notional_factor *= direction
            marks[trade_id][row] += notional_factor * moment_cache.expectation(row, base_terms)
            return

        assert coupon is not None
        sign = -1.0 if coupon.payer else 1.0
        if coupon.fixed_rate is not None:
            coupon_value = coupon.fixed_rate + coupon.spread
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual * coupon_value
                                      * moment_cache.expectation(row, base_terms))
            return
        if coupon.index is None or coupon.fixing_date is None:
            raise ExposureCCSPathError("source floating coupon is incomplete")
        rate_value = _event_rate(coupon, row, indices, paths,
                                 projection_curves[coupon.index],
                                 discount_curves[coupon.currency], lgm[coupon.currency],
                                 observed_fixings, rate_terms)
        if rate_value is not None:
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual
                * (rate_value + coupon.spread) * moment_cache.expectation(row, base_terms))
            return
        fixing_t = times[indices[coupon.fixing_date]]
        key = f"{coupon.trade_id}:{coupon.leg_no}:{coupon.number}"
        if key not in rate_terms:
            rate_terms[key] = _projection_rate_terms(
                coupon, projection_curves[coupon.index], discount_curves[coupon.currency],
                lgm[coupon.currency], fixing_t)
        a, b, tau = rate_terms[key]
        rate_kind = "EUR_RATE" if coupon.currency == "EUR" else "USD_RATE"
        rate_terms_plus = dict(base_terms)
        rate_terms_plus[(rate_kind, fixing_t)] = b
        first = moment_cache.expectation(row, rate_terms_plus)
        second = moment_cache.expectation(row, base_terms)
        marks[trade_id][row] += (sign * notional_factor * coupon.accrual
            * (a / tau * first + (coupon.spread - 1.0/tau) * second))

    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= asof:
                continue
            pay_row = indices[coupon.payment_date]
            rate_value = _event_rate(coupon, pay_row, indices, paths,
                                     projection_curves[coupon.index] if coupon.index else discount_curves[coupon.currency],
                                     discount_curves[coupon.currency], lgm[coupon.currency],
                                     observed_fixings, rate_terms)
            if rate_value is None:
                raise ExposureCCSPathError("payment grid precedes the source coupon fixing")
            if isinstance(rate_value, np.ndarray):
                coupon_rate = rate_value
            else:
                coupon_rate = np.full(len(paths.identity.path_ids), float(rate_value))
            reset_value = fx_at_reset(coupon.reset_notional, pay_row)
            notional = (np.full(len(paths.identity.path_ids), coupon.fixed_notional)
                        if coupon.reset_notional is None else
                        coupon.reset_notional.foreign_amount * reset_value)
            if notional is None:
                raise ExposureCCSPathError("coupon payment lacks a resolved reset fixing")
            local = (-1.0 if coupon.payer else 1.0) * notional * coupon.accrual * (
                coupon_rate + coupon.spread)
            fx_payment = paths.fx_spot[pay_row] if coupon.currency == "USD" else 1.0
            eur_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += eur_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id,
                f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon", "coupon",
                coupon.payment_date, coupon.currency, local, eur_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, coupon.payment_date,
                                  coupon.currency, row, coupon=coupon)
        for event in contract.principal_events:
            if event.payment_date <= asof:
                continue
            pay_row = indices[event.payment_date]
            reset_value = fx_at_reset(event.reset_notional, pay_row)
            if event.fixed_notional is not None:
                local = np.full(len(paths.identity.path_ids), event.signed_amount())
            else:
                if reset_value is None:
                    raise ExposureCCSPathError("principal payment lacks a resolved reset fixing")
                direction = event.leg_direction * (-1.0 if event.payer else 1.0)
                local = direction * event.reset_notional.foreign_amount * reset_value
            fx_payment = paths.fx_spot[pay_row] if event.currency == "USD" else 1.0
            eur_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += eur_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id, event.event_id,
                "principal", event.payment_date, event.currency, local, eur_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, event.payment_date, event.currency,
                                  row, event=event)

    return ExposureCCSPathValues(dates, paths.identity, marks, paid, tuple(ledger),
        paths.model_spec_fingerprint, paths.model_fingerprints, paths.curve_fingerprints,
        projection_fingerprints, _path_arrays_fingerprint(paths), paths.domestic_deflator,
        tuple(sorted({**source_market.source_sha256,
                      "portfolio_ccs.xml": book.source_sha256,
                      "fx_conventions.xml": book.fx_convention_sha256,
                      "fixings_20160205.txt": fixing_source_sha256}.items())))
