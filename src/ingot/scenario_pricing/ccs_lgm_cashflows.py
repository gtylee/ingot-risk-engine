"""Shared CCS path-cashflow economics, independent of NumPy/Torch storage."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import NamedTuple

import numpy as np

from ingot.numerical.backend import NumericalBackend
from ingot.products.ccs import CCSCoupon, CCSPrincipalEvent, ResetNotional
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from .ccs_lgm_types import LgmCCSPathBindings, source_fx_fixing_pairs


class CcsIndexQuery(NamedTuple):
    index: str
    value_date: date
    maturity_date: date
    accrual: float


class CcsFxQuery(NamedTuple):
    base_currency: str
    quote_currency: str
    maturity_date: date
    spot_value_date: date | None


def ccs_coupon_amount(notional, rate, sign, accrual, spread):
    """Common original ordered CCS arithmetic, also on row-ordinal matrices."""
    return sign * notional * accrual * (rate + spread)


class CcsPathCashflows:
    """Value the exact bound fixing/reset schedule on one numerical market.

    The alternative market must bind the identical native source path grid;
    it may supply a contiguous path subset for graph evaluation. Historical
    data are constants, future/pseudo fixings remain market graph values.
    """

    def __init__(self, bindings: LgmCCSPathBindings, market=None):
        if not isinstance(bindings, LgmCCSPathBindings):
            raise TypeError("resolved CCS path bindings required")
        self.bindings = bindings
        self.market = bindings.market if market is None else market
        if self.market is bindings.market:
            self.backend = NumericalBackend.numpy()
            self.path_count = len(bindings.market.paths.path_ids)
        elif (getattr(self.market,"_sticky_date_scenario_view",False)
                and getattr(self.market,"source_market",None) is bindings.market
                and self.market.paths is bindings.market.paths):
            self.backend = NumericalBackend.numpy()
            self.path_count = len(bindings.market.paths.path_ids)
        else:
            if (getattr(self.market, "source_market", None) is not bindings.market
                    or self.market.paths is not bindings.market.paths
                    or self.market.measure_currency != bindings.market.measure_currency):
                raise ValueError("CCS numerical market differs from the exact bound source")
            self.backend = self.market.backend
            self.path_count = self.market.path_count
            if (not isinstance(self.backend, NumericalBackend)
                    or self.backend.identity.name != "torch"
                    or type(self.path_count) is not int
                    or not 0 < self.path_count <= len(bindings.market.paths.path_ids)):
                raise ValueError("CCS alternate market requires a typed Torch path slab")
            if self.path_count != len(bindings.market.paths.path_ids):
                start = getattr(self.market, "path_start", None)
                stop = getattr(self.market, "path_stop", None)
                if (type(start) is not int or type(stop) is not int
                        or not 0 <= start < stop <= len(bindings.market.paths.path_ids)
                        or stop-start != self.path_count):
                    raise ValueError("CCS numerical market requires exact contiguous path coordinates")

    def full(self, value: float):
        values = np.full(self.path_count, value, dtype=np.float64)
        return values if self.backend.identity.name == "numpy" else self.backend.array(values)

    def backfilled_rates(self, keys=None):
        bindings = self.bindings
        coupons = {
            (coupon.trade_id, coupon.leg_no, coupon.number): coupon
            for contract in bindings.book.contracts for coupon in contract.coupons
        }
        result = {}
        for key, period in bindings.index_backfills.items():
            if keys is not None and key not in keys:
                continue
            coupon = coupons[key]
            if coupon.index is None:
                raise ValueError("ORE index backfill is bound to a non-floating coupon")
            result[key] = self.market.forward_rate(
                coupon.index, period.update_date, period.value_date,
                period.maturity_date, period.accrual)
        return result

    def backfilled_fx(self, keys=None):
        bindings = self.bindings
        quote_pairs = source_fx_fixing_pairs(bindings.book, self.market.paths.grid.calendar_dates[0])
        result = {}
        for key, period in bindings.fx_reset_backfills.items():
            if keys is not None and key not in keys:
                continue
            base, quote = quote_pairs[key]
            if period.spot_value_date is None:
                result[key] = self.market.fx_forward(
                    base, quote,
                    period.update_date, period.value_date)
            else:
                result[key] = self.market.fx_index_forward(
                    base, quote,
                    period.update_date, period.spot_value_date, period.value_date)
        return result

    def reset_quote_source(self, reset: ResetNotional, value_date: date):
        """Resolve observed constant, pseudo-fixing key or exact forward query."""
        bindings = self.bindings
        asof = self.market.paths.identity.clock_reference_date
        fixing = reset.fixing_date
        key = reset.source_fx_index, fixing
        if fixing < asof or (fixing == asof and (
                bindings.asof_fixing_treatment is not AsOfFixingTreatment.ORE_UPDATE_INTERVAL
                or (value_date == asof and key in bindings.observed_fx_fixings))):
            try:
                return bindings.observed_fx_fixings[key]
            except KeyError as exc:
                raise ValueError(f"missing historical FX reset fixing: {key}") from exc
        if fixing < value_date:
            return key
        period = bindings.fx_reset_periods[key]
        try:
            spot_value_date = period.spot_value_date(value_date)
        except ValueError:
            spot_value_date = None
        return CcsFxQuery(reset.fx_base_currency, reset.fx_quote_currency,
                          period.value_date, spot_value_date)

    def reset_quote(self, reset: ResetNotional, value_date: date, pseudo):
        source = self.reset_quote_source(reset, value_date)
        if isinstance(source, CcsFxQuery):
            if source.spot_value_date is None:
                return self.market.fx_forward(source.base_currency, source.quote_currency,
                    value_date, source.maturity_date)
            return self.market.fx_index_forward(source.base_currency, source.quote_currency,
                value_date, source.spot_value_date, source.maturity_date)
        if isinstance(source, tuple):
            try:
                return pseudo[source]
            except KeyError as exc:
                raise ValueError(f"missing ORE backfilled FX reset fixing: {source}") from exc
        return self.full(source)

    def reset_notional(self, reset: ResetNotional | None, currency: str,
                       value_date: date, fixed_notional: float | None, pseudo_fx):
        currency = currency.upper()
        if reset is None:
            if fixed_notional is None or not isfinite(fixed_notional):
                raise ValueError("CCS cashflow requires an explicit fixed or FX-reset notional")
            return self.full(fixed_notional)
        if currency not in {reset.foreign_currency, reset.domestic_currency}:
            raise ValueError("CCS cashflow currency differs from its FX-reset notional currencies")
        if currency == reset.foreign_currency:
            return self.full(reset.foreign_amount)
        quote = self.reset_quote(reset, value_date, pseudo_fx)
        try:
            self.backend.validate_positive(quote)
        except ValueError as exc:
            raise ValueError("FX fixing must be finite and positive") from exc
        if reset.fx_base_currency == reset.domestic_currency:
            return reset.foreign_amount / quote
        return reset.foreign_amount * quote

    def coupon_rate_source(self, coupon: CCSCoupon, value_date: date):
        """Resolve source branch without evaluating any path vectors."""
        bindings = self.bindings
        if coupon.fixed_rate is not None:
            return coupon.fixed_rate
        if coupon.index is None or coupon.fixing_date is None:
            raise ValueError("CCS coupon must be fixed-rate or have a selected index fixing")
        key = (coupon.trade_id, coupon.leg_no, coupon.number)
        asof = self.market.paths.identity.clock_reference_date
        if coupon.fixing_date < asof or (coupon.fixing_date == asof and (
                bindings.asof_fixing_treatment is not AsOfFixingTreatment.ORE_UPDATE_INTERVAL
                or (value_date == asof and (coupon.index,asof) in bindings.observed_fixings))):
            try:
                return bindings.observed_fixings[coupon.index, coupon.fixing_date]
            except KeyError as exc:
                raise ValueError(
                    f"missing historical index fixing: {(coupon.index, coupon.fixing_date)}") from exc
        if coupon.fixing_date < value_date:
            return key
        period = bindings.index_periods[key]
        return CcsIndexQuery(coupon.index, period.value_date, period.maturity_date, period.accrual)

    def coupon_rate(self, coupon: CCSCoupon, value_date: date, pseudo_rates):
        source = self.coupon_rate_source(coupon, value_date)
        if isinstance(source, CcsIndexQuery):
            return self.market.forward_rate(source.index, value_date,
                source.value_date, source.maturity_date, source.accrual)
        if isinstance(source, tuple):
            try:
                return pseudo_rates[source]
            except KeyError as exc:
                raise ValueError(f"missing ORE backfilled index fixing: {source}") from exc
        return self.full(source)

    def signed_coupon_amount(self, coupon: CCSCoupon, value_date: date, pseudo_rates, pseudo_fx):
        notional = self.reset_notional(coupon.reset_notional, coupon.currency, value_date,
                                       coupon.fixed_notional, pseudo_fx)
        rate = self.coupon_rate(coupon, value_date, pseudo_rates)
        sign = -1.0 if coupon.payer else 1.0
        amount = ccs_coupon_amount(notional, rate, sign, coupon.accrual, coupon.spread)
        self.backend.validate(amount)
        return amount

    def signed_principal_amount(self, event: CCSPrincipalEvent, value_date: date, pseudo_fx):
        if event.fixed_notional is not None:
            return self.full(event.signed_amount())
        if event.reset_notional is None:
            raise ValueError("CCS principal event requires an explicit fixed or FX-reset notional")
        reset = event.reset_notional
        notional = self.reset_notional(reset, event.currency, value_date, None, pseudo_fx)
        direction = event.leg_direction * (-1 if event.payer else 1)
        amount = direction * notional
        self.backend.validate(amount)
        return amount

    def flow_amount(self, flow, kind, value_date, pseudo_rates, pseudo_fx):
        if kind == "coupon":
            return self.signed_coupon_amount(flow, value_date, pseudo_rates, pseudo_fx)
        return self.signed_principal_amount(flow, value_date, pseudo_fx)
