"""CCS conditional marks using ORE's LGM market and fixing schedule."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

import numpy as np

from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.products.ccs import CCSContract, CCSCoupon, CCSPrincipalEvent, ResetNotional
from .ccs_lgm_types import (
    CouponKey, FixingKey, LgmCCSCashflowPathLedger, LgmCCSPathBindings,
    LgmCCSPathMarks, LgmCCSPathValues, source_fx_fixing_pairs,
)


def _coupon_key(coupon: CCSCoupon) -> CouponKey:
    return coupon.trade_id, coupon.leg_no, coupon.number


def _backfilled_rates(bindings: LgmCCSPathBindings) -> dict[CouponKey, np.ndarray]:
    coupons = {
        (coupon.trade_id, coupon.leg_no, coupon.number): coupon
        for contract in bindings.book.contracts for coupon in contract.coupons
    }
    result = {}
    for key, period in bindings.index_backfills.items():
        coupon = coupons[key]
        if coupon.index is None:
            raise ValueError("ORE index backfill is bound to a non-floating coupon")
        result[key] = bindings.market.forward_rate(
            coupon.index, period.update_date, period.value_date,
            period.maturity_date, period.accrual)
    return result


def _backfilled_fx(bindings: LgmCCSPathBindings) -> dict[FixingKey, np.ndarray]:
    quote_pairs = source_fx_fixing_pairs(bindings.book, bindings.market.paths.grid.calendar_dates[0])
    result = {}
    for key, period in bindings.fx_reset_backfills.items():
        base, quote = quote_pairs[key]
        if period.spot_value_date is None:
            result[key] = bindings.market.fx_forward(
                base, quote,
                period.update_date, period.value_date)
        else:
            result[key] = bindings.market.fx_index_forward(
                base, quote,
                period.update_date, period.spot_value_date, period.value_date)
    return result


def _reset_quote(reset: ResetNotional, value_date: date,
                 bindings: LgmCCSPathBindings,
                 pseudo: Mapping[FixingKey, np.ndarray]) -> np.ndarray:
    asof = bindings.market.paths.identity.clock_reference_date
    fixing = reset.fixing_date
    key = reset.source_fx_index, fixing
    count = len(bindings.market.paths.path_ids)
    if fixing < asof or (fixing == asof and (
            bindings.asof_fixing_treatment is AsOfFixingTreatment.RESOLVED_AT_T0
            or (value_date == asof and key in bindings.observed_fx_fixings))):
        try:
            return np.full(count, bindings.observed_fx_fixings[key])
        except KeyError as exc:
            raise ValueError(f"missing historical FX reset fixing: {key}") from exc
    if fixing < value_date:
        try:
            return pseudo[key]
        except KeyError as exc:
            raise ValueError(f"missing ORE backfilled FX reset fixing: {key}") from exc
    period = bindings.fx_reset_periods[key]
    try:
        spot_value_date = period.spot_value_date(value_date)
    except ValueError:
        return bindings.market.fx_forward(
            reset.fx_base_currency, reset.fx_quote_currency,
            value_date, period.value_date)
    return bindings.market.fx_index_forward(
        reset.fx_base_currency, reset.fx_quote_currency, value_date,
        spot_value_date, period.value_date)


def _reset_notional(reset: ResetNotional | None, currency: str,
                    value_date: date, fixed_notional: float | None,
                    bindings: LgmCCSPathBindings,
                    pseudo_fx: Mapping[FixingKey, np.ndarray]) -> np.ndarray:
    currency = currency.upper()
    count = len(bindings.market.paths.path_ids)
    if reset is None:
        if fixed_notional is None or not isfinite(fixed_notional):
            raise ValueError("CCS cashflow requires an explicit fixed or FX-reset notional")
        return np.full(count, fixed_notional)
    if currency not in {reset.foreign_currency, reset.domestic_currency}:
        raise ValueError("CCS cashflow currency differs from its FX-reset notional currencies")
    if currency == reset.foreign_currency:
        return np.full(count, reset.foreign_amount)
    quote = _reset_quote(reset, value_date, bindings, pseudo_fx)
    if not np.isfinite(quote).all() or np.any(quote <= 0):
        raise ValueError("FX fixing must be finite and positive")
    if reset.fx_base_currency == reset.domestic_currency:
        return reset.foreign_amount / quote
    return reset.foreign_amount * quote


def _coupon_rate(coupon: CCSCoupon, value_date: date,
                 bindings: LgmCCSPathBindings,
                 pseudo_rates: Mapping[CouponKey, np.ndarray]) -> np.ndarray:
    count = len(bindings.market.paths.path_ids)
    if coupon.fixed_rate is not None:
        return np.full(count, coupon.fixed_rate)
    if coupon.index is None or coupon.fixing_date is None:
        raise ValueError("CCS coupon must be fixed-rate or have a selected index fixing")
    key = _coupon_key(coupon)
    asof = bindings.market.paths.identity.clock_reference_date
    if coupon.fixing_date < asof or (coupon.fixing_date == asof and (
            bindings.asof_fixing_treatment is AsOfFixingTreatment.RESOLVED_AT_T0
            or (value_date == asof and (coupon.index,asof) in bindings.observed_fixings))):
        try:
            return np.full(count, bindings.observed_fixings[coupon.index, coupon.fixing_date])
        except KeyError as exc:
            raise ValueError(
                f"missing historical index fixing: {(coupon.index, coupon.fixing_date)}") from exc
    if coupon.fixing_date < value_date:
        try:
            return pseudo_rates[key]
        except KeyError as exc:
            raise ValueError(f"missing ORE backfilled index fixing: {key}") from exc
    period = bindings.index_periods[key]
    return bindings.market.forward_rate(coupon.index, value_date,
        period.value_date, period.maturity_date, period.accrual)


def _signed_coupon_amount(coupon: CCSCoupon, value_date: date,
                          bindings: LgmCCSPathBindings,
                          pseudo_rates: Mapping[CouponKey, np.ndarray],
                          pseudo_fx: Mapping[FixingKey, np.ndarray]) -> np.ndarray:
    notional = _reset_notional(coupon.reset_notional, coupon.currency, value_date,
                               coupon.fixed_notional, bindings, pseudo_fx)
    rate = _coupon_rate(coupon, value_date, bindings, pseudo_rates)
    sign = -1.0 if coupon.payer else 1.0
    amount = sign * notional * coupon.accrual * (rate + coupon.spread)
    if not np.isfinite(amount).all():
        raise ValueError("LGM CCS coupon amount must be finite")
    return amount


def _signed_principal_amount(event: CCSPrincipalEvent, value_date: date,
                             bindings: LgmCCSPathBindings,
                             pseudo_fx: Mapping[FixingKey, np.ndarray]) -> np.ndarray:
    count = len(bindings.market.paths.path_ids)
    if event.fixed_notional is not None:
        return np.full(count, event.signed_amount())
    if event.reset_notional is None:
        raise ValueError("CCS principal event requires an explicit fixed or FX-reset notional")
    reset = event.reset_notional
    notional = _reset_notional(reset, event.currency, value_date, None, bindings, pseudo_fx)
    direction = event.leg_direction * (-1 if event.payer else 1)
    amount = direction * notional
    if not np.isfinite(amount).all():
        raise ValueError("LGM CCS principal amount must be finite")
    return amount


def _flows(contract: CCSContract):
    return tuple((coupon.payment_date, "coupon", coupon) for coupon in contract.coupons) + tuple(
        (event.payment_date, "principal", event) for event in contract.principal_events)


def _flow_amount(flow, kind: str, value_date: date,
                 bindings: LgmCCSPathBindings,
                 pseudo_rates: Mapping[CouponKey, np.ndarray],
                 pseudo_fx: Mapping[FixingKey, np.ndarray]) -> np.ndarray:
    if kind == "coupon":
        return _signed_coupon_amount(flow, value_date, bindings, pseudo_rates, pseudo_fx)
    return _signed_principal_amount(flow, value_date, bindings, pseudo_fx)


def _price_marks(bindings: LgmCCSPathBindings) -> tuple[dict[str, np.ndarray],
        dict[CouponKey, np.ndarray], dict[FixingKey, np.ndarray]]:
    with bindings.market.reuse_bonds_by_row():
        return _price_marks_by_row(bindings)


def _price_marks_by_row(bindings: LgmCCSPathBindings) -> tuple[dict[str, np.ndarray],
        dict[CouponKey, np.ndarray], dict[FixingKey, np.ndarray]]:
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    count = len(market.paths.path_ids)
    marks = {contract.trade_id: np.zeros((len(dates), count), dtype=float)
             for contract in bindings.book.contracts}
    pseudo_rates = _backfilled_rates(bindings)
    pseudo_fx = _backfilled_fx(bindings)
    # Keep coupon/principal order within each trade, but price the whole
    # portfolio's live flows on one scenario date before moving the market.
    flows = tuple((contract.trade_id, payment_date, kind, flow)
                  for contract in bindings.book.contracts
                  for payment_date, kind, flow in _flows(contract))
    for row, valuation_date in enumerate(dates):
        for trade_id, payment_date, kind, flow in flows:
            if payment_date <= valuation_date:
                continue
            amount = _flow_amount(flow, kind, valuation_date, bindings, pseudo_rates, pseudo_fx)
            marks[trade_id][row] += market.cashflow_mark(
                flow.currency, amount, valuation_date, payment_date)
    return marks, pseudo_rates, pseudo_fx


def _source_hashes(bindings: LgmCCSPathBindings) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((
        ("contract_book", bindings.book.source_sha256),
        ("fx_conventions", bindings.book.fx_convention_sha256),
        *((f"source:{name}", digest) for name, digest in bindings.source_sha256),
    )))


def price_ccs_lgm_marks(bindings: LgmCCSPathBindings) -> LgmCCSPathMarks:
    """Revalue all live CCS flows on the configured LGM observation dates.

    Coupon fixings in a grid interval use ORE FixingManager's current-date
    backfill. Payment dates and contractual fixing dates do not add Sobol
    dimensions; the exact source term structures price off-grid cashflow dates.
    The result intentionally contains no payment ledger or XVA claim.
    """
    marks, _pseudo_rates, _pseudo_fx = _price_marks(bindings)
    return LgmCCSPathMarks(
        bindings.market.paths.grid.calendar_dates, bindings.market.paths.identity,
        bindings.market.measure_currency, marks,
        bindings.market.paths.model_spec_fingerprint, _source_hashes(bindings))


def price_ccs_lgm_paths(bindings: LgmCCSPathBindings) -> LgmCCSPathValues:
    """Revalue marks and a paid ledger when every payment date has a path row."""
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    date_index = {day: row for row, day in enumerate(dates)}
    marks, pseudo_rates, pseudo_fx = _price_marks(bindings)
    count = len(market.paths.path_ids)
    paid = {trade: np.zeros((len(dates), count), dtype=float) for trade in marks}
    ledger = []
    for contract in bindings.book.contracts:
        for payment_date, kind, flow in _flows(contract):
            if payment_date <= dates[0]:
                continue
            if payment_date not in date_index:
                raise ValueError("paid CCS ledger requires an exact scenario payment date")
            local_amount = _flow_amount(flow, kind, payment_date, bindings,
                                        pseudo_rates, pseudo_fx)
            if flow.currency == market.measure_currency:
                measure_amount = local_amount
            else:
                measure_amount = local_amount * market.fx_spot(
                    flow.currency, market.measure_currency, payment_date)
            paid[contract.trade_id][date_index[payment_date]] += measure_amount
            flow_id = (f"{flow.trade_id}:{flow.leg_no}:{flow.number}:coupon"
                       if kind == "coupon" else flow.event_id)
            ledger.append(LgmCCSCashflowPathLedger(
                flow.trade_id, flow_id, kind, payment_date, flow.currency,
                local_amount, measure_amount))
    return LgmCCSPathValues(
        tuple(dates), market.paths.identity, market.measure_currency,
        marks, paid, tuple(ledger), market.paths.model_spec_fingerprint,
        _source_hashes(bindings))


__all__ = ["price_ccs_lgm_marks", "price_ccs_lgm_paths"]
