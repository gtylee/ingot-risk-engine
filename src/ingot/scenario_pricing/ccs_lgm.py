"""Cashflow revaluation for resolved CCS terms on native ORE LGM paths.

This route uses the moved local discount/index curves and current scenario FX
spot in the ordinary discounting convention. Unknown future reset notionals
and fixings use their current scenario forwards separately; no joint
rate/FX covariance correction is added. Marks remain raw measure-currency
cash values until the caller explicitly applies the bound LGM numeraire.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.products.ccs import CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


CouponKey = tuple[str, int, int]
FixingKey = tuple[str, date]


@dataclass(frozen=True, slots=True)
class LgmCCSIndexPeriod:
    """Source-resolved index value/maturity dates and index accrual."""

    value_date: date
    maturity_date: date
    accrual: float

    def __post_init__(self) -> None:
        if (self.maturity_date <= self.value_date
                or not isfinite(self.accrual) or self.accrual <= 0):
            raise ValueError("LGM CCS index period requires ordered dates and positive accrual")


@dataclass(frozen=True, slots=True)
class LgmCCSFXResetPeriod:
    """Resolved fixing date and FX-index forward value date for one reset."""

    fixing_date: date
    value_date: date

    def __post_init__(self) -> None:
        if self.value_date < self.fixing_date:
            raise ValueError("FX reset value date must not precede its fixing date")


@dataclass(frozen=True, slots=True)
class LgmCCSPathBindings:
    """Resolved trade terms, curve periods, and observed fixing histories."""

    book: CCSContractBook
    market: LgmScenarioMarket
    index_periods: Mapping[CouponKey, LgmCCSIndexPeriod]
    observed_fixings: Mapping[FixingKey, float]
    observed_fx_fixings: Mapping[FixingKey, float]
    fx_reset_periods: Mapping[FixingKey, LgmCCSFXResetPeriod]

    def __post_init__(self) -> None:
        periods = dict(self.index_periods)
        rates = dict(self.observed_fixings)
        fx = dict(self.observed_fx_fixings)
        reset_periods = dict(self.fx_reset_periods)
        asof = self.market.paths.identity.clock_reference_date
        active_keys = {
            (coupon.trade_id, coupon.leg_no, coupon.number)
            for contract in self.book.contracts for coupon in contract.coupons
            if coupon.payment_date > self.market.paths.identity.clock_reference_date
            and coupon.index is not None
        }
        trade_ids = tuple(contract.trade_id for contract in self.book.contracts)
        if set(periods) != active_keys:
            raise ValueError("LGM CCS index periods must match all active floating coupons")
        if not trade_ids or len(trade_ids) != len(set(trade_ids)):
            raise ValueError("LGM CCS contract trade IDs must be nonempty and unique")
        active_resets = set()
        for contract in self.book.contracts:
            for flow in (*contract.coupons, *contract.principal_events):
                reset = flow.reset_notional
                if (flow.payment_date > asof and reset is not None
                        and reset.fixing_date > asof):
                    active_resets.add((reset.source_fx_index, reset.fixing_date))
        if set(reset_periods) != active_resets:
            raise ValueError("FX reset periods must resolve every active future reset exactly")
        if any(not isinstance(value, LgmCCSFXResetPeriod)
               or key[1] != value.fixing_date for key, value in reset_periods.items()):
            raise ValueError("FX reset periods must bind their keyed fixing dates")
        if any(not isfinite(value) for value in rates.values()):
            raise ValueError("observed index fixings must be finite")
        if any(not isfinite(value) or value <= 0 for value in fx.values()):
            raise ValueError("observed FX fixings must be finite and positive")
        if any(day > asof for _name, day in (*rates, *fx)):
            raise ValueError("observed fixing history cannot include future dates")
        for contract in self.book.contracts:
            for coupon in contract.coupons:
                if coupon.payment_date <= self.market.paths.identity.clock_reference_date:
                    continue
                if coupon.index is None:
                    continue
                if coupon.index not in self.market.projection_curves:
                    raise ValueError(f"no selected LGM projection curve for {coupon.index}")
                period = periods[(coupon.trade_id, coupon.leg_no, coupon.number)]
                if period.accrual <= 0:
                    raise ValueError("LGM CCS projection accrual must be positive")
        object.__setattr__(self, "index_periods", MappingProxyType(periods))
        object.__setattr__(self, "observed_fixings", MappingProxyType(rates))
        object.__setattr__(self, "observed_fx_fixings", MappingProxyType(fx))
        object.__setattr__(self, "fx_reset_periods", MappingProxyType(reset_periods))


@dataclass(frozen=True, slots=True)
class LgmCCSCashflowPathLedger:
    trade_id: str
    flow_id: str
    kind: str
    payment_date: date
    currency: str
    local_amount: np.ndarray
    amount_in_measure_currency: np.ndarray

    def __post_init__(self) -> None:
        for name in ("local_amount", "amount_in_measure_currency"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite path vector")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.local_amount.shape != self.amount_in_measure_currency.shape:
            raise ValueError("LGM CCS ledger local and measure-currency path axes differ")


@dataclass(frozen=True, slots=True)
class LgmCCSPathValues:
    """Raw LGM measure-currency marks and paid flows, before exposure use."""

    dates: tuple[date, ...]
    identity: ScenarioIdentity
    measure_currency: str
    marks: Mapping[str, np.ndarray]
    paid: Mapping[str, np.ndarray]
    ledger: tuple[LgmCCSCashflowPathLedger, ...]
    model_spec_fingerprint: str
    source_sha256: tuple[tuple[str, str], ...]
    scope: str = "source_ccs_lgm_raw_revaluation_not_domestic_bank_account_xva"

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        currency = self.measure_currency.upper()
        shape = (len(dates), len(self.identity.path_ids))
        if (not dates or any(b <= a for a, b in zip(dates, dates[1:]))
                or dates[0] != self.identity.clock_reference_date
                or self.identity.measure != "LGM"
                or self.identity.base_currency != currency
                or self.identity.measure_currency != currency
                or not self.model_spec_fingerprint):
            raise ValueError("LGM CCS values require the exact ordered LGM measure identity")
        marks, paid = {}, {}
        for name, target in (("marks", marks), ("paid", paid)):
            for trade, values in getattr(self, name).items():
                array = np.array(values, dtype=float, copy=True)
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"LGM CCS {name}[{trade}] must be finite [date,path]")
                array.setflags(write=False)
                target[trade] = array
        if (not marks or set(marks) != set(paid)
                or any(not trade for trade in marks)):
            raise ValueError("LGM CCS mark and paid maps must cover the same trades")
        hashes = tuple(self.source_sha256)
        if (len({name for name, _ in hashes}) != len(hashes)
                or any(not name or len(digest) != 64
                       or any(char not in "0123456789abcdef" for char in digest)
                       for name, digest in hashes)):
            raise ValueError("LGM CCS source provenance must contain named SHA-256 values")
        if any(flow.trade_id not in marks
               or len(flow.local_amount) != len(self.identity.path_ids)
               for flow in self.ledger):
            raise ValueError("LGM CCS cashflow ledger differs from the result trade/path identity")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "measure_currency", currency)
        object.__setattr__(self, "marks", MappingProxyType(marks))
        object.__setattr__(self, "paid", MappingProxyType(paid))
        object.__setattr__(self, "ledger", tuple(self.ledger))
        object.__setattr__(self, "source_sha256", hashes)

    def deflated(self, market: LgmScenarioMarket) -> tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray]]:
        """Return marks and paid flows divided once by the matching LGM numeraire."""
        if (market.paths.identity != self.identity
                or market.paths.grid.calendar_dates != self.dates
                or market.paths.model_spec_fingerprint != self.model_spec_fingerprint
                or market.measure_currency != self.measure_currency):
            raise ValueError("LGM deflation requires the exact path identity and original numeraire")
        def apply(values):
            result = {}
            for trade, matrix in values.items():
                out = np.vstack([market.deflate(matrix[row], day)
                                 for row, day in enumerate(self.dates)])
                out.setflags(write=False)
                result[trade] = out
            return MappingProxyType(result)
        return apply(self.marks), apply(self.paid)


def _coupon_key(coupon: CCSCoupon) -> CouponKey:
    return coupon.trade_id, coupon.leg_no, coupon.number


def _reset_quote(reset: ResetNotional, value_date: date, bindings: LgmCCSPathBindings) -> np.ndarray:
    asof = bindings.market.paths.identity.clock_reference_date
    fixing = reset.fixing_date
    key = reset.source_fx_index, fixing
    if fixing <= asof:
        try:
            quote = bindings.observed_fx_fixings[key]
        except KeyError as exc:
            raise ValueError(f"missing historical FX reset fixing: {key}") from exc
        return np.full(len(bindings.market.paths.path_ids), quote)
    if fixing <= value_date:
        return bindings.market.fx_spot(reset.fx_base_currency, reset.fx_quote_currency, fixing)
    period = bindings.fx_reset_periods.get(key)
    if period is None:
        raise ValueError(f"missing resolved FX reset forward period: {key}")
    return bindings.market.fx_forward(reset.fx_base_currency, reset.fx_quote_currency,
                                      value_date, period.value_date)


def _reset_notional(reset: ResetNotional | None, currency: str,
                    value_date: date, bindings: LgmCCSPathBindings,
                    fixed_notional: float | None) -> np.ndarray:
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
    quote = _reset_quote(reset, value_date, bindings)
    return np.asarray([reset.amount(float(value)) for value in quote], dtype=float)


def _coupon_rate(coupon: CCSCoupon, value_date: date,
                 bindings: LgmCCSPathBindings,
                 realized: Mapping[CouponKey, np.ndarray]) -> np.ndarray:
    count = len(bindings.market.paths.path_ids)
    if coupon.fixed_rate is not None:
        return np.full(count, coupon.fixed_rate)
    if coupon.index is None or coupon.fixing_date is None:
        raise ValueError("CCS coupon must be fixed-rate or have a selected index fixing")
    key = _coupon_key(coupon)
    if coupon.fixing_date <= bindings.market.paths.identity.clock_reference_date:
        try:
            return np.full(count, bindings.observed_fixings[coupon.index, coupon.fixing_date])
        except KeyError as exc:
            raise ValueError(f"missing historical index fixing: {(coupon.index, coupon.fixing_date)}") from exc
    if coupon.fixing_date <= value_date:
        try:
            return realized[key]
        except KeyError as exc:
            raise ValueError("realized LGM coupon fixing is not available at its observation date") from exc
    period = bindings.index_periods[key]
    return bindings.market.forward_rate(coupon.index, value_date, period.value_date,
                                        period.maturity_date, period.accrual)


def _signed_coupon_amount(coupon: CCSCoupon, value_date: date,
                          bindings: LgmCCSPathBindings,
                          realized: Mapping[CouponKey, np.ndarray]) -> np.ndarray:
    notional = _reset_notional(coupon.reset_notional, coupon.currency, value_date,
                               bindings, coupon.fixed_notional)
    rate = _coupon_rate(coupon, value_date, bindings, realized)
    sign = -1.0 if coupon.payer else 1.0
    amount = sign * notional * coupon.accrual * (rate + coupon.spread)
    if not np.isfinite(amount).all():
        raise ValueError("LGM CCS coupon amount must be finite")
    return amount


def _signed_principal_amount(event: CCSPrincipalEvent, value_date: date,
                             bindings: LgmCCSPathBindings) -> np.ndarray:
    count = len(bindings.market.paths.path_ids)
    if event.fixed_notional is not None:
        return np.full(count, event.signed_amount())
    if event.reset_notional is None:
        raise ValueError("CCS principal event requires an explicit fixed or FX-reset notional")
    reset = event.reset_notional
    notional = _reset_notional(reset, event.currency, value_date, bindings, None)
    direction = event.leg_direction * (-1 if event.payer else 1)
    amount = direction * notional
    if not np.isfinite(amount).all():
        raise ValueError("LGM CCS principal amount must be finite")
    return amount


def price_ccs_lgm_paths(bindings: LgmCCSPathBindings) -> LgmCCSPathValues:
    """Revalue CCS coupons and principal flows on an ORE LGM scenario market."""
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    asof = dates[0]
    count = len(market.paths.path_ids)
    index = {day: row for row, day in enumerate(dates)}
    contracts = bindings.book.contracts
    marks = {contract.trade_id: np.zeros((len(dates), count), dtype=float)
             for contract in contracts}
    paid = {contract.trade_id: np.zeros((len(dates), count), dtype=float)
            for contract in contracts}
    realized: dict[CouponKey, np.ndarray] = {}
    ledger: list[LgmCCSCashflowPathLedger] = []

    # Freeze each future fixing from the scenario curve at its own observation
    # date. It becomes known only to marks on that date and later.
    for contract in contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date <= asof or coupon.fixed_rate is not None
                    or coupon.fixing_date is None or coupon.fixing_date <= asof):
                continue
            if coupon.fixing_date not in index:
                raise ValueError("future CCS index fixing date is not on the exact scenario grid")
            period = bindings.index_periods[_coupon_key(coupon)]
            realized[_coupon_key(coupon)] = market.forward_rate(
                coupon.index, coupon.fixing_date, period.value_date,
                period.maturity_date, period.accrual)

    for contract in contracts:
        flows = []
        for coupon in contract.coupons:
            if coupon.payment_date <= asof:
                continue
            if coupon.payment_date not in index:
                raise ValueError("future CCS payment date is not on the exact scenario grid")
            flows.append((coupon.payment_date, "coupon", coupon))
        for event in contract.principal_events:
            if event.payment_date <= asof:
                continue
            if event.payment_date not in index:
                raise ValueError("future CCS principal date is not on the exact scenario grid")
            flows.append((event.payment_date, "principal", event))

        for payment_date, kind, flow in flows:
            if kind == "coupon":
                assert isinstance(flow, CCSCoupon)
                if flow.fixed_rate is None and (flow.index is None or flow.fixing_date is None):
                    raise ValueError("floating CCS coupon lost its selected index fixing")
                if flow.reset_notional is not None and flow.reset_notional.fixing_date > asof:
                    if flow.reset_notional.fixing_date not in index:
                        raise ValueError("future CCS FX reset date is not on the exact scenario grid")
            else:
                assert isinstance(flow, CCSPrincipalEvent)
                if (flow.reset_notional is not None
                        and flow.reset_notional.fixing_date > asof
                        and flow.reset_notional.fixing_date not in index):
                    raise ValueError("future CCS principal reset date is not on the exact scenario grid")

            local_at_payment = (_signed_coupon_amount(flow, payment_date, bindings, realized)
                                if kind == "coupon" else
                                _signed_principal_amount(flow, payment_date, bindings))
            pay_row = index[payment_date]
            if flow.currency == market.measure_currency:
                paid_measure = local_at_payment
            else:
                paid_measure = local_at_payment * market.fx_spot(
                    flow.currency, market.measure_currency, payment_date)
            paid[contract.trade_id][pay_row] += paid_measure
            flow_id = (f"{flow.trade_id}:{flow.leg_no}:{flow.number}:coupon"
                       if kind == "coupon" else flow.event_id)
            ledger.append(LgmCCSCashflowPathLedger(
                flow.trade_id, flow_id, kind, payment_date, flow.currency,
                local_at_payment, paid_measure))

            for row, valuation_date in enumerate(dates[:pay_row]):
                amount = (_signed_coupon_amount(flow, valuation_date, bindings, realized)
                          if kind == "coupon" else
                          _signed_principal_amount(flow, valuation_date, bindings))
                marks[contract.trade_id][row] += market.cashflow_mark(
                    flow.currency, amount, valuation_date, payment_date)

    return LgmCCSPathValues(
        tuple(dates), market.paths.identity, market.measure_currency,
        marks, paid, tuple(ledger), market.paths.model_spec_fingerprint,
        tuple(sorted((
            ("contract_book", bindings.book.source_sha256),
            ("fx_conventions", bindings.book.fx_convention_sha256),
        ))),
    )


__all__ = [
    "LgmCCSIndexPeriod", "LgmCCSFXResetPeriod", "LgmCCSPathBindings", "LgmCCSCashflowPathLedger",
    "LgmCCSPathValues", "price_ccs_lgm_paths",
]
