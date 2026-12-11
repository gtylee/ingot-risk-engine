"""Resolved event, binding and result types for LGM CCS pricing."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.products.ccs import CCSContractBook
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment


CouponKey = tuple[str, int, int]
FixingKey = tuple[str, date]


@dataclass(frozen=True, slots=True)
class LgmCCSIndexPeriod:
    """Index value/maturity dates and accrual for the contractual fixing."""

    value_date: date
    maturity_date: date
    accrual: float

    def __post_init__(self) -> None:
        if (self.maturity_date <= self.value_date
                or not isfinite(self.accrual) or self.accrual <= 0):
            raise ValueError("LGM CCS index period requires ordered dates and positive accrual")


@dataclass(frozen=True, slots=True)
class LgmCCSFXResetPeriod:
    """Contractual FX fixing date and its source-index value date."""

    fixing_date: date
    value_date: date
    spot_value_dates: tuple[tuple[date, date], ...] = ()

    def __post_init__(self) -> None:
        if self.value_date < self.fixing_date:
            raise ValueError("FX reset value date must not precede its fixing date")
        spots = tuple(self.spot_value_dates)
        if (tuple(valuation for valuation, _value in spots)
                != tuple(sorted(valuation for valuation, _value in spots))
                or len({valuation for valuation, _value in spots}) != len(spots)
                or any(value < valuation for valuation, value in spots)):
            raise ValueError("FX reset spot value dates must be ordered, unique, and valid")
        object.__setattr__(self, "spot_value_dates", spots)

    def spot_value_date(self, valuation_date: date) -> date:
        position = bisect_left(self.spot_value_dates, (valuation_date, date.min))
        if (position >= len(self.spot_value_dates)
                or self.spot_value_dates[position][0] != valuation_date):
            raise ValueError(f"missing FX spot settlement date for {valuation_date}")
        return self.spot_value_dates[position][1]


@dataclass(frozen=True, slots=True)
class LgmCCSIndexBackfill:
    """ORE pseudo fixing forecast made at a later scenario update date."""

    update_date: date
    forecast_fixing_date: date
    value_date: date
    maturity_date: date
    accrual: float

    def __post_init__(self) -> None:
        if (self.forecast_fixing_date < self.update_date
                or self.value_date < self.forecast_fixing_date
                or self.maturity_date <= self.value_date
                or not isfinite(self.accrual) or self.accrual <= 0):
            raise ValueError("invalid ORE index fixing backfill period")


@dataclass(frozen=True, slots=True)
class LgmCCSFXBackfill:
    """ORE pseudo FX fixing forecast made at a later scenario update date."""

    update_date: date
    forecast_fixing_date: date
    value_date: date
    spot_value_date: date | None = None

    def __post_init__(self) -> None:
        if self.forecast_fixing_date < self.update_date or self.value_date < self.forecast_fixing_date:
            raise ValueError("invalid ORE FX fixing backfill period")
        if (self.spot_value_date is not None
                and (self.spot_value_date < self.update_date
                     or self.value_date < self.spot_value_date)):
            raise ValueError("invalid ORE FX fixing spot settlement dates")


def source_fx_fixing_pairs(book: CCSContractBook, asof: date) -> dict[FixingKey, tuple[str, str]]:
    """Identify active fixing *quotes*, independent of contract notional amounts.

    A source index names one oriented market quote. Reset cashflows using the
    same index/date share that quote, but retain their own principal and
    foreign/domestic conversion in each ResetNotional.
    """
    pairs: dict[FixingKey, tuple[str, str]] = {}
    index_pairs: dict[str, tuple[str, str]] = {}
    for contract in book.contracts:
        for flow in (*contract.coupons, *contract.principal_events):
            reset = flow.reset_notional
            if flow.payment_date <= asof or reset is None:
                continue
            pair = reset.fx_base_currency, reset.fx_quote_currency
            if index_pairs.setdefault(reset.source_fx_index, pair) != pair:
                raise ValueError("one source FX index cannot bind conflicting quote orientations")
            pairs[(reset.source_fx_index, reset.fixing_date)] = pair
    return pairs


@dataclass(frozen=True, slots=True)
class LgmCCSPathBindings:
    """Resolved trade periods and FixingManager backfills on an unchanged path grid."""

    book: CCSContractBook
    market: LgmScenarioMarket
    index_periods: Mapping[CouponKey, LgmCCSIndexPeriod]
    observed_fixings: Mapping[FixingKey, float]
    observed_fx_fixings: Mapping[FixingKey, float]
    fx_reset_periods: Mapping[FixingKey, LgmCCSFXResetPeriod]
    index_backfills: Mapping[CouponKey, LgmCCSIndexBackfill] = field(default_factory=dict)
    fx_reset_backfills: Mapping[FixingKey, LgmCCSFXBackfill] = field(default_factory=dict)
    source_sha256: tuple[tuple[str, str], ...] = ()
    asof_fixing_treatment: AsOfFixingTreatment = AsOfFixingTreatment.RESOLVED_AT_T0

    def __post_init__(self) -> None:
        periods = dict(self.index_periods)
        rates = dict(self.observed_fixings)
        fx = dict(self.observed_fx_fixings)
        reset_periods = dict(self.fx_reset_periods)
        index_backfills = dict(self.index_backfills)
        fx_backfills = dict(self.fx_reset_backfills)
        hashes = tuple(self.source_sha256)
        dates = tuple(self.market.fixing_update_dates)
        asof = dates[0]
        last = dates[-1]
        if not isinstance(self.asof_fixing_treatment, AsOfFixingTreatment):
            raise ValueError("explicit CCS as-of fixing treatment is required")
        exact = self.asof_fixing_treatment is AsOfFixingTreatment.NATIVE_EXACT_EVENT
        update_asof = self.asof_fixing_treatment is AsOfFixingTreatment.ORE_UPDATE_INTERVAL
        def unresolved(day):
            return day > asof or (update_asof and day == asof)
        active_indices = {
            (coupon.trade_id, coupon.leg_no, coupon.number)
            for contract in self.book.contracts for coupon in contract.coupons
            if coupon.payment_date > asof and coupon.index is not None
            and coupon.fixing_date is not None and unresolved(coupon.fixing_date)
        }
        trade_ids = tuple(contract.trade_id for contract in self.book.contracts)
        if (not trade_ids or len(trade_ids) != len(set(trade_ids))
                or set(periods) != active_indices):
            raise ValueError("LGM CCS index periods must match every active future fixing")
        required_index_backfills = {
            (coupon.trade_id, coupon.leg_no, coupon.number)
            for contract in self.book.contracts for coupon in contract.coupons
            if coupon.payment_date > asof and coupon.index is not None
            and coupon.fixing_date is not None and unresolved(coupon.fixing_date) and coupon.fixing_date < last
        }
        if set(index_backfills) != required_index_backfills:
            raise ValueError("ORE index backfills must resolve every fixing before the grid horizon")
        for contract in self.book.contracts:
            for coupon in contract.coupons:
                key = (coupon.trade_id, coupon.leg_no, coupon.number)
                backfill = index_backfills.get(key)
                if backfill is None:
                    continue
                expected = (bisect_left(dates, coupon.fixing_date) if exact else
                            bisect_right(dates, coupon.fixing_date))
                if (expected >= len(dates) or dates[expected] != backfill.update_date
                        or exact and (backfill.update_date != coupon.fixing_date
                                      or backfill.update_date != backfill.forecast_fixing_date
                                      or (backfill.value_date, backfill.maturity_date, backfill.accrual) !=
                                      (periods[key].value_date, periods[key].maturity_date, periods[key].accrual))):
                    raise ValueError("native index backfill must use exact fixing date/period" if exact else
                                     "ORE index backfill must use the first scenario date after fixing")
        active_resets = {key for key in source_fx_fixing_pairs(self.book, asof) if unresolved(key[1])}
        if set(reset_periods) != active_resets:
            raise ValueError("FX reset periods must resolve every active future reset exactly")
        for key, period in reset_periods.items():
            if not isinstance(period, LgmCCSFXResetPeriod) or key[1] != period.fixing_date:
                raise ValueError("FX reset periods must bind their keyed fixing dates")
            if (period.spot_value_dates
                    and tuple(valuation for valuation, _value in period.spot_value_dates)
                    != tuple(day for day in dates if day <= period.fixing_date)):
                raise ValueError("FX spot settlement dates must cover the exact pre-fixing path grid")
        required_fx_backfills = {key for key in active_resets if key[1] < last}
        if set(fx_backfills) != required_fx_backfills:
            raise ValueError("ORE FX backfills must resolve every reset before the grid horizon")
        for key, backfill in fx_backfills.items():
            expected = (bisect_left(dates, key[1]) if exact else bisect_right(dates, key[1]))
            if (expected >= len(dates) or dates[expected] != backfill.update_date
                    or exact and (backfill.update_date != key[1]
                                  or backfill.forecast_fixing_date != key[1]
                                  or backfill.value_date != reset_periods[key].value_date)):
                raise ValueError("native FX backfill must use exact fixing date/period" if exact else
                                 "ORE FX backfill must use the first scenario date after fixing")
        if any(not isfinite(value) for value in rates.values()):
            raise ValueError("observed index fixings must be finite")
        if any(not isfinite(value) or value <= 0 for value in fx.values()):
            raise ValueError("observed FX fixings must be finite and positive")
        if any(day > asof for _name, day in (*rates, *fx)):
            raise ValueError("observed fixing history cannot include future dates")
        if (len({name for name, _ in hashes}) != len(hashes)
                or any(not name or len(digest) != 64
                       or any(char not in "0123456789abcdef" for char in digest)
                       for name, digest in hashes)):
            raise ValueError("LGM CCS source provenance must contain named SHA-256 values")
        for contract in self.book.contracts:
            for coupon in contract.coupons:
                if coupon.payment_date <= asof or coupon.index is None:
                    continue
                if coupon.index not in self.market.projection_curves:
                    raise ValueError(f"no selected LGM projection curve for {coupon.index}")
                if coupon.fixing_date is not None and unresolved(coupon.fixing_date):
                    if periods[(coupon.trade_id, coupon.leg_no, coupon.number)].accrual <= 0:
                        raise ValueError("LGM CCS projection accrual must be positive")
        object.__setattr__(self, "index_periods", MappingProxyType(periods))
        object.__setattr__(self, "observed_fixings", MappingProxyType(rates))
        object.__setattr__(self, "observed_fx_fixings", MappingProxyType(fx))
        object.__setattr__(self, "fx_reset_periods", MappingProxyType(reset_periods))
        object.__setattr__(self, "index_backfills", MappingProxyType(index_backfills))
        object.__setattr__(self, "fx_reset_backfills", MappingProxyType(fx_backfills))
        object.__setattr__(self, "source_sha256", hashes)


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
    """Raw LGM measure-currency marks and exact-grid paid flows."""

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
        if (not marks or set(marks) != set(paid) or any(not trade for trade in marks)):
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


@dataclass(frozen=True, slots=True)
class LgmCCSPathMarks:
    """Raw LGM measure-currency marks without an invented payment ledger."""

    dates: tuple[date, ...]
    identity: ScenarioIdentity
    measure_currency: str
    marks: Mapping[str, np.ndarray]
    model_spec_fingerprint: str
    source_sha256: tuple[tuple[str, str], ...]
    scope: str = "source_ccs_lgm_monthly_marks_no_settlement_ledger_no_xva"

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
            raise ValueError("LGM CCS marks require the exact ordered LGM measure identity")
        marks = {}
        for trade, values in self.marks.items():
            array = np.array(values, dtype=float, copy=True)
            if not trade or array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"LGM CCS marks[{trade}] must be finite [date,path]")
            array.setflags(write=False)
            marks[trade] = array
        hashes = tuple(self.source_sha256)
        if (not marks or len({name for name, _ in hashes}) != len(hashes)
                or any(not name or len(digest) != 64
                       or any(char not in "0123456789abcdef" for char in digest)
                       for name, digest in hashes)):
            raise ValueError("LGM CCS marks require trade identities and named SHA-256 provenance")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "measure_currency", currency)
        object.__setattr__(self, "marks", MappingProxyType(marks))
        object.__setattr__(self, "source_sha256", hashes)

    def deflated(self, market: LgmScenarioMarket) -> Mapping[str, np.ndarray]:
        if (market.paths.identity != self.identity
                or market.paths.grid.calendar_dates != self.dates
                or market.paths.model_spec_fingerprint != self.model_spec_fingerprint
                or market.measure_currency != self.measure_currency):
            raise ValueError("LGM deflation requires the exact path identity and original numeraire")
        result = {}
        for trade, matrix in self.marks.items():
            output = np.vstack([market.deflate(matrix[row], day)
                                for row, day in enumerate(self.dates)])
            output.setflags(write=False)
            result[trade] = output
        return MappingProxyType(result)


__all__ = [
    "CouponKey", "FixingKey", "LgmCCSIndexPeriod", "LgmCCSFXResetPeriod",
    "LgmCCSIndexBackfill", "LgmCCSFXBackfill", "LgmCCSPathBindings",
    "LgmCCSCashflowPathLedger", "LgmCCSPathValues", "LgmCCSPathMarks", "source_fx_fixing_pairs",
]
