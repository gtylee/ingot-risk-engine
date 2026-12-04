"""Bounded path valuation for one uncollateralized EUR fixed/EURIBOR-6M swap.

Paths are accepted only when their curve and model fingerprints match the
explicit pricing inputs. Observed fixing inputs are raw index rates before
spread; future path fixings are frozen at their fixing event. Collateral is a
separate downstream package and does not change these ex-dividend marks.
"""
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping, Sequence

import numpy as np

from ingot.curve_views import ContinuousCurveView, curve_fingerprint
from ingot.domain import CashflowSpec
from ingot.exposure import TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              model_spec_fingerprint, parameter_fingerprint)


FixingKey = tuple[str, int, int]
CONTRACTUAL_PERIOD_FORWARD = "contractual-accrual-period-forward"


@dataclass(frozen=True, slots=True)
class SwapPathValues:
    """Ex-dividend swap marks and signed paid amounts in ``[date,path]`` order.

    Rows begin on the scenario reference date; arrays are copied, validated and
    made read-only. The trade ID and full scenario identity bind the result to
    its source path run.
    """
    dates: tuple[date, ...]
    values: np.ndarray                 # [date, path], ex-dividend
    paid_cashflows: np.ndarray         # [date, path], signed at payment dates
    identity: ScenarioIdentity
    trade_id: str
    rate_projection_convention: str | None
    index_period_mismatches: tuple[tuple[FixingKey, date, date], ...]

    def __post_init__(self):
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date or not self.trade_id
                or any(right <= left for left, right in zip(dates, dates[1:]))):
            raise ValueError("swap path result needs a trade ID and grid beginning at the scenario reference date")
        shape = (len(dates), len(self.identity.path_ids))
        values = np.array(self.values, dtype=float, copy=True)
        paid = np.array(self.paid_cashflows, dtype=float, copy=True)
        if values.shape != shape or paid.shape != shape or not np.isfinite(values).all() or not np.isfinite(paid).all():
            raise ValueError("swap values and paid cashflows must be finite [date, path] arrays")
        values.setflags(write=False)
        paid.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "paid_cashflows", paid)
        mismatches = tuple(self.index_period_mismatches)
        if self.rate_projection_convention not in {None, CONTRACTUAL_PERIOD_FORWARD}:
            raise ValueError("unsupported floating-rate projection convention")
        if mismatches and self.rate_projection_convention != CONTRACTUAL_PERIOD_FORWARD:
            raise ValueError("irregular index periods require the contractual-period forward convention")
        object.__setattr__(self, "index_period_mismatches", mismatches)


def _fixing_key(spec: CashflowSpec) -> FixingKey:
    return (spec.trade_id, spec.leg_no, spec.cashflow_no)


def _raw_fixing(value, npath: int, key: FixingKey) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        result = np.full(npath, float(array))
    elif array.shape == (npath,):
        result = np.array(array, dtype=float, copy=True)
    else:
        raise ValueError(f"raw fixing for {key} must be a scalar or one value per path")
    if not np.isfinite(result).all():
        raise ValueError(f"raw fixing for {key} must be finite")
    result.setflags(write=False)
    return result


def _check_specifications(specs: Sequence[CashflowSpec], asof: date) -> tuple[CashflowSpec, ...]:
    rows = tuple(specs)
    if not rows:
        raise ValueError("non-empty EUR cashflow specs required")
    if len({row.trade_id for row in rows}) != 1:
        raise ValueError("first scenario pricing slice supports exactly one trade")
    if any(row.currency != "EUR" for row in rows):
        raise ValueError("first scenario pricing slice supports only EUR cashflows")
    coupon_ids = [(row.trade_id, row.leg_no, row.cashflow_no) for row in rows]
    if len(coupon_ids) != len(set(coupon_ids)):
        raise ValueError("cashflow identities must be unique within the trade")
    # Valuation is ex-dividend at as-of: cashflows due on or before that date
    # are settled and are not part of either the mark or its future paid ledger.
    active = tuple(row for row in rows if row.pay_date > asof)
    if any(row.pay_date != row.accrual_end for row in active):
        raise ValueError("delayed payment dates are unsupported in the first scenario pricing slice")
    floating = tuple(row for row in active if row.index is not None)
    for row in floating:
        if row.index.upper() != "EUR-EURIBOR-6M":
            raise ValueError("first scenario pricing slice supports exactly EUR-EURIBOR-6M")
        if abs(row.accrual - (row.accrual_end - row.accrual_start).days / 360.0) > 1e-10:
            raise ValueError("index/payment accrual mismatch is unsupported in the first slice")
        if row.fixing_date is None or row.fixing_date > row.accrual_start:
            raise ValueError("EURIBOR fixing must be on or before the accrual start")
    keys = [_fixing_key(row) for row in floating]
    if len(keys) != len(set(keys)):
        raise ValueError("floating coupon fixing identities must be unique")
    return active


def price_swap_paths(specs: Sequence[CashflowSpec], paths: ScenarioPaths,
                     curves: Mapping[str, ContinuousCurveView], params: LGMParams,
                     *, observed_fixings: Mapping[FixingKey, float | Sequence[float]] | None = None,
                     rate_projection_convention: str | None = None) -> SwapPathValues:
    """Price one EUR fixed/6M float trade on paths bound to the EUR curve/model.

    Exactly one trade and the ``EUR-EURIBOR-6M`` index are supported. A fixing
    key is ``(trade_id, leg_no, cashflow_no)``; supplied values are raw index
    rates before spread. Historical fixings are required for active coupons
    whose fixing date is on or before as-of. Future fixings are projected from
    conditional bonds, then frozen on the fixing date. Delayed payments and
    index/payment accrual mismatches are rejected. Active future accrual,
    fixing and payment dates must be on the grid. At payment, the signed amount
    is recorded separately and removed from the ex-dividend value. Floating
    forwards use the explicit contractual-accrual-period convention, which can
    differ from standard EURIBOR-6M index maturity for irregular coupon dates.
    The optional convention is required when floating coupons are present.
    """
    if paths.measure != "LGM" or paths.base_currency != "EUR" or paths.measure_currency != "EUR":
        raise ValueError("swap path valuation requires EUR LGM measure")
    if set(curves) != {"EUR"}:
        raise ValueError("first path valuation requires one explicit EUR curve")
    curve = curves["EUR"]
    if (set(paths.curve_fingerprints) != {"EUR"} or set(paths.model_fingerprints) != {"EUR"}
            or paths.fx_spots or set(paths.rate_states) != {"EUR"}):
        raise ValueError("first path valuation requires single-currency EUR paths and one EUR curve")
    if curve.reference_date != paths.identity.clock_reference_date or curve.day_counter != paths.identity.day_counter:
        raise ValueError("curve clock/reference date must match scenario identity")
    if paths.model_fingerprints.get("EUR") != parameter_fingerprint(params):
        raise ValueError("model parameters differ from those used to generate scenario paths")
    expected_model = model_spec_fingerprint(MultiCcyLgmParams({"EUR": params}, {}, ((1.0,),)))
    if paths.model_spec_fingerprint != expected_model:
        raise ValueError("scenario model specification differs from the single EUR LGM model")
    if paths.curve_fingerprints.get("EUR") != curve_fingerprint(curve, paths.grid.calendar_dates, paths.grid.model_times):
        raise ValueError("curve provenance or values differ from those used to generate scenario paths")
    if not hasattr(curve, "time_from_date"):
        raise ValueError("path valuation requires an explicit curve date-to-model-time mapping")
    for value_date, model_time in zip(paths.grid.calendar_dates, paths.grid.model_times):
        mapped = float(curve.time_from_date(value_date))
        if not isfinite(mapped) or abs(mapped - model_time) > 1e-12:
            raise ValueError("curve date-to-time mapping differs from the scenario model-time grid")

    asof = paths.identity.clock_reference_date
    specifications = tuple(specs)
    rows = _check_specifications(specifications, asof)
    trade_id = specifications[0].trade_id
    floating_rows = tuple(row for row in rows if row.index is not None)
    if floating_rows and rate_projection_convention != CONTRACTUAL_PERIOD_FORWARD:
        raise ValueError(
            "floating-rate valuation requires explicit contractual-accrual-period-forward convention"
        )
    if not floating_rows and rate_projection_convention is not None:
        raise ValueError("fixed-only swap cannot declare a floating-rate projection convention")
    index_period_mismatches = tuple(
        (_fixing_key(row), row.accrual_end, row.index_maturity_date)
        for row in floating_rows
        if row.index_maturity_date is not None and row.index_maturity_date != row.accrual_end
    )
    grid = paths.grid.calendar_dates
    npath = len(paths.identity.path_ids)
    # Observed history is keyed by contractual coupon identity, not by fixing
    # date alone, and stores the index rate before the leg spread is added.
    supplied = dict(observed_fixings or {})
    floating = {_fixing_key(row): row for row in rows if row.index is not None}
    raw_fixings: dict[FixingKey, np.ndarray] = {}
    for key, value in supplied.items():
        row = floating.get(key)
        if row is None:
            raise ValueError(f"observed fixing does not identify an active floating coupon: {key}")
        if row.fixing_date > asof:
            raise ValueError(f"future fixing cannot be supplied as observed history: {key}")
        raw_fixings[key] = _raw_fixing(value, npath, key)
    for key, row in floating.items():
        if row.fixing_date <= asof and key not in raw_fixings:
            raise ValueError(f"missing historical fixing for {key}")

    event_dates = {asof}
    for row in rows:
        event_dates.update(d for d in (row.accrual_start, row.accrual_end, row.pay_date, row.fixing_date)
                           if d is not None and d >= asof)
    if any(value_date not in grid for value_date in event_dates):
        raise ValueError("scenario grid must contain every active future fixing, accrual, and payment date")
    date_index = {value_date: i for i, value_date in enumerate(grid)}
    model = LGM1F(params)
    values = np.zeros((len(grid), npath), dtype=float)
    paid = np.zeros_like(values)

    for di, value_date in enumerate(grid):
        t = paths.grid.model_times[di]
        x = paths.rate_states["EUR"][di]
        for row in rows:
            if row.pay_date < value_date:
                continue
            sign = -1.0 if row.payer else 1.0
            if row.fixed_rate is not None:
                coupon = np.full(npath, row.fixed_rate)
            else:
                key = _fixing_key(row)
                fixing_date = row.fixing_date
                if fixing_date <= value_date and key in raw_fixings:
                    index_rate = raw_fixings[key]
                elif fixing_date < value_date:
                    raise ValueError(f"missing historical fixing for {key}")
                else:
                    start_time = float(curve.time_from_date(row.accrual_start))
                    end_time = float(curve.time_from_date(row.accrual_end))
                    if start_time < t or end_time <= start_time:
                        raise ValueError("future EURIBOR fixing must precede its accrual period")
                    start_bond = model.conditional_bond(t, start_time, x, curve)
                    end_bond = model.conditional_bond(t, end_time, x, curve)
                    index_rate = (start_bond / end_bond - 1.0) / row.accrual
                    if fixing_date == value_date:
                        # Freeze the pathwise index rate only at its fixing event.
                        raw_fixings[key] = np.array(index_rate, dtype=float, copy=True)
                coupon = index_rate + row.spread

            amount = sign * row.notional * row.accrual * coupon
            if not np.isfinite(amount).all():
                raise ValueError("scenario coupon amounts must be finite")
            if row.pay_date == value_date:
                # Preserve realized cash separately from the remaining mark.
                paid[di] += amount
                continue
            pay_time = paths.grid.model_times[date_index[row.pay_date]]
            bond = model.conditional_bond(t, pay_time, x, curve)
            values[di] += amount * bond

    values.setflags(write=False)
    paid.setflags(write=False)
    return SwapPathValues(grid, values, paid, paths.identity, trade_id,
                          rate_projection_convention, index_period_mismatches)


def to_trade_mark_cube(result: SwapPathValues, trade_id: str, currency: str = "EUR") -> TradeMarkCube:
    """Adapt this trade's ``[date,path]`` marks to raw exposure-cube order."""
    if trade_id != result.trade_id:
        raise ValueError("mark trade_id must match the priced swap path result")
    if currency.upper() != result.identity.base_currency:
        raise ValueError("path marks must be in scenario base currency")
    return TradeMarkCube((trade_id,), result.dates, (tuple(map(tuple, result.values.T)),),
                         currency.upper(), result.identity.day_counter,
                         result.identity.path_ids, result.identity)


__all__ = ["FixingKey", "CONTRACTUAL_PERIOD_FORWARD", "SwapPathValues",
           "price_swap_paths", "to_trade_mark_cube"]
