"""Single-currency swap path pricing and mark adaptation."""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence

import numpy as np

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView, curve_fingerprint
from ingot.conventions.indices import IndexOverrideSpec
from ingot.domain import CashflowSpec
from ingot.exposure import TradeMarkCube
from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              model_spec_fingerprint, parameter_fingerprint)
from .types import (CONTRACTUAL_PERIOD_FORWARD, FixingKey, SwapPathValues,
                    _check_specifications, _fixing_key, _raw_fixing)


def _scenario_currency(paths: ScenarioPaths, context: str) -> str:
    """Return the sole domestic currency declared by the scenario identity."""
    identity = paths.identity
    currency = identity.measure_currency
    if (identity.measure != "LGM" or identity.base_currency != currency
            or paths.measure != identity.measure
            or paths.base_currency != identity.base_currency
            or paths.measure_currency != identity.measure_currency):
        raise ValueError(
            f"{context} requires matching base and measure currencies on an LGM scenario"
        )
    if paths.fx_spots or set(paths.rate_states) != {currency}:
        raise ValueError(f"{context} requires one domestic rate state and no FX factors")
    return currency


def price_swap_paths(specs: Sequence[CashflowSpec], paths: ScenarioPaths,
                     curves: Mapping[str, ContinuousCurveView], params: LGMParams,
                     *, observed_fixings: Mapping[FixingKey, float | Sequence[float]] | None = None,
                     rate_projection_convention: str | None = None) -> SwapPathValues:
    """Price one single-currency fixed/float trade on its scenario paths.

    The base and measure currency come from ``ScenarioIdentity``. Supported
    floating index labels and their currency match are resolved through the
    shared convention registry. A fixing key is
    ``(trade_id, leg_no, cashflow_no)``; supplied values are raw index rates
    before spread. Historical fixings are required for active coupons whose
    fixing date is on or before as-of. Future fixings are projected from
    conditional bonds, then frozen on the fixing date. Delayed payments and
    index/payment accrual mismatches are rejected. Active future accrual,
    fixing and payment dates must be on the grid. At payment, the signed amount
    is recorded separately and removed from the ex-dividend value. Floating
    forwards use the explicit contractual-accrual-period convention.
    The optional convention is required when floating coupons are present.
    """
    currency = _scenario_currency(paths, "swap path valuation")
    if set(curves) != {currency}:
        raise ValueError(f"swap path valuation requires one explicit {currency} curve")
    curve = curves[currency]
    if (set(paths.curve_fingerprints) != {currency}
            or set(paths.model_fingerprints) != {currency}):
        raise ValueError(
            f"swap path valuation requires one {currency} path model and discount curve"
        )
    if curve.reference_date != paths.identity.clock_reference_date or curve.day_counter != paths.identity.day_counter:
        raise ValueError("curve clock/reference date must match scenario identity")
    if paths.model_fingerprints.get(currency) != parameter_fingerprint(params):
        raise ValueError("model parameters differ from those used to generate scenario paths")
    expected_model = model_spec_fingerprint(
        MultiCcyLgmParams({currency: params}, {}, ((1.0,),)))
    if paths.model_spec_fingerprint != expected_model:
        raise ValueError("scenario model specification differs from the single-currency LGM model")
    if paths.curve_fingerprints.get(currency) != curve_fingerprint(
            curve, paths.grid.calendar_dates, paths.grid.model_times):
        raise ValueError("curve provenance or values differ from those used to generate scenario paths")
    if not hasattr(curve, "time_from_date"):
        raise ValueError("path valuation requires an explicit curve date-to-model-time mapping")
    for value_date, model_time in zip(paths.grid.calendar_dates, paths.grid.model_times):
        mapped = float(curve.time_from_date(value_date))
        if not isfinite(mapped) or abs(mapped - model_time) > 1e-12:
            raise ValueError("curve date-to-time mapping differs from the scenario model-time grid")

    asof = paths.identity.clock_reference_date
    specifications = tuple(specs)
    rows = _check_specifications(specifications, asof, currency)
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
    paid_detail: dict[FixingKey, tuple[float, ...]] = {}

    for di, value_date in enumerate(grid):
        t = paths.grid.model_times[di]
        x = paths.rate_states[currency][di]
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
                        raise ValueError("future index fixing must precede its accrual period")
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
                paid_detail[_fixing_key(row)] = tuple(float(x) for x in amount)
                continue
            pay_time = paths.grid.model_times[date_index[row.pay_date]]
            bond = model.conditional_bond(t, pay_time, x, curve)
            values[di] += amount * bond

    values.setflags(write=False)
    paid.setflags(write=False)
    return SwapPathValues(grid, values, paid, paths.identity, trade_id,
                          rate_projection_convention, index_period_mismatches,
                          tuple(paid_detail.items()))


def to_trade_mark_cube(result: SwapPathValues, trade_id: str,
                       currency: str | None = None) -> TradeMarkCube:
    """Adapt this trade's ``[date,path]`` marks to raw exposure-cube order."""
    if trade_id != result.trade_id:
        raise ValueError("mark trade_id must match the priced swap path result")
    mark_currency = result.identity.base_currency if currency is None else currency.upper()
    if mark_currency != result.identity.base_currency:
        raise ValueError("path marks must be in scenario base currency")
    return TradeMarkCube((trade_id,), result.dates, (tuple(map(tuple, result.values.T)),),
                         mark_currency, result.identity.day_counter,
                         result.identity.path_ids, result.identity)


def price_named_index_swap_paths(
    specs: Sequence[CashflowSpec], paths: ScenarioPaths,
    discount_curve: ContinuousCurveView | ModelClockCurveView,
    projection_curve: ContinuousCurveView | ModelClockCurveView,
    params: LGMParams, *,
    observed_fixings: Mapping[FixingKey, float | Sequence[float]] | None = None,
    index_overrides: Mapping[str, IndexOverrideSpec] | None = None,
) -> SwapPathValues:
    """Value supported named-index coupons with a dated projection basis.

    The projection pseudo discount fixes the t0 index forwards, but is never
    used as a tradable conditional bond. For an unfixed coupon, the domestic
    payment-bond measure gives an exact Gaussian ratio adjustment
    exp((H(M)-H(V))*(H(M)-H(P))*(zeta(F)-zeta(t))).
    Eligible index names, currencies and tenors come from the shared index
    convention registry and must match the single-currency scenario identity.
    """
    from ingot.conventions.daycounts import year_fraction
    from ingot.conventions.indices import resolve_index, resolve_index_dates
    from .types import NAMED_INDEX_FORWARD

    currency = _scenario_currency(paths, "named-index valuation")
    if (set(paths.curve_fingerprints) != {currency}
            or set(paths.model_fingerprints) != {currency}):
        raise ValueError(
            f"named-index valuation requires one domestic {currency} LGM path set"
        )
    if (discount_curve.reference_date != paths.identity.clock_reference_date
            or projection_curve.reference_date != paths.identity.clock_reference_date
            or discount_curve.day_counter != paths.identity.day_counter
            or projection_curve.day_counter != paths.identity.day_counter):
        raise ValueError("discount and projection model clocks must match scenario identity")
    if (paths.model_fingerprints[currency] != parameter_fingerprint(params)
            or paths.model_spec_fingerprint != model_spec_fingerprint(
                MultiCcyLgmParams({currency: params}, {}, ((1.0,),)))):
        raise ValueError("LGM parameters differ from simulated paths")
    grid = paths.grid.calendar_dates
    times = paths.grid.model_times
    if paths.curve_fingerprints[currency] != curve_fingerprint(discount_curve, grid, times):
        raise ValueError("discount curve differs from the simulated path source")
    for curve in (discount_curve, projection_curve):
        if any(abs(curve.time_from_date(day) - t) > 1e-12
               for day, t in zip(grid, times)):
            raise ValueError("dated curve mapping differs from scenario model times")
    projection_identity = curve_fingerprint(
        projection_curve, (grid[0],), (0.0,))
    asof = grid[0]
    rows = tuple(row for row in specs if row.pay_date > asof)
    if not rows or len({row.trade_id for row in rows}) != 1:
        raise ValueError("named-index path valuation requires one active trade")
    if len({_fixing_key(row) for row in rows}) != len(rows):
        raise ValueError("named-index coupon IDs must be unique")
    for row in rows:
        if row.currency != currency or row.pay_date < row.accrual_end:
            raise ValueError(
                f"named-index payment currency must match scenario currency {currency} "
                "and follow coupon accrual"
            )
        if row.index is None:
            continue
        if row.fixing_date is None:
            raise ValueError("named-index floating coupon requires its fixing date")
        try:
            base_convention = resolve_index(row.index)
            override = (index_overrides or {}).get(base_convention.name)
            convention = resolve_index(row.index, override=override)
        except ValueError as exc:
            raise ValueError(f"unsupported named index {row.index!r}") from exc
        if convention.currency != currency:
            raise ValueError(
                f"named index {row.index} currency must match scenario currency {currency}"
            )
        try:
            named = resolve_index_dates(
                row.index, row.fixing_date, tenor=convention.tenor,
                override=override)
        except ValueError as exc:
            raise ValueError(
                f"named index {row.index} has invalid fixing-date conventions"
            ) from exc
        if (row.index_value_date != named.value_date
                or row.index_maturity_date != named.maturity_date
                or row.index_accrual is None
                or abs(row.index_accrual - named.index_accrual) > 1e-12
                or row.index_day_count != named.convention.day_count
                or row.coupon_day_count is None
                or abs(row.accrual - year_fraction(row.coupon_day_count,
                                                   row.accrual_start, row.accrual_end)) > 1e-12):
            raise ValueError("named-index or coupon dates and accrual differ from source conventions")
    required = {asof}
    for row in rows:
        required.update(day for day in (row.fixing_date, row.accrual_start,
                                         row.accrual_end, row.pay_date)
                        if day is not None and day >= asof)
    if not required.issubset(grid):
        raise ValueError("scenario grid omits a fixing, accrual or payment event")
    npath = len(paths.identity.path_ids)
    floating = {_fixing_key(row): row for row in rows if row.index is not None}
    raw_fixings: dict[FixingKey, np.ndarray] = {}
    for key, value in dict(observed_fixings or {}).items():
        if key not in floating or floating[key].fixing_date > asof:
            raise ValueError("observed index fixing must identify an active past or today coupon")
        raw_fixings[key] = _raw_fixing(value, npath, key)
    if any(row.fixing_date <= asof and key not in raw_fixings
           for key, row in floating.items()):
        raise ValueError("missing historical named-index fixing")
    model = LGM1F(params)
    date_index = {day: i for i, day in enumerate(grid)}
    values = np.zeros((len(grid), npath))
    paid = np.zeros_like(values)
    paid_detail: dict[FixingKey, tuple[float, ...]] = {}
    for di, day in enumerate(grid):
        t, x = times[di], paths.rate_states[currency][di]
        for row in rows:
            if row.pay_date < day:
                continue
            sign = -1.0 if row.payer else 1.0
            if row.fixed_rate is not None:
                rate = np.full(npath, row.fixed_rate)
            else:
                key = _fixing_key(row)
                if row.fixing_date <= day and key in raw_fixings:
                    index_rate = raw_fixings[key]
                elif row.fixing_date < day:
                    raise ValueError(f"missing locked named-index fixing {key}")
                else:
                    v = discount_curve.time_from_date(row.index_value_date)
                    m = discount_curve.time_from_date(row.index_maturity_date)
                    f = discount_curve.time_from_date(row.fixing_date)
                    p = discount_curve.time_from_date(row.pay_date)
                    if not t <= f <= v < m or p < t:
                        raise ValueError("named-index fixing, value, maturity or payment order is invalid")
                    basis = ((projection_curve.discount_date(row.index_value_date)
                              / projection_curve.discount_date(row.index_maturity_date))
                             / (discount_curve.discount_date(row.index_value_date)
                                / discount_curve.discount_date(row.index_maturity_date)))
                    ratio = (model.conditional_bond(t, v, x, discount_curve)
                             / model.conditional_bond(t, m, x, discount_curve))
                    variance = model.zeta(f) - model.zeta(t)
                    adjustment = (1.0 if row.fixing_date == day else
                                  np.exp((model.H(m) - model.H(v))
                                         * (model.H(m) - model.H(p)) * variance))
                    index_rate = (basis * ratio * adjustment - 1.0) / row.index_accrual
                    if row.fixing_date == day:
                        raw_fixings[key] = np.array(index_rate, copy=True)
                rate = index_rate + row.spread
            amount = sign * row.notional * row.accrual * rate
            if not np.isfinite(amount).all():
                raise ValueError("named-index coupon amount must be finite")
            if row.pay_date == day:
                paid[di] += amount
                paid_detail[_fixing_key(row)] = tuple(float(value) for value in amount)
            else:
                pay_time = times[date_index[row.pay_date]]
                values[di] += amount * model.conditional_bond(t, pay_time, x, discount_curve)
    mismatches = tuple((_fixing_key(row), row.accrual_end, row.index_maturity_date)
                       for row in rows if row.index is not None
                       and row.accrual_end != row.index_maturity_date)
    return SwapPathValues(grid, values, paid, paths.identity, rows[0].trade_id,
                          NAMED_INDEX_FORWARD, mismatches, tuple(paid_detail.items()),
                          projection_identity)
