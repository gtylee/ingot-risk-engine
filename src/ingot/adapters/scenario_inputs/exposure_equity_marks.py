"""Price the source-selected equity partition on the common native LGM grid."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.domain.equity_forward import EquityForwardContract
from ingot.exposure.array_storage import Float64Array
from ingot.scenario_pricing.lgm_equity_paths import (
    EquityLgmPathMarket, EquityLgmPremium, PathDiscount,
    price_lgm_equity_forward, price_lgm_equity_option,
)
from ingot.scenario_pricing.lgm_market import LgmCurveBinding
from ingot.scenario_pricing.lgm_moving_curve import MovingLgmCurveGrid


_DISCOUNT_CACHE_MAX_ENTRIES = 192
_DISCOUNT_CACHE_PATH_BYTES = 2 * 1024**2


def _reuse_path_discount(discount: PathDiscount, *, path_count: int) -> PathDiscount:
    # Forecast and payment each have their own 1 MiB path payload allowance.
    # No storage if even a single path vector would exceed that allowance.
    capacity = min(_DISCOUNT_CACHE_MAX_ENTRIES,
                   _DISCOUNT_CACHE_PATH_BYTES // (2 * np.dtype(np.float64).itemsize * path_count))
    if capacity == 0:
        return discount

    @lru_cache(maxsize=capacity)
    def evaluate(day, end):
        value = discount(day, end)
        return (Float64Array.from_values(value, (path_count,), name="equity path discount")
                if isinstance(value, np.ndarray) else value)

    def cached(day, end):
        value = evaluate(day, end)
        # Do not let a caller mutate the cached array or its shape/dtype.
        return value.array if isinstance(value, Float64Array) else value

    return cached


@dataclass(frozen=True, slots=True)
class EquityScenarioMarks:
    marks: ExposureLinearPortfolioMarks
    moving_curves: MovingLgmCurveGrid
    market: EquityLgmPathMarket
    forecast: object


def price_exposure_equity_marks(run, equity, forecast, dividend):
    simulation = run.calibrated_run
    paths = simulation.generated_paths.scenarios
    market = simulation.pricing_market
    calendar = paths.grid.calendar_dates
    times = paths.grid.model_times
    rows = {day: row for row, day in enumerate(calendar)}
    currency, name = equity.source.currency, equity.source.name
    asof = calendar[0]
    forecast_binding = LgmCurveBinding(currency, forecast.source_reference, forecast)
    moving = MovingLgmCurveGrid(
        paths, market.spec, market.discount_curves, {forecast.source_reference: forecast_binding},
        market.conditional_discount_curves, {}, market.conditional_curve_grid,
    )

    def forecast_discount(day, end):
        if day == asof:
            return forecast.discount_at_date(end)
        row = rows[day]
        return moving.discount(currency, row, times[row], day, end, curve=forecast)

    def dividend_discount(day, end):
        return dividend.discount_at_date(end) / dividend.discount_at_date(day)

    def payment_discount(day, end):
        return market.conditional_bond(currency, day, end)

    # This is one resolved source, currency and path grid. Each role owns an
    # independent cache keyed by (valuation date, end date); premium payments
    # can use the payment role but never the equity forecast role.
    if len(equity.source.trades) > 1:
        count = len(paths.path_ids)
        forecast_discount = _reuse_path_discount(forecast_discount, path_count=count)
        dividend_discount = lru_cache(maxsize=_DISCOUNT_CACHE_MAX_ENTRIES)(dividend_discount)
        payment_discount = _reuse_path_discount(payment_discount, path_count=count)

    binding = EquityLgmPathMarket(
        market=market, underlying_id=name, currency=currency,
        equity_spot=np.exp(dict(simulation.generated_paths.equity_log_spots)[name]),
        forecast_discount=forecast_discount, dividend_discount=dividend_discount,
        payment_discount=payment_discount, volatility=equity.vol,
    )
    values, maturities = {}, {}
    for trade in equity.source.trades:
        contract = trade.contract
        if isinstance(contract, EquityForwardContract):
            marks = price_lgm_equity_forward(contract, binding)
        else:
            premium = (None if trade.premium_date is None else EquityLgmPremium(
                currency=currency, pay_date=trade.premium_date, amount=trade.premium))
            marks = price_lgm_equity_option(contract, binding, premium=premium)
        values[contract.trade_id] = marks
        maturities[contract.trade_id] = trade.maturity
    return EquityScenarioMarks(ExposureLinearPortfolioMarks(
        values, maturities, calendar, paths.identity, paths.model_spec_fingerprint),
        moving, binding, forecast)
