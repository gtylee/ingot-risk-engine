"""Price the source-selected equity partition on the common native LGM grid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.domain.equity_forward import EquityForwardContract
from ingot.scenario_pricing.lgm_equity_paths import (
    EquityLgmPathMarket, EquityLgmPremium, price_lgm_equity_forward, price_lgm_equity_option,
)
from ingot.scenario_pricing.lgm_market import LgmCurveBinding
from ingot.scenario_pricing.lgm_moving_curve import MovingLgmCurveGrid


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
