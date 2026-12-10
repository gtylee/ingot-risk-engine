"""ORE StickyDate LGM marks for source-bound term swaps."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.scenario_pricing.lgm_conditional_bonds import price_conditional_bond
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, LgmSwapPathMarks, _iter_term_path_contributions,
)


@dataclass(frozen=True, slots=True)
class StickyDateLgmSwapPathMarks(LgmSwapPathMarks):
    """Swap marks with source-resolved StickyDate pair provenance."""

    valuation_to_close_out: tuple[tuple, ...]

    def __post_init__(self):
        super(StickyDateLgmSwapPathMarks, self).__post_init__()
        pairs = tuple(self.valuation_to_close_out)
        if not pairs or any(value not in self.dates or close not in self.dates or value >= close
                            for value, close in pairs):
            raise ValueError("StickyDate marks require exact valuation/closeout provenance")
        object.__setattr__(self, "valuation_to_close_out", pairs)

    @property
    def mpor_mode(self):
        return "StickyDate"


def price_lgm_swap_path_marks_sticky_date(bindings: LgmSwapPathBindings,
                                           closeout_grid) -> LgmSwapPathMarks:
    """Price at default time on the paired closeout scenario state.

    ORE keeps the evaluation date and fixings at default, fetches the paired
    closeout scenario, then revalues. This uses default-date curve time and
    fixings with the closeout row's LGM factors and FX quotes.
    """
    if not isinstance(bindings, LgmSwapPathBindings):
        raise TypeError("StickyDate swap marks require LGM swap path bindings")
    bindings.require_term_only()
    if getattr(closeout_grid, "mode", None) != "StickyDate":
        raise ValueError("StickyDate marks require the source StickyDate closeout grid")
    market = bindings.market
    dates = market.paths.grid.calendar_dates
    pairs = tuple(getattr(closeout_grid, "valuation_to_close_out", ()))
    if not pairs or any(value not in dates or close not in dates for value, close in pairs):
        raise ValueError("StickyDate pairs must lie on the exact generated scenario grid")
    trades = dict.fromkeys(flow.trade_id for flow in bindings.cashflows)
    results = {trade: np.zeros((len(dates), len(market.paths.path_ids)), dtype=float)
               for trade in trades}
    date_index = {day: row for row, day in enumerate(dates)}

    class ScenarioAtCloseout:
        def __init__(self, scenario_date):
            self.scenario_date = scenario_date

        def __getattr__(self, name):
            return getattr(market, name)

        def forward_rate(self, index, valuation_date, value_date, maturity_date, accrual):
            binding = market.projection_curves[index]
            curve = (market.conditional_projection_curves or {}).get(index, binding.curve)
            start = price_conditional_bond(market, binding.currency, valuation_date,
                value_date, curve=curve, scenario_date=self.scenario_date)
            end = price_conditional_bond(market, binding.currency, valuation_date,
                maturity_date, curve=curve, scenario_date=self.scenario_date)
            return simple_forward_from_discounts(start, end, accrual)

        def cashflow_mark(self, currency, amount, valuation_date, payment_date):
            if payment_date <= valuation_date:
                return np.zeros(len(market.paths.path_ids), dtype=float)
            discount = price_conditional_bond(market, currency, valuation_date,
                payment_date, scenario_date=self.scenario_date)
            local = np.asarray(amount, dtype=float)
            if local.ndim == 0:
                local = np.full(len(market.paths.path_ids), float(local))
            value = local * discount
            if currency.upper() != market.measure_currency:
                value = value * market._fx_spot(currency, market.measure_currency,
                                                self.scenario_date)
            return value

    with market.reuse_bonds_by_row():
        for valuation_date, closeout_date in pairs:
            default_row, closeout_row = date_index[valuation_date], date_index[closeout_date]
            view = ScenarioAtCloseout(closeout_date)
            rows = _iter_term_path_contributions(
                bindings.cashflows, dates, view, bindings.observed_fixings,
                bindings.index_periods, bindings.index_backfills,
                bindings.asof_fixing_treatment, backfill_market=market)
            for flow, row, amount in rows:
                if row == default_row:
                    results[flow.trade_id][closeout_row] += amount
    return StickyDateLgmSwapPathMarks(dates, market.paths.identity, results,
        market.paths.model_spec_fingerprint, pairs)


__all__ = ["StickyDateLgmSwapPathMarks", "price_lgm_swap_path_marks_sticky_date"]
