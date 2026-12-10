"""ORE StickyDate LGM marks for source-bound term swaps."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.scenario_pricing.lgm_conditional_bonds import price_conditional_bond
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, LgmSwapPathMarks, _iter_term_path_contributions,
)
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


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


class LgmStickyDateScenarioView:
    """Default-date valuation coordinates on one closeout scenario state."""

    _sticky_date_scenario_view = True

    def __init__(self, market: LgmScenarioMarket, scenario_date: date):
        if (not isinstance(market, LgmScenarioMarket)
                or scenario_date not in market.paths.grid.calendar_dates):
            raise ValueError("StickyDate view requires an exact closeout scenario row")
        self.source_market = market
        self.paths = market.paths
        self.measure_currency = market.measure_currency
        self.scenario_date = scenario_date

    def __getattr__(self,name):
        return getattr(self.source_market,name)

    def conditional_bond(self, currency, valuation_date, maturity_date, *, curve=None):
        return price_conditional_bond(self.source_market, currency, valuation_date,
            maturity_date, curve=curve, scenario_date=self.scenario_date)

    def forward_rate(self, index, valuation_date, value_date, maturity_date, accrual):
        binding = self.source_market.projection_curves.get(index)
        if binding is None or value_date < valuation_date or accrual <= 0:
            raise ValueError("StickyDate projection requires a selected future index period")
        curve = (self.source_market.conditional_projection_curves or {}).get(index,binding.curve)
        start = self.conditional_bond(binding.currency,valuation_date,value_date,curve=curve)
        end = self.conditional_bond(binding.currency,valuation_date,maturity_date,curve=curve)
        return simple_forward_from_discounts(start,end,accrual)

    def fx_spot(self, base_currency, quote_currency, value_date):
        base, quote = base_currency.upper(), quote_currency.upper()
        if base == quote:
            raise ValueError("FX spot requires distinct currencies")
        try:
            return self.source_market._fx_spot(base,quote,self.scenario_date)
        except ValueError:
            measure=self.measure_currency
            if measure in {base,quote}:
                raise
            return (self.source_market._fx_spot(base,measure,self.scenario_date)
                    / self.source_market._fx_spot(quote,measure,self.scenario_date))

    def fx_forward(self, base_currency, quote_currency, valuation_date, maturity_date):
        base, quote = base_currency.upper(), quote_currency.upper()
        spot = self.fx_spot(base,quote,valuation_date)
        return (spot * self.conditional_bond(base,valuation_date,maturity_date)
                / self.conditional_bond(quote,valuation_date,maturity_date))

    def fx_index_forward(self, base_currency, quote_currency, valuation_date,
                         spot_value_date, fixing_value_date):
        if spot_value_date < valuation_date or fixing_value_date < spot_value_date:
            raise ValueError("FX-index value dates must be ordered after valuation")
        base, quote = base_currency.upper(), quote_currency.upper()
        spot = self.fx_spot(base,quote,valuation_date)
        return (spot * self.conditional_bond(base,valuation_date,fixing_value_date)
            / self.conditional_bond(base,valuation_date,spot_value_date)
            * self.conditional_bond(quote,valuation_date,spot_value_date)
            / self.conditional_bond(quote,valuation_date,fixing_value_date))

    def cashflow_mark(self, currency, amount, valuation_date, payment_date):
        if payment_date <= valuation_date:
            return np.zeros(len(self.paths.path_ids),dtype=float)
        discount=self.conditional_bond(currency,valuation_date,payment_date)
        local=np.asarray(amount,dtype=float)
        if local.ndim==0:
            local=np.full(len(self.paths.path_ids),float(local))
        result=local*discount
        if currency.upper()!=self.measure_currency:
            result=result*self.fx_spot(currency,self.measure_currency,valuation_date)
        return result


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

    with market.reuse_bonds_by_row():
        for valuation_date, closeout_date in pairs:
            default_row, closeout_row = date_index[valuation_date], date_index[closeout_date]
            view = LgmStickyDateScenarioView(market, closeout_date)
            rows = _iter_term_path_contributions(
                bindings.cashflows, dates, view, bindings.observed_fixings,
                bindings.index_periods, bindings.index_backfills,
                bindings.asof_fixing_treatment, backfill_market=market,
                valuation_row=default_row)
            for flow, row, amount in rows:
                if row == default_row:
                    results[flow.trade_id][closeout_row] += amount
    return StickyDateLgmSwapPathMarks(dates, market.paths.identity, results,
        market.paths.model_spec_fingerprint, pairs)


__all__ = ["LgmStickyDateScenarioView", "StickyDateLgmSwapPathMarks",
           "price_lgm_swap_path_marks_sticky_date"]
