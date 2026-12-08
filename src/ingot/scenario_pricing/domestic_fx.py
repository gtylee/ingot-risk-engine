"""Deliverable FX forward values on stochastic domestic-measure paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market.fx import physical_fx_forward_notional
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.lgm import DiscountCurve, LGM1F, LGMParams, parameter_fingerprint


@dataclass(frozen=True, slots=True)
class DomesticFXForwardValues:
    dates: tuple[date, ...]
    marks: np.ndarray
    paid_cashflows: np.ndarray
    deflated_marks: np.ndarray
    deflated_cashflows: np.ndarray
    trade_id: str
    settlement_date: date
    identity: ScenarioIdentity

    def __post_init__(self):
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or not self.trade_id or self.settlement_date not in dates):
            raise ValueError("domestic FX values require an identity, trade, and settlement grid date")
        shape = (len(self.dates), len(self.identity.path_ids))
        for name in ("marks", "paid_cashflows", "deflated_marks", "deflated_cashflows"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite [date,path] array")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "dates", dates)


def price_domestic_fx_forward(trade: FXForward, evaluated: EvaluatedFXForward,
                              paths: DomesticGaussianPaths,
                              models: Mapping[str, LGMParams],
                              curves: Mapping[str, DiscountCurve]) -> DomesticFXForwardValues:
    """Value signed legs at their resolved shared settlement, ex-dividend on payment."""
    if not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward):
        raise TypeError("contractual and evaluated FX forward inputs are required")
    domestic, foreign = paths.domestic_currency, paths.foreign_currency
    currencies = {domestic, foreign}
    if (paths.identity.base_currency != domestic
            or paths.identity.measure_currency != domestic
            or trade.trade_id != evaluated.trade_id or evaluated.maturity is None
            or {trade.bought_currency, trade.sold_currency} != currencies
            or set(models) != currencies or set(curves) != currencies):
        raise ValueError("FX contract, models, and curves must identify the path currency pair")
    dates = paths.grid.calendar_dates
    settlement = evaluated.maturity
    if settlement <= dates[0] or settlement < trade.maturity or settlement not in dates:
        raise ValueError("resolved settlement must be after as-of and on the grid")
    index = dates.index(settlement)
    maturity = paths.grid.model_times[index]
    for position, currency in enumerate((domestic, foreign)):
        if (parameter_fingerprint(models[currency]) != paths.model_fingerprints[position]
                or curve_fingerprint(curves[currency], dates, paths.grid.model_times)
                   != paths.curve_fingerprints[position]
                or not hasattr(curves[currency], "time_from_date")):
            raise ValueError("source model or curve differs from simulated paths")
        evaluated_df = (evaluated.bought_discount_factor if trade.bought_currency == currency
                        else evaluated.sold_discount_factor)
        if not np.isclose(evaluated_df, curves[currency].discount(maturity), rtol=1e-12, atol=0):
            raise ValueError("evaluated discount differs from source curve")
    spot0 = float(np.exp(paths.log_fx_spot[0, 0]))
    traded_spot = evaluated.traded_fx_spot
    domestic_per_foreign = traded_spot if foreign == trade.bought_currency else 1.0 / traded_spot
    if not np.isclose(domestic_per_foreign, spot0, rtol=1e-12, atol=0):
        raise ValueError("evaluated FX spot differs from path orientation")
    expected_notional = physical_fx_forward_notional(
        trade.bought_currency, trade.bought_amount, trade.sold_currency, trade.sold_amount,
        evaluated.traded_fx_spot * evaluated.bought_discount_factor / evaluated.sold_discount_factor,
    )
    if (evaluated.npv_currency != trade.sold_currency
            or (evaluated.notional, evaluated.notional_currency) != expected_notional):
        raise ValueError("evaluated FX contract metadata differs from contractual legs")

    def signed_amount(currency):
        return ((trade.bought_amount if trade.bought_currency == currency else 0.)
                - (trade.sold_amount if trade.sold_currency == currency else 0.))
    ad, af = signed_amount(domestic), signed_amount(foreign)
    shape = paths.log_fx_spot.shape
    marks, cashflows = np.zeros(shape), np.zeros(shape)
    dmodel, fmodel = LGM1F(models[domestic]), LGM1F(models[foreign])
    for row, time in enumerate(paths.grid.model_times[:index]):
        pd = dmodel.conditional_bond(time, maturity, paths.rate_domestic[row], curves[domestic])
        pf = fmodel.conditional_bond(time, maturity, paths.rate_foreign[row], curves[foreign])
        marks[row] = ad*pd + af*np.exp(paths.log_fx_spot[row])*pf
    cashflows[index] = ad + af*np.exp(paths.log_fx_spot[index])
    deflator = paths.domestic_deflator
    return DomesticFXForwardValues(dates, marks, cashflows, marks*deflator,
                                    cashflows*deflator, trade.trade_id, settlement, paths.identity)
