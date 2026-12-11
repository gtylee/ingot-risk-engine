"""Deliverable FX forward marks under a deterministic-rate domestic measure."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market.fx import physical_fx_forward_notional
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation import DiscountCurve, ScenarioPaths


@dataclass(frozen=True, slots=True)
class FXForwardPathValues:
    """Domestic marks and signed settlement legs in [date, path] order."""

    dates: tuple[date, ...]
    values: np.ndarray
    paid_cashflows: np.ndarray
    bought_leg_cashflows: np.ndarray
    sold_leg_cashflows: np.ndarray
    identity: ScenarioIdentity
    trade_id: str
    settlement_date: date
    domestic_currency: str
    foreign_currency: str

    def __post_init__(self):
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or self.settlement_date not in dates or not self.trade_id):
            raise ValueError("FX path result requires a trade and exact settlement grid date")
        domestic, foreign = self.domestic_currency.upper(), self.foreign_currency.upper()
        if (not domestic or not foreign or domestic == foreign
                or domestic != self.identity.base_currency
                or domestic != self.identity.measure_currency):
            raise ValueError("FX marks must use the scenario's distinct domestic and foreign currencies")
        object.__setattr__(self, "domestic_currency", domestic)
        object.__setattr__(self, "foreign_currency", foreign)
        shape = (len(dates), len(self.identity.path_ids))
        for name in ("values", "paid_cashflows", "bought_leg_cashflows", "sold_leg_cashflows"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a finite [date, path] array")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if not np.array_equal(self.paid_cashflows,
                              self.bought_leg_cashflows + self.sold_leg_cashflows):
            raise ValueError("paid FX cashflows must equal the signed settlement legs")
        object.__setattr__(self, "dates", dates)


def path_fx_rate(paths: ScenarioPaths, from_currency: str, to_currency: str) -> np.ndarray:
    """Return units of to_currency per from_currency, in [date,path] order."""
    source, target = from_currency.upper(), to_currency.upper()
    if len(paths.fx_spots) != 1:
        raise ValueError("FX conversion requires exactly one oriented spot pair")
    pair, spot = next(iter(paths.fx_spots.items()))
    foreign, domestic = pair.split("/")
    if source == target and source in {foreign, domestic}:
        result = np.ones_like(spot)
    elif (source, target) == (foreign, domestic):
        result = np.array(spot, copy=True)
    elif (source, target) == (domestic, foreign):
        result = 1.0 / spot
    else:
        raise ValueError("requested FX conversion is outside the scenario pair")
    result.setflags(write=False)
    return result


def price_fx_forward_paths(trade: FXForward, evaluated: EvaluatedFXForward,
                           paths: ScenarioPaths,
                           curves: Mapping[str, DiscountCurve]) -> FXForwardPathValues:
    """Price both signed legs at their shared compiled settlement date.

    The evaluated contract supplies the lifecycle-adjusted settlement date and
    its t0 market factors. Its traded cross identifies domestic per foreign
    spot independently of any third-currency reporting conversions. Payment-date marks are
    ex-dividend under the domestic quote-currency measure.
    """
    if not isinstance(trade, FXForward) or not isinstance(evaluated, EvaluatedFXForward):
        raise TypeError("FX path pricing requires contractual and evaluated FX forward inputs")
    if trade.trade_id != evaluated.trade_id or evaluated.maturity is None:
        raise ValueError("FX contract and evaluated settlement must identify the same trade")
    domestic = paths.identity.measure_currency
    currencies = {trade.bought_currency, trade.sold_currency}
    if (paths.measure != "QUOTE_CURRENCY" or paths.base_currency != domestic
            or domestic not in currencies or len(currencies) != 2):
        raise ValueError("FX path pricing requires the domestic quote-currency measure")
    foreign = next(iter(currencies - {domestic}))
    pair = f"{foreign}/{domestic}"
    if (set(paths.fx_spots) != {pair} or set(paths.rate_states) != currencies
            or set(paths.numeraires) != currencies or set(curves) != currencies
            or set(paths.curve_fingerprints) != currencies):
        raise ValueError("FX paths and curves must contain exactly the oriented currency pair")
    if any(not hasattr(curves[currency], "time_from_date") for currency in currencies):
        raise ValueError("FX path pricing requires explicit curve date-to-model-time mappings")
    if any(np.any(paths.rate_states[currency] != 0.0) for currency in currencies):
        raise ValueError("FX forward path pricing requires deterministic rate factors")
    if any(paths.curve_fingerprints[currency] != curve_fingerprint(
            curves[currency], paths.grid.calendar_dates, paths.grid.model_times)
            for currency in currencies):
        raise ValueError("FX curve provenance or values differ from simulated paths")
    dates = paths.grid.calendar_dates
    settlement = evaluated.maturity
    if settlement <= dates[0] or settlement < trade.maturity or settlement not in dates:
        raise ValueError("FX settlement must be after as-of and on the exact scenario grid")
    if trade.settlement == "Cash":
        if (trade.payment_date != settlement or trade.fixing_date not in dates
                or trade.fixing_date < dates[0] or trade.fixing_date > settlement):
            raise ValueError("cash FX fixing and payment dates must be present on the scenario grid")
    elif (trade.fixing_date is not None
          or (trade.payment_date is not None and trade.payment_date != settlement)):
        raise ValueError("physical FX payment date differs from evaluated settlement")
    maturity_index = dates.index(settlement)
    maturity_time = paths.grid.model_times[maturity_index]
    spot = paths.fx_spots[pair]
    if not np.allclose(spot[0], spot[0, 0], rtol=1e-12, atol=0):
        raise ValueError("FX paths must begin at one common observed spot")
    initial_spot = float(spot[0, 0])
    traded_spot = evaluated.traded_fx_spot
    domestic_per_foreign = traded_spot if foreign == trade.bought_currency else 1.0 / traded_spot
    if not np.isclose(domestic_per_foreign, initial_spot,
                      rtol=1e-12, atol=0):
        raise ValueError("evaluated FX cross rate differs from scenario spot orientation")
    for currency, discount in ((trade.bought_currency, evaluated.bought_discount_factor),
                               (trade.sold_currency, evaluated.sold_discount_factor)):
        if not np.isclose(discount, curves[currency].discount(maturity_time),
                          rtol=1e-12, atol=0):
            raise ValueError("evaluated FX discount factor differs from scenario curve")

    expected_notional = (
        (trade.sold_amount if trade.settlement_currency == trade.sold_currency else trade.bought_amount,
         trade.settlement_currency)
        if trade.settlement == "Cash" else
        physical_fx_forward_notional(
            trade.bought_currency, trade.bought_amount, trade.sold_currency, trade.sold_amount,
            evaluated.traded_fx_spot * evaluated.bought_discount_factor / evaluated.sold_discount_factor,
        )
    )
    expected_npv_currency = trade.settlement_currency if trade.settlement == "Cash" else trade.sold_currency
    if (evaluated.npv_currency != expected_npv_currency
            or (evaluated.notional, evaluated.notional_currency) != expected_notional):
        raise ValueError("evaluated FX contract metadata differs from contractual legs")

    shape = spot.shape
    values = np.zeros(shape)
    paid = np.zeros(shape)
    bought = np.zeros(shape)
    sold = np.zeros(shape)
    if trade.settlement == "Cash":
        fixing_index = dates.index(trade.fixing_date)
        fixing_time = paths.grid.model_times[fixing_index]
        payment_currency = trade.settlement_currency
        payment_time = paths.grid.model_times[maturity_index]
        payment_to_domestic = path_fx_rate(paths, payment_currency, domestic)
        bought_to_sold = path_fx_rate(paths, trade.bought_currency, trade.sold_currency)
        fixed_rate = bought_to_sold[fixing_index]
        fixed_payout = (trade.bought_amount - trade.sold_amount / fixed_rate
                        if payment_currency == trade.bought_currency
                        else trade.bought_amount * fixed_rate - trade.sold_amount)
        for i, (value_date, time) in enumerate(zip(dates, paths.grid.model_times)):
            if value_date >= settlement:
                continue
            pay_discount = curves[payment_currency].discount(payment_time) / curves[payment_currency].discount(time)
            if value_date < trade.fixing_date:
                forward = (bought_to_sold[i]
                           * curves[trade.bought_currency].discount(fixing_time)
                           / curves[trade.bought_currency].discount(time)
                           / (curves[trade.sold_currency].discount(fixing_time)
                              / curves[trade.sold_currency].discount(time)))
                expected_payout = (trade.bought_amount - trade.sold_amount / forward
                                   if payment_currency == trade.bought_currency
                                   else trade.bought_amount * forward - trade.sold_amount)
                values[i] = expected_payout * pay_discount * payment_to_domestic[i]
            else:
                values[i] = fixed_payout * pay_discount * payment_to_domestic[i]
        if payment_currency == trade.bought_currency:
            bought[maturity_index] = trade.bought_amount * payment_to_domestic[maturity_index]
            sold[maturity_index] = (-trade.sold_amount / fixed_rate
                                    * payment_to_domestic[maturity_index])
        else:
            bought[maturity_index] = (trade.bought_amount * fixed_rate
                                      * payment_to_domestic[maturity_index])
            sold[maturity_index] = -trade.sold_amount * payment_to_domestic[maturity_index]
        paid[maturity_index] = bought[maturity_index] + sold[maturity_index]
        return FXForwardPathValues(dates, values, paid, bought, sold, paths.identity,
                                   trade.trade_id, settlement, domestic, foreign)

    for i, (value_date, time) in enumerate(zip(dates, paths.grid.model_times)):
        if value_date > settlement:
            continue
        foreign_to_domestic = spot[i]
        if value_date == settlement:
            bought[i] = trade.bought_amount * (1.0 if trade.bought_currency == domestic
                                                else foreign_to_domestic)
            sold[i] = -trade.sold_amount * (1.0 if trade.sold_currency == domestic
                                             else foreign_to_domestic)
            paid[i] = bought[i] + sold[i]
            continue
        domestic_bond = curves[domestic].discount(maturity_time) / curves[domestic].discount(time)
        foreign_bond = curves[foreign].discount(maturity_time) / curves[foreign].discount(time)
        bought_value = trade.bought_amount * (domestic_bond if trade.bought_currency == domestic
                                               else foreign_to_domestic * foreign_bond)
        sold_value = trade.sold_amount * (domestic_bond if trade.sold_currency == domestic
                                           else foreign_to_domestic * foreign_bond)
        values[i] = bought_value - sold_value
    return FXForwardPathValues(dates, values, paid, bought, sold, paths.identity,
                               trade.trade_id, settlement, domestic, foreign)
