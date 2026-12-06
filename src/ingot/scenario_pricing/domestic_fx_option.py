"""Cash-settled European FX option marks on domestic-measure IR/FX paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from typing import Callable, Mapping

import numpy as np
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.products.fx_option import FxOptionContract
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.lgm import DiscountCurve, LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint


@dataclass(frozen=True, slots=True)
class DomesticFxOptionPathValues:
    """Domestic-currency ex-dividend marks and paid amounts, [date,path]."""

    dates: tuple[date, ...]
    marks: np.ndarray
    paid_cashflows: np.ndarray
    trade_id: str
    expiry: date
    currency: str
    identity: ScenarioIdentity

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or (self.expiry > dates[0] and self.expiry not in dates) or not self.trade_id
                or self.currency.upper() != self.identity.base_currency):
            raise ValueError("FX option result needs its expiry grid, trade, currency and path identity")
        shape = (len(dates), len(self.identity.path_ids))
        for name in ("marks", "paid_cashflows"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite [date,path] domestic values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "currency", self.currency.upper())


def price_domestic_fx_option(
    contract: FxOptionContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    volatility_for_remaining: Callable[[date, date, float], float],
) -> DomesticFxOptionPathValues:
    """Price conditional European marks and cash settlement on supplied paths.

    The vol callback receives observation date, contractual expiry and strike;
    source adapters own the market's time-decay rule. Market-value currency is
    the path's domestic currency, while the contract can settle in either leg.
    """
    if not isinstance(contract, FxOptionContract) or not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("typed FX option terms and domestic FX paths are required")
    if not isinstance(models, MultiCcyLgmParams) or not callable(volatility_for_remaining):
        raise TypeError("explicit model parameters and a volatility query are required")
    domestic, foreign = paths.domestic_currency, paths.foreign_currency
    currencies = {contract.bought_currency, contract.sold_currency}
    if (currencies != {domestic, foreign} or set(curves) != currencies
            or set(models.ir_params) != currencies
            or set(models.fx_vols) != {paths.fx_pair}
            or paths.model_spec_fingerprint != model_spec_fingerprint(models)):
        raise ValueError("FX option currencies, curves, or model differ from path identity")
    if paths.grid.calendar_dates[0] != paths.identity.clock_reference_date:
        raise ValueError("FX option path clock differs from scenario identity")
    dates = paths.grid.calendar_dates
    if contract.expiry <= dates[0]:
        return DomesticFxOptionPathValues(dates, np.zeros_like(paths.log_fx_spot),
            np.zeros_like(paths.log_fx_spot), contract.trade_id, contract.expiry,
            domestic, paths.identity)
    if contract.expiry not in dates:
        raise ValueError("FX option expiry must be an exact scenario-grid date")
    expiry_row = dates.index(contract.expiry)
    expiry_time = paths.grid.model_times[expiry_row]
    for position, currency in enumerate((domestic, foreign)):
        if (parameter_fingerprint(models.ir_params[currency]) != paths.model_fingerprints[position]
                or curve_fingerprint(curves[currency], dates, paths.grid.model_times)
                   != paths.curve_fingerprints[position]
                or not hasattr(curves[currency], "time_from_date")):
            raise ValueError("FX option model or source curve differs from simulated paths")

    bought, sold = contract.bought_currency, contract.sold_currency
    bought_model, sold_model = LGM1F(models.ir_params[bought]), LGM1F(models.ir_params[sold])
    spot_domestic_per_foreign = paths.fx_spot
    if bought == foreign:
        spot = spot_domestic_per_foreign
    else:
        spot = 1.0 / spot_domestic_per_foreign
    if not np.allclose(spot[0], spot[0, 0], rtol=1e-12, atol=0):
        raise ValueError("FX path must start at one observed spot")
    conversion_to_domestic = (np.ones_like(spot) if sold == domestic
                              else spot_domestic_per_foreign)
    rate_by_currency = {domestic: paths.rate_domestic, foreign: paths.rate_foreign}
    shape = spot.shape
    marks = np.zeros(shape)
    paid = np.zeros(shape)
    strike = contract.strike
    sign = contract.position
    payoff_type = ql.Option.Call if contract.option_type == "Call" else ql.Option.Put

    for row, (observation, time) in enumerate(zip(dates, paths.grid.model_times)):
        if observation > contract.expiry:
            continue
        p_bought = bought_model.conditional_bond(
            time, expiry_time, rate_by_currency[bought][row], curves[bought])
        p_sold = sold_model.conditional_bond(
            time, expiry_time, rate_by_currency[sold][row], curves[sold])
        if observation == contract.expiry:
            intrinsic = np.maximum(spot[row] - strike, 0.0) if payoff_type == ql.Option.Call else np.maximum(strike - spot[row], 0.0)
            paid[row] = sign * contract.bought_amount * intrinsic * conversion_to_domestic[row]
            continue
        remaining = expiry_time - float(time)
        volatility = float(volatility_for_remaining(observation, contract.expiry, strike))
        if not isfinite(volatility) or volatility < 0 or remaining <= 0:
            raise ValueError("FX option remaining volatility and expiry time must be valid")
        forward = spot[row] * p_bought / p_sold
        stddev = volatility * sqrt(remaining)
        unit_sold = np.fromiter((
            ql.blackFormula(payoff_type, strike, float(fwd), stddev, float(df))
            for fwd, df in zip(forward, p_sold, strict=True)
        ), dtype=float, count=len(paths.identity.path_ids))
        marks[row] = (sign * contract.bought_amount * unit_sold
                      * conversion_to_domestic[row])
    if not np.isfinite(marks).all() or not np.isfinite(paid).all():
        raise ValueError("FX option path values must remain finite")
    return DomesticFxOptionPathValues(dates, marks, paid, contract.trade_id,
                                      contract.expiry, domestic, paths.identity)
