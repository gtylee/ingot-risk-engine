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
from ingot.simulation.lgm_coordinates import effective_alpha, piecewise_value
from ingot.simulation.lgm import DiscountCurve, LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.scenario_pricing.types import (
    MARKET_SURFACE_DIAGNOSTIC, MODEL_CONSISTENT_CONDITIONAL,
)


_GH_NODES, _GH_WEIGHTS = np.polynomial.legendre.leggauss(32)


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
    pricing_semantics: str
    model_spec_fingerprint: str

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or (self.expiry > dates[0] and self.expiry not in dates) or not self.trade_id
                or self.currency.upper() != self.identity.base_currency
                or self.pricing_semantics not in {
                    MARKET_SURFACE_DIAGNOSTIC, MODEL_CONSISTENT_CONDITIONAL,
                }
                or not self.model_spec_fingerprint):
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

    @property
    def is_model_consistent_conditional(self) -> bool:
        """Whether conditional option variance came from the path model."""
        return self.pricing_semantics == MODEL_CONSISTENT_CONDITIONAL


def price_domestic_fx_option(
    contract: FxOptionContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    volatility_for_remaining: Callable[[date, date, float], float],
) -> DomesticFxOptionPathValues:
    """Reprice from an external volatility surface as a market diagnostic.

    An independent surface callback is not model-consistent scenario value.
    Returned values are tagged ``market-surface-diagnostic``.
    """
    if not callable(volatility_for_remaining):
        raise TypeError("diagnostic FX volatility query is required")
    return _price_domestic_fx_option(
        contract, paths, models, curves, volatility_for_remaining,
        model_consistent=False,
    )


def price_domestic_fx_option_model_paths(
    contract: FxOptionContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
) -> DomesticFxOptionPathValues:
    """Price European FX options with the same IR/FX model as the paths.

    The conditional Black variance uses the pinned ORE CrossAsset LGM formula
    from ``AnalyticCcLgmFxOptionEngine::value`` (ORE commit bf423b2b): domestic
    and foreign LGM loadings, their correlation, both IR/FX correlations, and
    the model's piecewise FX variance are integrated from observation to
    expiry. No independent market-volatility callback is accepted.
    """
    return _price_domestic_fx_option(
        contract, paths, models, curves, None, model_consistent=True,
    )


def _price_domestic_fx_option(
    contract: FxOptionContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    volatility_for_remaining: Callable[[date, date, float], float] | None,
    *,
    model_consistent: bool,
) -> DomesticFxOptionPathValues:
    if not isinstance(contract, FxOptionContract) or not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("typed FX option terms and domestic FX paths are required")
    if not isinstance(models, MultiCcyLgmParams):
        raise TypeError("explicit MultiCcyLgmParams are required")
    if model_consistent == callable(volatility_for_remaining):
        raise TypeError("model pricing takes no surface callback; diagnostic pricing requires one")
    contract.require_cash_at_expiry()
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
    option_live = contract.expiry > dates[0]
    premium_live = bool(contract.premium_amount and contract.premium_pay_date
                        and contract.premium_pay_date > dates[0])
    if option_live and contract.expiry not in dates:
        raise ValueError("FX option expiry must be an exact scenario-grid date")
    if premium_live and contract.premium_pay_date not in dates:
        raise ValueError("FX option premium payment must be an exact scenario-grid date")
    expiry_time = (paths.grid.model_times[dates.index(contract.expiry)]
                   if option_live else None)
    premium_time = (paths.grid.model_times[dates.index(contract.premium_pay_date)]
                    if premium_live else None)
    for position, currency in enumerate((domestic, foreign)):
        if (parameter_fingerprint(models.ir_params[currency]) != paths.model_fingerprints[position]
                or curve_fingerprint(curves[currency], dates, paths.grid.model_times)
                   != paths.curve_fingerprints[position]
                or not hasattr(curves[currency], "time_from_date")):
            raise ValueError("FX option model or source curve differs from simulated paths")

    bought, sold = contract.bought_currency, contract.sold_currency
    bought_model, sold_model = LGM1F(models.ir_params[bought]), LGM1F(models.ir_params[sold])
    premium_currency = contract.premium_currency
    premium_model = (LGM1F(models.ir_params[premium_currency])
                     if premium_live and premium_currency is not None else None)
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
        if option_live and observation < contract.expiry:
            p_bought = bought_model.conditional_bond(
                time, expiry_time, rate_by_currency[bought][row], curves[bought])
            p_sold = sold_model.conditional_bond(
                time, expiry_time, rate_by_currency[sold][row], curves[sold])
            remaining = expiry_time - float(time)
            if remaining <= 0:
                raise ValueError("FX option expiry time must be after its valuation time")
            forward = spot[row] * p_bought / p_sold
            if model_consistent:
                variance = _ore_crossasset_lgm_fx_variance(
                    models, domestic, foreign, paths.fx_pair, time, expiry_time)
                stddev = sqrt(variance)
            else:
                volatility = float(volatility_for_remaining(observation, contract.expiry, strike))
                if not isfinite(volatility) or volatility < 0:
                    raise ValueError("diagnostic FX volatility must be finite and nonnegative")
                stddev = volatility * sqrt(remaining)
            unit_sold = np.fromiter((
                ql.blackFormula(payoff_type, strike, float(fwd), stddev, float(df))
                for fwd, df in zip(forward, p_sold, strict=True)
            ), dtype=float, count=len(paths.identity.path_ids))
            marks[row] += (sign * contract.bought_amount * unit_sold
                           * conversion_to_domestic[row])
        elif option_live and observation == contract.expiry:
            intrinsic = (np.maximum(spot[row] - strike, 0.0)
                         if payoff_type == ql.Option.Call
                         else np.maximum(strike - spot[row], 0.0))
            paid[row] += sign * contract.bought_amount * intrinsic * conversion_to_domestic[row]

        if premium_live and contract.premium_pay_date is not None and premium_currency is not None:
            premium_conversion = (np.ones_like(spot[row]) if premium_currency == domestic
                                  else spot_domestic_per_foreign[row])
            premium_amount = -sign * contract.premium_amount
            if observation < contract.premium_pay_date:
                premium_discount = premium_model.conditional_bond(
                    time, premium_time, rate_by_currency[premium_currency][row],
                    curves[premium_currency])
                marks[row] += premium_amount * premium_discount * premium_conversion
            elif observation == contract.premium_pay_date:
                paid[row] += premium_amount * premium_conversion
    if not np.isfinite(marks).all() or not np.isfinite(paid).all():
        raise ValueError("FX option path values must remain finite")
    return DomesticFxOptionPathValues(dates, marks, paid, contract.trade_id,
        contract.expiry, domestic, paths.identity,
        MODEL_CONSISTENT_CONDITIONAL if model_consistent else MARKET_SURFACE_DIAGNOSTIC,
        model_spec_fingerprint(models))


def _correlation(models: MultiCcyLgmParams, first: str, second: str) -> float:
    labels = tuple([f"IR:{ccy}" for ccy in sorted(models.ir_params)]
                   + [f"FX:{pair}" for pair in sorted(models.fx_vols)])
    return float(models.correlation[labels.index(first)][labels.index(second)])


def _ore_crossasset_lgm_fx_variance(
    models: MultiCcyLgmParams,
    domestic: str,
    foreign: str,
    fx_pair: str,
    start: float,
    end: float,
) -> float:
    """Port the pinned ORE CrossAsset LGM European FX option variance."""
    if not (isfinite(start) and isfinite(end) and 0 <= start < end):
        raise ValueError("conditional FX variance requires an ordered positive tenor")
    domestic_params, foreign_params = models.ir_params[domestic], models.ir_params[foreign]
    domestic_model, foreign_model = LGM1F(domestic_params), LGM1F(foreign_params)
    fx_knots, fx_vols = models.fx_vols[fx_pair]
    domestic_terminal_h = domestic_model.H(end)
    foreign_terminal_h = foreign_model.H(end)
    rho_ir = _correlation(models, f"IR:{domestic}", f"IR:{foreign}")
    rho_domestic_fx = _correlation(models, f"IR:{domestic}", f"FX:{fx_pair}")
    rho_foreign_fx = _correlation(models, f"IR:{foreign}", f"FX:{fx_pair}")
    edges = sorted({start, end,
        *(k for k in (*domestic_params.alpha_times, *domestic_params.kappa_times,
                      *foreign_params.alpha_times, *foreign_params.kappa_times,
                      *fx_knots) if start < k < end)})
    total = (domestic_terminal_h**2 * (domestic_model.zeta(end)-domestic_model.zeta(start))
             + foreign_terminal_h**2 * (foreign_model.zeta(end)-foreign_model.zeta(start)))
    for left, right in zip(edges, edges[1:]):
        mid = (left+right)/2
        half = (right-left)/2
        times = mid + half*_GH_NODES
        ad, af = effective_alpha(domestic_params, left), effective_alpha(foreign_params, left)
        sigma = piecewise_value(fx_knots, fx_vols, left)
        hd = np.fromiter((domestic_model.H(float(t)) for t in times), float, len(times))
        hf = np.fromiter((foreign_model.H(float(t)) for t in times), float, len(times))
        h0, h1 = domestic_terminal_h, foreign_terminal_h
        ir = (
            -2*h0*hd*ad*ad + hd*hd*ad*ad
            -2*h1*hf*af*af + hf*hf*af*af
            -2*(h0*h1*ad*af*rho_ir - h0*hf*af*ad*rho_ir
                -h1*hd*ad*af*rho_ir + hd*hf*ad*af*rho_ir)
        )
        fx_cross = 2*(h0*ad*sigma*rho_domestic_fx-hd*ad*sigma*rho_domestic_fx)
        fx_cross -= 2*(h1*af*sigma*rho_foreign_fx-hf*af*sigma*rho_foreign_fx)
        total += half*float(np.dot(_GH_WEIGHTS, ir+fx_cross+sigma*sigma))
    if not isfinite(total) or total < -1e-12:
        raise ArithmeticError("CrossAsset LGM FX variance is negative or non-finite")
    return max(total, 0.0)
