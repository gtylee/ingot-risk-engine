"""Raw GBP/USD forward with stochastic rates under the USD bank account."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.curve_views import ModelClockCurveView
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_pricing.domestic_fx import DomesticFXForwardValues, price_domestic_fx_forward
from ingot.adapters.scenario_inputs.raw_fx import price_raw_gbpusd_forward_scenarios
from ingot.simulation import LGMParams, MultiCcyLgmParams
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.random_streams import RandomStreamSpec


@dataclass(frozen=True, slots=True)
class RawStochasticGbpUsdForwardRun:
    snapshot: MarketSnapshot
    market: BuiltMarket
    trade: FXForward
    evaluated: EvaluatedFXForward
    curves: Mapping[str, ModelClockCurveView]
    models: Mapping[str, LGMParams]
    paths: DomesticGaussianPaths
    values: DomesticFXForwardValues
    fx_volatility_assumption: float
    correlation_assumption: tuple[tuple[float, ...], ...]
    spot_quote_ids: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "curves", MappingProxyType(dict(self.curves)))
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))

    @property
    def npv_t0_usd(self) -> float:
        return float(self.values.marks[0, 0])


def price_raw_stochastic_gbpusd_forward(
    ore_xml, *, trade_id: str, observation_dates: Sequence[date],
    models: Mapping[str, LGMParams], fx_volatility_assumption: float,
    correlation_assumption: tuple[tuple[float, ...], ...],
    path_count: int, seed: int, run_id: str, antithetic: bool = False,
) -> RawStochasticGbpUsdForwardRun:
    """Bind raw market inputs, then sample and price two stochastic rate factors."""
    vol = fx_volatility_assumption
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not isfinite(vol) or vol < 0:
        raise ValueError("FX volatility assumption must be finite and nonnegative")
    if not isinstance(models, Mapping) or set(models) != {"GBP", "USD"}:
        raise ValueError("typed GBP and USD rate models are required")
    if any(not isinstance(model, LGMParams) for model in models.values()):
        raise TypeError("typed LGM rate models are required")
    # The raw adapter validates quoted crosses, curve provenance and resolved
    # settlement. Its one-path deterministic sample is used only for binding.
    raw = price_raw_gbpusd_forward_scenarios(
        ore_xml, trade_id=trade_id, observation_dates=observation_dates,
        path_count=1, seed=seed, run_id=f"{run_id}:source-check",
        fx_volatility_assumption=0,
    )
    asof, clock = raw.paths.grid.calendar_dates[0], raw.paths.grid.model_clock
    if any(model.model_reference_date != asof or model.model_day_counter != clock
           for model in models.values()):
        raise ValueError("rate model reference dates and clocks must match raw curves")
    if any(not any(alpha > 0 for alpha in model.alpha_values) for model in models.values()):
        raise ValueError("both domestic and foreign rate models must have stochastic volatility")
    params = MultiCcyLgmParams(dict(models), {"GBP/USD": ((), (float(vol),))},
                                correlation_assumption)
    stream = RandomStreamSpec(seed, len(raw.paths.grid.calendar_dates) - 1,
                              DOMESTIC_FACTOR_ORDER, tuple(range(path_count)),
                              antithetic=antithetic)
    spot = raw.market.fx_spots_asof[("EUR", "USD")] / raw.market.fx_spots_asof[("EUR", "GBP")]
    paths = simulate_domestic(params, raw.curves, spot, raw.paths.grid, stream,
                              "USD", "GBP", run_id=run_id)
    values = price_domestic_fx_forward(raw.trade, raw.evaluated, paths,
                                       params.ir_params, raw.curves)
    return RawStochasticGbpUsdForwardRun(
        raw.snapshot, raw.market, raw.trade, raw.evaluated, raw.curves,
        params.ir_params, paths, values, float(vol), params.correlation,
        raw.spot_quote_ids,
    )
