"""One raw GBP/USD deliverable forward under deterministic-rate USD measure."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Sequence

import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.curve_views import ModelClockCurveView
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.market import (build_model_clock_discount_views,
                          compile_cashflow_specs, evaluate_cashflows,
                          )
from ingot.market.fx import resolve_fx_spot_conversion_path
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_pricing.fx import FXForwardPathValues, price_fx_forward_paths
from ingot.simulation import (LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              SimulationConfig, SimulationGrid, simulate)


@dataclass(frozen=True, slots=True)
class RawGbpUsdForwardRun:
    snapshot: MarketSnapshot
    market: BuiltMarket
    trade: FXForward
    evaluated: EvaluatedFXForward
    curves: Mapping[str, ModelClockCurveView]
    paths: ScenarioPaths
    values: FXForwardPathValues
    fx_volatility_assumption: float
    spot_quote_ids: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "curves", MappingProxyType(dict(self.curves)))

    @property
    def npv_t0_usd(self) -> float:
        return float(self.values.values[0, 0])


def price_raw_gbpusd_forward_scenarios(
    ore_xml, *, trade_id: str, observation_dates: Sequence[date],
    path_count: int, seed: int, run_id: str, fx_volatility_assumption: float,
    antithetic: bool = False,
) -> RawGbpUsdForwardRun:
    """Compile a selected raw FX forward and simulate its USD marks and payment.

    FX volatility is a caller assumption, never inferred from unrelated quotes.
    GBP and USD rates are deterministic; no stochastic cross-currency rates.
    """
    if not isinstance(trade_id, str) or not trade_id.strip():
        raise ValueError("one explicit trade_id is required")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("explicit run_id is required")
    vol = fx_volatility_assumption
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not isfinite(vol) or vol < 0:
        raise ValueError("FX volatility assumption must be finite and nonnegative")
    request = read_request(ore_xml)
    selected = tuple(trade for trade in request.portfolio if trade.trade_id == trade_id)
    if len(selected) != 1 or not isinstance(selected[0], FXForward):
        raise UnsupportedInputError("selected trade must be one raw deliverable FX forward")
    trade = selected[0]
    if ({trade.bought_currency, trade.sold_currency} != {"GBP", "USD"}
            or trade.sold_currency != "USD" or request.context.base_currency != "EUR"):
        raise UnsupportedInputError("raw slice requires GBP bought, USD sold, and EUR reporting base")
    snapshot = load_market_snapshot(request)
    if not {trade.bought_currency, trade.sold_currency}.issubset(snapshot.currency_discount_curves):
        raise UnsupportedInputError("raw FX slice requires both traded currency discount curves")
    market = build_source_bound_market(request, snapshot)
    rows = evaluate_cashflows(request, compile_cashflow_specs(
        request, index_overrides=snapshot.index_overrides), market)
    evaluated = tuple(row for row in rows if row.trade_id == trade_id)
    if len(evaluated) != 1 or not isinstance(evaluated[0], EvaluatedFXForward):
        raise ValueError("selected forward must have one market-resolved settlement")
    resolved = evaluated[0]
    asof, settlement = request.context.asof, resolved.maturity
    dates = tuple(observation_dates)
    if (any(isinstance(d, datetime) or not isinstance(d, date) for d in dates)
            or len(dates) != len(set(dates)) or any(d < asof for d in dates)):
        raise ValueError("observation_dates must be unique dates on or after asof")
    grid_dates = tuple(sorted({asof, settlement, *dates}))
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    settings.evaluationDate = ql.Date(asof.day, asof.month, asof.year)
    try:
        curves = build_model_clock_discount_views(market, ("GBP", "USD"), grid_dates)
    finally:
        settings.evaluationDate = previous_date
    grid = SimulationGrid(grid_dates, tuple(curves["USD"].time_from_date(d) for d in grid_dates),
                          "ACT/365F")
    model = MultiCcyLgmParams(
        {"GBP": LGMParams.constant(0, 0), "USD": LGMParams.constant(0, 0)},
        {"GBP/USD": ((), (float(vol),))},
        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
    )
    # Retain the actual traded quote dependency, not a previously assumed
    # reporting-currency triangulation. The ordinary snapshot still contains
    # the reporting crosses used by the evaluated reporting factors.
    spot = resolve_fx_spot_conversion_path(
        market.fx_spots_asof, trade.bought_currency, trade.sold_currency)
    source_ids = tuple(f"FX/RATE/{left}/{right}" for left, right in spot.source_pairs)
    if not set(source_ids) <= set(snapshot.quote_values) or any(
        snapshot.fx_spot_references.get(pair) != f"FX/{pair[0]}/{pair[1]}"
        for pair in spot.source_pairs
    ):
        raise UnsupportedInputError("traded FX path lacks its selected raw quote provenance")
    paths = simulate(model, curves, {"GBP/USD": spot.factor}, grid,
                     SimulationConfig(path_count, seed, "USD", "USD", "QUOTE_CURRENCY",
                                      antithetic=antithetic, run_id=run_id))
    values = price_fx_forward_paths(trade, resolved, paths, curves)
    return RawGbpUsdForwardRun(snapshot, market, trade, resolved, curves, paths, values,
                               float(vol), source_ids)
