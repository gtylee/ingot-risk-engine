"""Compile and cube original ORE predecessor swaps on LGM paths."""
from __future__ import annotations

from bisect import bisect_left
from datetime import date, timedelta

import numpy as np

from ingot.domain.trades import Swap
from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import (
    DiscountedMarkCube, NumerairePaths, TradeMarkCube,
    numeraire_paths_from_date_path,
)
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathMarks, build_lgm_swap_path_bindings,
    price_lgm_swap_path_marks,
)
from .ore_mpor_artifact import (
    OreMporPredecessorCubes, build_ore_mpor_artifact_lineage, numerical_content_sha256,
)
from .ore_mpor_predecessor import OreMporPredecessorRun


def _cube_layout(
    trades: tuple[Swap, ...], marks: LgmSwapPathMarks, market: LgmScenarioMarket,
) -> TradeMarkCube:
    identity = market.paths.identity
    ids = tuple(trade.trade_id for trade in trades)
    if tuple(marks.marks) != ids or marks.identity != identity:
        raise ValueError("priced swap set or path identity differs from source portfolio")
    # Convert [date,path] into the exposure contract's [trade,path,date] axes.
    values = tuple(
        tuple(tuple(float(marks.marks[trade.trade_id][date_index, path_index])
                    for date_index in range(len(marks.dates)))
              for path_index in range(len(identity.path_ids)))
        for trade in trades
    )
    return TradeMarkCube(ids, marks.dates, values, identity.base_currency,
                         identity.day_counter, identity.path_ids, identity)


def _discounted_cube(raw: TradeMarkCube, market: LgmScenarioMarket) -> DiscountedMarkCube:
    values = []
    for trade in raw.marks:
        by_date = tuple(
            market.deflate(np.asarray([trade[path][date_index]
                                       for path in range(len(raw.path_ids))]), day)
            for date_index, day in enumerate(raw.dates)
        )
        values.append(tuple(tuple(float(by_date[date_index][path])
                                  for date_index in range(len(raw.dates)))
                            for path in range(len(raw.path_ids))))
    return DiscountedMarkCube(
        raw.trade_ids, raw.dates, tuple(values), raw.currency, raw.clock_id,
        raw.path_ids, raw.identity,
    )


def _flat_forward_daily(values: np.ndarray, source_dates: tuple[date, ...], daily_dates: tuple[date, ...]):
    """Pinned ORE expansion: select the next source point, hold the last point."""
    indices = np.asarray([min(bisect_left(source_dates, day), len(source_dates) - 1)
                          for day in daily_dates], dtype=int)
    return np.asarray(values)[indices]


def _daily_projection(
    raw: TradeMarkCube, deflated: DiscountedMarkCube, market: LgmScenarioMarket,
) -> tuple[TradeMarkCube, DiscountedMarkCube, NumerairePaths]:
    grid_dates = raw.dates
    daily_dates = tuple(grid_dates[0] + timedelta(days=offset)
                        for offset in range((grid_dates[-1] - grid_dates[0]).days + 1))
    numeraire_grid = np.asarray(market.paths.numeraires[market.measure_currency], dtype=float)
    numeraire_daily = _flat_forward_daily(numeraire_grid, grid_dates, daily_dates)
    discounted_daily = []
    raw_daily = []
    for trade_index, trade_id in enumerate(raw.trade_ids):
        deflated_grid = np.asarray(deflated.values[trade_index], dtype=float).T
        projected_deflated = _flat_forward_daily(deflated_grid, grid_dates, daily_dates)
        projected_raw = projected_deflated * numeraire_daily
        discounted_daily.append(tuple(tuple(float(x) for x in path)
                                      for path in projected_deflated.T))
        raw_daily.append(tuple(tuple(float(x) for x in path)
                               for path in projected_raw.T))
    raw_cube = TradeMarkCube(raw.trade_ids, daily_dates, tuple(raw_daily), raw.currency,
                             raw.clock_id, raw.path_ids, raw.identity)
    deflated_cube = DiscountedMarkCube(
        raw.trade_ids, daily_dates, tuple(discounted_daily), raw.currency,
        raw.clock_id, raw.path_ids, raw.identity,
    )
    daily_numeraires = numeraire_paths_from_date_path(
        daily_dates, numeraire_daily, clock_id=raw.clock_id, identity=raw.identity,
    )
    return raw_cube, deflated_cube, daily_numeraires


def build_ore_mpor_predecessor_cubes(
    run: OreMporPredecessorRun,
) -> OreMporPredecessorCubes:
    """Price all selected original swaps and build raw/deflated source-grid cubes.

    The daily view follows pinned ``CollatExposureHelper`` flat-forward
    expansion. A separate typed pathwise fixing ledger supplies selected CSA
    index rates to the collateral kernel.
    """
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    portfolio_file = run.source_files["portfolioFile"]
    fixing_file = run.source_files["fixingDataFile"]
    portfolio = compile_ore_term_swap_portfolio(portfolio_file, fixing_file, run.source.asof,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True)
    active_float_flows = tuple(
        flow for flow in portfolio.cashflows
        if flow.index is not None and flow.pay_date > run.source.asof
    )
    active_indices = {name: portfolio.ibor_indices[name]
                      for name in {flow.index for flow in active_float_flows}}
    active_fixing_days = {
        key: value for key, value in portfolio.fixing_days_by_leg.items()
        if any((flow.trade_id, flow.leg_no) == key for flow in active_float_flows)
    }
    bindings = build_lgm_swap_path_bindings(
        portfolio.cashflows, run.pricing_market,
        ibor_indices=active_indices,
        fixing_days_by_leg=active_fixing_days,
        observed_fixings=portfolio.observed_fixings,
    )
    priced = price_lgm_swap_path_marks(bindings)
    raw_grid = _cube_layout(portfolio.trades, priced, run.pricing_market)
    deflated_grid = _discounted_cube(raw_grid, run.pricing_market)
    raw_daily, deflated_daily, numeraires_daily = _daily_projection(
        raw_grid, deflated_grid, run.pricing_market,
    )
    cube_sources = tuple(sorted({
        **dict(run.source_sha256),
        **{f"swap:{name}": digest for name, digest in portfolio.source_sha256},
    }.items()))
    assignments = tuple((trade.trade_id, trade.netting_set) for trade in portfolio.trades)
    lineage = build_ore_mpor_artifact_lineage(
        run, cube_sources, grid_dates=raw_grid.dates,
        daily_dates=raw_daily.dates, trade_ids=raw_grid.trade_ids,
        assignments=assignments,
        numerical_content_sha256=numerical_content_sha256(
            raw_grid, deflated_grid, raw_daily, deflated_daily, numeraires_daily),
    )
    run.assert_sources_unchanged()
    return OreMporPredecessorCubes(
        raw_grid, deflated_grid, raw_daily, deflated_daily, numeraires_daily,
        assignments, cube_sources, lineage,
    )


def require_scalar_mpor_ledger_compatible(run: OreMporPredecessorRun) -> None:
    """Fail closed when the selected remuneration index is pathwise, not scalar."""
    for terms in run.request.netting_sets:
        if terms.remuneration_index:
            raise UnsupportedInputError(
                "existing symmetric MPOR ledger cannot consume source pathwise "
                f"{terms.remuneration_index} remuneration; it accepts one flat scalar rate")


__all__ = [
    "build_ore_mpor_predecessor_cubes",
    "require_scalar_mpor_ledger_compatible",
]
