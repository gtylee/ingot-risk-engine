"""Compile and cube original ORE predecessor swaps on LGM paths."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_trade_input import _parse_leg
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.conventions.indices import make_index, resolve_index, resolve_index_dates
from ingot.conventions.daycounts import day_counter as resolve_day_counter
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import (
    DiscountedMarkCube, NumerairePaths, TradeMarkCube,
    numeraire_paths_from_date_path,
)
from ingot.market.ql_conventions import _bday, _calendar, _date, _period, _pydate
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.lgm_swap_paths import (
    LgmSwapPathBindings, LgmSwapPathMarks, build_lgm_swap_path_bindings,
    price_lgm_swap_path_marks,
)
from .ore_mpor_predecessor import OreMporPredecessorRun


@dataclass(frozen=True, slots=True)
class OreMporSwapPortfolio:
    trades: tuple[Swap, ...]
    cashflows: tuple[CashflowSpec, ...]
    ibor_indices: Mapping[str, ql.IborIndex]
    fixing_days_by_leg: Mapping[tuple[str, int], int]
    observed_fixings: Mapping[tuple[str, date], float]
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        trades, cashflows = tuple(self.trades), tuple(self.cashflows)
        if (not trades or any(not isinstance(trade, Swap) for trade in trades)
                or tuple(trade.trade_id for trade in trades)
                != tuple(dict.fromkeys(trade.trade_id for trade in trades))
                or {flow.trade_id for flow in cashflows}
                != {trade.trade_id for trade in trades}):
            raise ValueError("MPOR predecessor requires unique source swap contracts and coupons")
        object.__setattr__(self, "trades", trades)
        object.__setattr__(self, "cashflows", cashflows)
        for name in ("ibor_indices", "fixing_days_by_leg", "observed_fixings"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        hashes = tuple(self.source_sha256)
        if len({key for key, _ in hashes}) != len(hashes):
            raise ValueError("source swap input hashes must be uniquely named")
        object.__setattr__(self, "source_sha256", hashes)


@dataclass(frozen=True, slots=True)
class OreMporPredecessorCubes:
    """Grid and source-expanded raw/deflated EUR mark cubes."""

    grid_raw: TradeMarkCube
    grid_deflated: DiscountedMarkCube
    daily_raw: TradeMarkCube
    daily_deflated: DiscountedMarkCube
    daily_numeraires: NumerairePaths
    assignments: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]
    scope: str = "ORE_LGM_predecessor_swap_marks_source_grid_and_flat_forward_daily_projection"

    def __post_init__(self) -> None:
        if (self.grid_raw.identity != self.grid_deflated.identity
                or self.daily_raw.identity != self.daily_deflated.identity
                or self.daily_raw.identity != self.daily_numeraires.identity
                or self.daily_raw.path_ids != self.daily_numeraires.path_ids
                or self.grid_raw.trade_ids != self.grid_deflated.trade_ids
                or self.daily_raw.trade_ids != self.daily_deflated.trade_ids
                or self.daily_raw.dates != self.daily_numeraires.dates
                or self.daily_raw.currency != self.daily_deflated.currency
                or self.daily_raw.currency != self.daily_numeraires.identity.base_currency):
            raise ValueError("MPOR predecessor raw/deflated axes or identities differ")
        if set(dict(self.assignments)) != set(self.grid_raw.trade_ids):
            raise ValueError("source netting assignments must cover each predecessor swap")
        if len({name for name, _ in self.source_sha256}) != len(self.source_sha256):
            raise ValueError("predecessor cube source provenance names must be unique")


def _text(node: ET.Element, path: str, label: str) -> str:
    values = node.findall(path)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedInputError(f"source swap requires exactly one {label}")
    return (values[0].text or "").strip()


def _source_leg(node: ET.Element, trade_id: str) -> tuple[object, date | None, date | None]:
    schedule = node.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("source swap schedule rules are missing")
    first_raw = (schedule.findtext("./FirstDate") or "").strip()
    last_raw = (schedule.findtext("./LastDate") or "").strip()
    first = date.fromisoformat(first_raw) if first_raw else None
    last = date.fromisoformat(last_raw) if last_raw else None
    # The domain trade parser rejects explicit stub dates; this adapter retains
    # them in the compiled QuantLib schedule and delegates every other term check.
    clone = ET.fromstring(ET.tostring(node, encoding="utf-8"))
    clone_schedule = clone.find("./ScheduleData/Rules")
    for tag in ("FirstDate", "LastDate"):
        target = clone_schedule.find(tag)
        if target is not None:
            clone_schedule.remove(target)
    try:
        leg = _parse_leg(clone)
    except (ValueError, UnsupportedInputError) as exc:
        raise UnsupportedInputError(f"unsupported source leg in {trade_id}: {exc}") from exc
    return leg, first, last


def _compile_source_portfolio(
    portfolio_file: Path, fixing_file: Path, asof: date,
) -> OreMporSwapPortfolio:
    root = ET.fromstring(portfolio_file.read_bytes())
    if root.tag != "Portfolio":
        raise UnsupportedInputError("predecessor portfolio root must be Portfolio")
    trades, cashflows, fixing_days, indices = [], [], {}, {}
    trade_ids = []
    for node in root.findall("./Trade"):
        trade_id = (node.get("id") or "").strip()
        if not trade_id or trade_id in trade_ids or _text(node, "./TradeType", "TradeType") != "Swap":
            raise UnsupportedInputError("MPOR predecessor portfolio must contain unique named Swaps")
        trade_ids.append(trade_id)
        envelope = node.find("./Envelope")
        if envelope is None:
            raise UnsupportedInputError(f"source swap {trade_id} has no Envelope")
        counterparty = _text(envelope, "./CounterParty", "CounterParty")
        netting = _text(envelope, "./NettingSetId", "NettingSetId")
        leg_nodes = node.findall("./SwapData/LegData")
        if len(leg_nodes) != 2:
            raise UnsupportedInputError(f"source swap {trade_id} must have exactly two legs")
        trade_legs = []
        for leg_no, leg_node in enumerate(leg_nodes):
            leg, first_date, last_date = _source_leg(leg_node, trade_id)
            trade_legs.append(leg)
            calendar = _calendar(leg.calendar)
            eom_text = (leg_node.findtext("./ScheduleData/Rules/EndOfMonth") or "").strip().lower()
            if eom_text not in {"", "false", "n", "0", "true", "y", "1"}:
                raise UnsupportedInputError(f"unknown source EndOfMonth flag in {trade_id}")
            end_of_month = eom_text in {"true", "y", "1"}
            ql_schedule = ql.Schedule(
                _date(leg.start), _date(leg.end), _period(leg.tenor), calendar,
                _bday(leg.convention), _bday(leg.term_convention),
                ql.DateGeneration.Forward, end_of_month,
                _date(first_date) if first_date else ql.Date(),
                _date(last_date) if last_date else ql.Date(),
            )
            dates = tuple(_pydate(value) for value in ql_schedule)
            if first_date is not None and first_date not in dates:
                raise UnsupportedInputError(f"source first stub date is absent from compiled schedule: {trade_id}")
            if last_date is not None and last_date not in dates:
                raise UnsupportedInputError(f"source last stub date is absent from compiled schedule: {trade_id}")
            try:
                coupon_dc = resolve_day_counter(leg.day_count)
            except ValueError as exc:
                raise UnsupportedInputError(
                    f"unsupported source coupon day count {leg.day_count!r}") from exc
            selected_index = None
            resolved_fixing_days = None
            if leg.leg_type == "float":
                convention = resolve_index(leg.index, tenor=leg.tenor)
                if convention.overnight:
                    raise UnsupportedInputError("overnight swap coupons are outside this predecessor slice")
                selected_index = make_index(leg.index, tenor=leg.tenor)
                resolved_fixing_days = (leg.fixing_days if leg.fixing_days_explicit
                                        else selected_index.fixingDays())
                fixing_days[(trade_id, leg_no)] = resolved_fixing_days
                indices[leg.index] = selected_index
            for cashflow_no, (start, end) in enumerate(zip(dates, dates[1:]), start=1):
                payment = _pydate(calendar.adjust(_date(end), _bday(leg.convention)))
                accrual = float(coupon_dc.yearFraction(_date(start), _date(end)))
                fixing_date = value_date = maturity_date = index_accrual = index_day_count = None
                if selected_index is not None:
                    fixing_qld = (selected_index.fixingDate(_date(start))
                                  if resolved_fixing_days == selected_index.fixingDays()
                                  else selected_index.fixingCalendar().advance(
                                      _date(start), -resolved_fixing_days, ql.Days, ql.Preceding))
                    fixing_date = _pydate(fixing_qld)
                    named = resolve_index_dates(leg.index, fixing_date)
                    value_date, maturity_date = named.value_date, named.maturity_date
                    index_accrual, index_day_count = named.index_accrual, named.convention.day_count
                cashflows.append(CashflowSpec(
                    trade_id, leg_no, cashflow_no, payment, start, end, accrual,
                    leg.notional, leg.payer, leg.currency,
                    fixed_rate=leg.fixed_rate if leg.leg_type == "fixed" else None,
                    index=leg.index if leg.leg_type == "float" else None,
                    spread=leg.spread, fixing_date=fixing_date,
                    index_maturity_date=maturity_date, index_value_date=value_date,
                    index_accrual=index_accrual, index_day_count=index_day_count,
                    coupon_day_count=leg.day_count,
                ))
        if (len({leg.currency for leg in trade_legs}) != 1
                or {leg.leg_type for leg in trade_legs} != {"fixed", "float"}
                or len({(leg.start, leg.end, leg.notional) for leg in trade_legs}) != 1):
            raise UnsupportedInputError(f"source swap {trade_id} is not a same-currency fixed/float swap")
        trades.append(Swap(trade_id, counterparty, netting, tuple(trade_legs)))
    if not trades:
        raise UnsupportedInputError("MPOR predecessor portfolio has no swaps")
    observed_all = parse_global_fixings(fixing_file.read_text(encoding="utf-8"))
    selected_indices = set(indices)
    observed = {key: value for key, value in observed_all.items() if key[0] in selected_indices}
    # Binding validates every required pre-asof fixing, so extra source rows are
    # retained only for selected indices and never synthesized.
    source_hashes = tuple(sorted((name, sha256(path.read_bytes()).hexdigest())
                                 for name, path in (("portfolioFile", portfolio_file),
                                                    ("fixingDataFile", fixing_file))))
    return OreMporSwapPortfolio(tuple(trades), tuple(cashflows), indices,
                                fixing_days, observed, source_hashes)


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
    expansion. The existing scalar CSA ledger remains gated on pathwise
    EUR-EONIA remuneration, which its current contract cannot represent.
    """
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    portfolio_file = run.source_files["portfolioFile"]
    fixing_file = run.source_files["fixingDataFile"]
    portfolio = _compile_source_portfolio(portfolio_file, fixing_file, run.source.asof)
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
    run.assert_sources_unchanged()
    return OreMporPredecessorCubes(
        raw_grid, deflated_grid, raw_daily, deflated_daily, numeraires_daily,
        assignments, cube_sources,
    )


def require_scalar_mpor_ledger_compatible(run: OreMporPredecessorRun) -> None:
    """Fail closed when the selected remuneration index is pathwise, not scalar."""
    for terms in run.request.netting_sets:
        if terms.remuneration_index:
            raise UnsupportedInputError(
                "existing symmetric MPOR ledger cannot consume source pathwise "
                f"{terms.remuneration_index} remuneration; it accepts one flat scalar rate")


__all__ = [
    "OreMporSwapPortfolio", "OreMporPredecessorCubes",
    "build_ore_mpor_predecessor_cubes", "require_scalar_mpor_ledger_compatible",
]
