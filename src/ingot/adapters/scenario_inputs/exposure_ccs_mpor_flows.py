"""Native signed CCS/IRS producer flow depths on an existing source market."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_paired_option_book import ExposurePairedOptionBook
from ingot.errors import UnsupportedInputError
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.exposure.kernels import DiscountedMarkCube
from ingot.scenario_identity import ScenarioIdentity
from ingot.ore_definitions.types import CloseOutGrid

from ingot.adapters.scenario_inputs.exposure_swap_path_marks import source_bound_ccs_path_bindings
from ingot.scenario_pricing.ccs_lgm import _flows
from ingot.scenario_pricing.ccs_lgm_cashflows import CcsPathCashflows
from ingot.scenario_pricing.lgm_swap_paths import (
    _evaluate_forward, build_lgm_swap_path_bindings, local_swap_coupon_amount,
)
from ingot.scenario_pricing.lgm_swap_terms import (
    ResolvedForwardSource, _backfill_sources, iter_resolved_swap_terms,
)


def flow_row(dates, payment):
    """Positive future row of (valuation, next valuation], or no stored flow."""
    row = bisect_left(dates, payment) - 1
    return row if 1 <= row < len(dates) - 1 else None


def paired_actual_flow_row(grid: CloseOutGrid, payment: date) -> int | None:
    """Map ORE's union-index cashflow window to a one-based default cube row."""
    position = bisect_left(grid.dates, payment)
    # CashflowCalculator uses valuationDates()[i] for the lower endpoint,
    # but dates()[i + 1] in the simulated union for the upper endpoint.
    # Since valuationDates is a subsequence, the interval is empty as soon
    # as its start is past the corresponding union node.
    if (0 < position < len(grid.dates) and position <= len(grid.valuation_dates)
            and grid.valuation_dates[position - 1] == grid.dates[position - 1]):
        return position
    return None


@dataclass(frozen=True, slots=True)
class NativeMporFlowDepths:
    """Immutable float32 [trade, path, default date, positive/negative] artifact."""

    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    values: NativeStoredFloat32Array
    paired: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.values, NativeStoredFloat32Array):
            raise TypeError("flow depths require immutable native float32 storage")
        v = self.values.array
        if (len(self.dates) < 2 or tuple(sorted(set(self.dates))) != self.dates
                or not self.trade_ids or len(set(self.trade_ids)) != len(self.trade_ids)
                or v.shape != (len(self.trade_ids), len(self.identity.path_ids), len(self.dates), 2)
                or np.any(v[..., 0] < 0.) or np.any(v[..., 1] > 0.)
                or np.any(v[:, :, 0, :] != 0.)
                or (not self.paired and np.any(v[:, :, -1, :] != 0.))):
            raise ValueError("flow depths require a signed source cube and zero boundary rows")

    def bind(self, cube: DiscountedMarkCube) -> np.ndarray:
        """Expose only values tied to the same trade order, dates, and paths."""
        if (cube.trade_ids != self.trade_ids or cube.dates != self.dates
                or cube.identity != self.identity or cube.path_ids != self.identity.path_ids):
            raise ValueError("flow depths and default PV cube differ in source axes")
        return self.values.array


def build_ccs_mpor_flow_depths(
    assembly: ExposureMarketAssembly, run: ExposureCCSLgmRun,
    book: ExposureSwapPortfolio | ExposurePairedOptionBook, cube: DiscountedMarkCube,
) -> NativeMporFlowDepths:
    """Compute the native signed future depths on existing source paths."""
    market = run.pricing_market
    union_dates = market.paths.grid.calendar_dates
    paired = run.generated_paths.closeout_grid
    dates = cube.dates
    if (cube.identity != market.paths.identity or cube.trade_ids != book.trade_ids
            or cube.path_ids != market.paths.path_ids):
        raise ValueError("CCS flow depths require the source default cube and market identity")
    if paired is None:
        if dates != union_dates:
            raise ValueError("unpaired CCS flow depths require the source default grid")

        def payment_row(day):
            return flow_row(dates, day)
    else:
        if (paired.mode != "ActualDate" or dates != (assembly.asof, *paired.valuation_dates)
                or union_dates != (assembly.asof, *paired.dates)
                or market.fixing_update_dates != union_dates):
            raise ValueError("paired CCS flow depths require actual-date source fixing and cube grids")

        def payment_row(day):
            return paired_actual_flow_row(paired, day)

    samples = len(market.paths.path_ids)
    grouped = defaultdict(lambda: np.zeros(samples))
    if isinstance(book, ExposurePairedOptionBook):
        from ingot.adapters.scenario_inputs.exposure_paired_option_flows import option_flow_groups
        for key, amount in option_flow_groups(assembly, market, book.capfloor, dates, payment_row):
            grouped[key] += amount
    else:
        bindings = source_bound_ccs_path_bindings(assembly, run, book.cross_currency)
        evaluator = CcsPathCashflows(bindings)
        rates, fx = evaluator.backfilled_rates(), evaluator.backfilled_fx()
        for contract in bindings.book.contracts:
            for payment, kind, flow in _flows(contract):
                row = payment_row(payment)
                if row is not None:
                    # Swap::build appends principal-exchange legs separately.
                    # Combine opposite reset exchanges within that actual leg
                    # before splitting signs; never net with its coupon leg.
                    key = contract.trade_id, row, flow.leg_no, flow.currency, kind
                    grouped[key] += evaluator.flow_amount(flow, kind, dates[row], rates, fx)
    if book.ordinary is not None:
        src = book.ordinary
        active = tuple(f for f in src.cashflows if f.index is not None and f.pay_date > assembly.asof)
        swap = build_lgm_swap_path_bindings(
            src.cashflows, market,
            ibor_indices={f.index: src.ibor_indices[f.index] for f in active},
            fixing_days_by_leg={(f.trade_id, f.leg_no): src.fixing_days_by_leg[f.trade_id, f.leg_no]
                                for f in active},
            observed_fixings=src.observed_fixings,
        )
        swap.require_term_only()
        backfill = _backfill_sources(swap.cashflows, swap.index_backfills)
        default_rows = {day: row for row, day in enumerate(dates)}
        for term in iter_resolved_swap_terms(
                swap.cashflows, union_dates, swap.observed_fixings, swap.index_periods,
                swap.index_backfills, swap.asof_fixing_treatment, backfill_sources=backfill):
            flow = term.flow
            row = default_rows.get(union_dates[term.row])
            if row is None or row != payment_row(flow.pay_date):
                continue
            rate = _evaluate_forward(market, term.rate) if isinstance(
                term.rate, ResolvedForwardSource) else term.rate
            scale = flow.notional * flow.accrual * (-1 if flow.payer else 1)
            key = flow.trade_id, row, flow.leg_no, flow.currency, "coupon"
            grouped[key] += local_swap_coupon_amount(scale, rate, flow.spread, flow.gearing)

    ids = cube.trade_ids
    index = {trade: i for i, trade in enumerate(ids)}
    values = np.zeros((len(ids), len(dates) - 1, samples, 2))
    for (trade, row, _, currency, _), local in grouped.items():
        converted = market.local_to_reporting(currency, local, dates[row])
        values[index[trade], row - 1, :, 0] += np.maximum(converted, 0.)
        values[index[trade], row - 1, :, 1] += np.minimum(converted, 0.)
    numeraire = market.paths.numeraires[market.measure_currency]
    positions = {day: i for i, day in enumerate(union_dates)}
    default_numeraires = numeraire[[positions[day] for day in dates[1:]]]
    future = (values / default_numeraires[None, :, :, None]).astype("float32")
    stored = np.zeros((len(ids), samples, len(dates), 2), dtype=np.float32)
    stored[:, :, 1:, :] = future.transpose(0, 2, 1, 3)
    assembly.assert_sources_unchanged()
    return NativeMporFlowDepths(ids, dates, cube.identity,
                               NativeStoredFloat32Array.from_values(
                                   stored, stored.shape, name="producer flow depths"),
                               paired=paired is not None)


def gap_cashflows_from_signed_depths(flows, mode):
    if mode not in {"BothPay", "NonePay", "WePay", "TheyPay"}:
        raise UnsupportedInputError("unsupported MPOR payment mode")
    if mode == "BothPay":
        return None
    if flows is None:
        raise UnsupportedInputError("MPOR payment modes require a saved positive and negative flow cube")
    # ORE nets each stored flow direction independently, then applies the
    # payment policy. Amounts are already deflated in the source transport.
    net = np.sum(flows, axis=0, dtype=float)
    if mode == "WePay":
        return net[..., 0].T
    if mode == "TheyPay":
        return net[..., 1].T
    return (net[..., 0] + net[..., 1]).T
