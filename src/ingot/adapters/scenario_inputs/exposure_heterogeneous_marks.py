"""Generic active rates/FX source portfolio dispatch on one calibrated path set."""
from __future__ import annotations

import numpy as np

from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio,
)
from ingot.adapters.product_inputs.exposure_ccs_partition import compile_exposure_ccs_partition
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import (
    price_exposure_ccs_partition, source_bound_ccs_path_bindings,
)
from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_exposure_capfloor_partition
from ingot.adapters.product_inputs.exposure_fx_forward_partition import compile_exposure_fx_forward_partition
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_capfloor_partition_marks import (
    price_exposure_capfloor_partition, price_exposure_capfloor_sticky_date_closeout_marks,
)
from ingot.adapters.scenario_inputs.exposure_portfolio_mark_composition import (
    merge_exposure_partition_marks, price_exposure_term_swap_marks,
)
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings
from ingot.scenario_pricing.lgm_sticky_swap_paths import price_lgm_swap_path_marks_sticky_date
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_sticky_date_closeout_marks
from ingot.scenario_pricing.lgm_sticky_swap_paths import LgmStickyDateScenarioView
from ingot.adapters.scenario_inputs.exposure_linear_lgm_fra import price_exposure_lgm_fra
from ingot.adapters.scenario_inputs.exposure_linear_lgm_fra import price_exposure_fra_sticky_date_closeout_marks
from ingot.adapters.scenario_inputs.exposure_observation_exercise_partition import (
    price_observation_exercise_partition,
)
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward


def _fx_forward_marks(run, trade_ids):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    book = compile_exposure_fx_forward_partition(assembly, trade_ids)
    return ExposureLinearPortfolioMarks(
        {trade.trade_id:price_lgm_fx_forward(trade, book.settlement_dates[trade.trade_id], market)
         for trade in book.trades}, book.settlement_dates,
        market.paths.grid.calendar_dates,market.paths.identity,market.paths.model_spec_fingerprint)


def _capfloor_marks(run, trade_ids):
    return price_exposure_capfloor_partition(run,compile_exposure_capfloor_partition(run.assembly,trade_ids))


def _term_swap_marks(run, trade_ids):
    return price_exposure_term_swap_marks(run,compile_exposure_term_swap_partition(run.assembly,trade_ids))


def _ccs_marks(run, trade_ids):
    return price_exposure_ccs_partition(run.assembly,run.calibrated_run,
                                        compile_exposure_ccs_partition(run.assembly,trade_ids))


# Independent source family adapters consume the SAME already-resolved
# market and scenario object. No product can reassemble a different book.
_DISPATCH = {
    ExposureTradeKind.TERM_SWAP:_term_swap_marks,
    ExposureTradeKind.CCS:_ccs_marks,
    ExposureTradeKind.FX_FORWARD:_fx_forward_marks,
    ExposureTradeKind.CAPFLOOR:_capfloor_marks,
    ExposureTradeKind.FRA:price_exposure_lgm_fra,
    ExposureTradeKind.OVERNIGHT_SWAP:price_exposure_lgm_fra,
    ExposureTradeKind.FIXED_SWAP:price_exposure_lgm_fra,
}


def price_exposure_heterogeneous_marks(
    run, *, equity_marks: ExposureLinearPortfolioMarks | None = None,
) -> ExposureLinearPortfolioMarks:
    """Produce complete supported active marks; never drop unsupported trades."""
    selection = partition_exposure_portfolio(run.assembly)
    equity_kinds = {ExposureTradeKind.EQUITY_FORWARD, ExposureTradeKind.EQUITY_OPTION}
    dispatch_keys = set(_DISPATCH) | (equity_kinds if equity_marks is not None else set())
    unsupported = selection.kinds-dispatch_keys
    if equity_marks is not None and set(equity_marks) != {
            key for key, kind in selection.ordered if kind in equity_kinds}:
        raise UnsupportedInputError("equity marks differ from their assigned source trade partition")
    if unsupported:
        raise UnsupportedInputError("unsupported heterogeneous mark families: "+
                                    ", ".join(sorted(kind.value for kind in unsupported)))
    partitions = tuple(pricer(run, selection.select(kind))
        for kind,pricer in _DISPATCH.items() if kind in selection.kinds)
    if equity_marks is not None:
        partitions += (equity_marks,)
    return merge_exposure_partition_marks(run,selection.trade_ids,partitions)


def price_exposure_heterogeneous_closeout_marks(run, trade_ids: tuple[str, ...]):
    """Independently price selected StickyDate closeout marks.

    The returned values retain the ordinary full path grid. Pair provenance
    tells callers which closeout row is paired with each default valuation
    row. Other product families fail closed until their closeout-state pricers
    have independent native parity evidence.
    """
    if not trade_ids or len(set(trade_ids)) != len(trade_ids):
        raise ValueError("closeout pricing requires unique selected trade IDs")
    selection = partition_exposure_portfolio(run.assembly)
    if not set(trade_ids) <= set(selection.trade_ids):
        raise UnsupportedInputError("closeout selection contains trades outside the source portfolio")
    kind_by_trade = dict(selection.ordered)
    supported={ExposureTradeKind.TERM_SWAP,ExposureTradeKind.CCS,
               ExposureTradeKind.FX_FORWARD,ExposureTradeKind.FRA,ExposureTradeKind.CAPFLOOR}
    if not {kind_by_trade[trade_id] for trade_id in trade_ids} <= supported:
        raise UnsupportedInputError(
            "independent StickyDate closeout pricing does not support every selected product")
    closeout_grid = run.calibrated_run.generated_paths.closeout_grid
    if closeout_grid is None or closeout_grid.mode != "StickyDate":
        raise UnsupportedInputError("source simulation must provide a StickyDate closeout grid")
    market = run.calibrated_run.pricing_market
    values,maturities={},{}
    term_ids=tuple(tid for tid in trade_ids if kind_by_trade[tid] is ExposureTradeKind.TERM_SWAP)
    if term_ids:
        source = compile_exposure_term_swap_partition(run.assembly, term_ids)
        active = tuple(flow for flow in source.cashflows
                       if flow.index is not None and flow.pay_date > run.assembly.asof)
        bindings = build_lgm_swap_path_bindings(
            source.cashflows, market,
            ibor_indices={flow.index: source.ibor_indices[flow.index] for flow in active},
            fixing_days_by_leg={(flow.trade_id, flow.leg_no):
                source.fixing_days_by_leg[flow.trade_id, flow.leg_no] for flow in active},
            observed_fixings=source.observed_fixings)
        local = price_lgm_swap_path_marks_sticky_date(bindings, closeout_grid)
        values.update(local.marks)
        maturities.update({trade.trade_id: max(flow.pay_date for flow in source.cashflows
            if flow.trade_id == trade.trade_id) for trade in source.trades})
    ccs_ids=tuple(tid for tid in trade_ids if kind_by_trade[tid] is ExposureTradeKind.CCS)
    if ccs_ids:
        book=compile_exposure_ccs_partition(run.assembly,ccs_ids)
        bindings=source_bound_ccs_path_bindings(run.assembly,run.calibrated_run,book)
        local=price_ccs_lgm_sticky_date_closeout_marks(bindings,closeout_grid)
        values.update(local.marks)
        maturities.update({contract.trade_id:max(flow.payment_date for flow in
            (*contract.coupons,*contract.principal_events)) for contract in book.contracts})
    fx_ids=tuple(tid for tid in trade_ids if kind_by_trade[tid] is ExposureTradeKind.FX_FORWARD)
    if fx_ids:
        book=compile_exposure_fx_forward_partition(run.assembly,fx_ids)
        path_dates=market.paths.grid.calendar_dates
        row_by_date={day:row for row,day in enumerate(path_dates)}
        for trade in book.trades:
            settlement=book.settlement_dates[trade.trade_id]
            result=np.zeros((len(path_dates),len(market.paths.path_ids)),dtype=float)
            for default_date,closeout_date in closeout_grid.valuation_to_close_out:
                if settlement<=default_date:
                    continue
                result[row_by_date[closeout_date]]=(
                    LgmStickyDateScenarioView(market,closeout_date).cashflow_mark(
                        trade.bought_currency,trade.bought_amount,default_date,settlement)
                    -LgmStickyDateScenarioView(market,closeout_date).cashflow_mark(
                        trade.sold_currency,trade.sold_amount,default_date,settlement))
            values[trade.trade_id]=result
            maturities[trade.trade_id]=settlement
    fra_ids=tuple(tid for tid in trade_ids if kind_by_trade[tid] is ExposureTradeKind.FRA)
    if fra_ids:
        local=price_exposure_fra_sticky_date_closeout_marks(run,fra_ids,closeout_grid)
        values.update(local.values_by_trade)
        maturities.update(local.maturity_by_trade)
    option_ids=tuple(tid for tid in trade_ids if kind_by_trade[tid] is ExposureTradeKind.CAPFLOOR)
    if option_ids:
        book=compile_exposure_capfloor_partition(run.assembly,option_ids)
        local=price_exposure_capfloor_sticky_date_closeout_marks(run,book,closeout_grid)
        values.update(local.values_by_trade)
        maturities.update(local.maturity_by_trade)
    if set(values)!=set(trade_ids):
        raise UnsupportedInputError("independent StickyDate closeout marks missed selected trades")
    run.assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(values,maturities,market.paths.grid.calendar_dates,
        market.paths.identity,market.paths.model_spec_fingerprint), closeout_grid.valuation_to_close_out
