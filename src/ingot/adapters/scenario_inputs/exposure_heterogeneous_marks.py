"""Generic active rates/FX source portfolio dispatch on one calibrated path set."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio,
)
from ingot.adapters.product_inputs.exposure_ccs_partition import compile_exposure_ccs_partition
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import price_exposure_ccs_partition
from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_exposure_capfloor_partition
from ingot.adapters.product_inputs.exposure_fx_forward_partition import compile_exposure_fx_forward_partition
from ingot.adapters.product_inputs.exposure_term_swap_partition import compile_exposure_term_swap_partition
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_capfloor_partition_marks import price_exposure_capfloor_partition
from ingot.adapters.scenario_inputs.exposure_portfolio_mark_composition import (
    merge_exposure_partition_marks, price_exposure_term_swap_marks,
)
from ingot.adapters.scenario_inputs.exposure_linear_lgm_fra import price_exposure_lgm_fra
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


def price_exposure_heterogeneous_marks(run) -> ExposureLinearPortfolioMarks:
    """Produce complete supported active marks; never drop unsupported trades."""
    selection = partition_exposure_portfolio(run.assembly)
    unsupported = selection.kinds-set(_DISPATCH)
    if unsupported:
        raise UnsupportedInputError("unsupported heterogeneous mark families: "+
                                    ", ".join(sorted(kind.value for kind in unsupported)))
    partitions = tuple(pricer(run, selection.select(kind))
        for kind,pricer in _DISPATCH.items() if kind in selection.kinds)
    return merge_exposure_partition_marks(run,selection.trade_ids,partitions)
