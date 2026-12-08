"""Compose immutable per-product source marks on an exact shared path identity."""
from __future__ import annotations

from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings, price_lgm_swap_path_marks


def merge_exposure_partition_marks(run, trade_ids: tuple[str, ...],
                                   partitions: tuple[ExposureLinearPortfolioMarks, ...]):
    """Reject partial, duplicate or cross-path component marks before netting."""
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    identity = market.paths.identity
    dates = market.paths.grid.calendar_dates
    fingerprint = market.paths.model_spec_fingerprint
    result, maturities = {}, {}
    for part in partitions:
        if (part.identity != identity or part.dates != dates
                or part.model_spec_fingerprint != fingerprint
                or set(part) & set(result)):
            raise UnsupportedInputError("portfolio partitions do not share exact source scenario identity")
        result.update(part.values_by_trade)
        maturities.update(part.maturity_by_trade)
    if not trade_ids or len(trade_ids)!=len(set(trade_ids)) or set(result)!=set(trade_ids):
        raise UnsupportedInputError("portfolio partitions must price every assigned source trade exactly once")
    if any(maturity <= assembly.asof for maturity in maturities.values()):
        raise UnsupportedInputError("shared active portfolio requires future trade maturities")
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks({key:result[key] for key in trade_ids},
        {key:maturities[key] for key in trade_ids},dates,identity,fingerprint)


def price_exposure_term_swap_marks(run, source: OreTermSwapPortfolio):
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    if (source.conventions_sha256 != assembly.source_sha256["conventionsFile"]
            or any(assembly.source_sha256.get(key) != value for key,value in source.source_sha256)):
        raise UnsupportedInputError("term swap marks differ from calibrated source")
    active = tuple(flow for flow in source.cashflows if flow.index is not None and flow.pay_date > assembly.asof)
    local = price_lgm_swap_path_marks(build_lgm_swap_path_bindings(
        source.cashflows, market,
        ibor_indices={flow.index:source.ibor_indices[flow.index] for flow in active},
        fixing_days_by_leg={(flow.trade_id,flow.leg_no):source.fixing_days_by_leg[flow.trade_id,flow.leg_no]
                            for flow in active},
        observed_fixings=source.observed_fixings))
    maturities = {trade.trade_id:max(flow.pay_date for flow in source.cashflows if flow.trade_id==trade.trade_id)
                  for trade in source.trades}
    return ExposureLinearPortfolioMarks(local.marks,maturities,local.dates,local.identity,local.model_spec_fingerprint)
