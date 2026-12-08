"""Source-selected ordinary term swaps within a calibrated portfolio."""
from __future__ import annotations

from dataclasses import replace

from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.exposure_trade_partition import require_exposure_engine
from ingot.adapters.product_inputs.ore_term_swaps import (
    OreTermSwapPortfolio, compile_ore_term_swap_portfolio,
)
from ingot.errors import UnsupportedInputError


def compile_exposure_term_swap_partition(assembly, trade_ids: tuple[str, ...]) -> OreTermSwapPortfolio:
    """Bind selected same-currency fixed/Ibor contracts and source history."""
    assembly.assert_sources_unchanged()
    validate_standard_index_conventions(assembly, lane="term IRS lane")
    require_exposure_engine(assembly, "Swap", "DiscountedCashflows", "DiscountingSwapEngine")
    source = compile_ore_term_swap_portfolio(
        assembly.source_files["portfolioFile"], assembly.source_files["fixingDataFile"], assembly.asof,
        conventions_file=assembly.source_files["conventionsFile"], trade_ids=trade_ids)
    if (source.conventions_sha256 != assembly.source_sha256["conventionsFile"]
            or any(assembly.source_sha256.get(key) != value for key, value in source.source_sha256)
            or {item.trade_id for item in source.trades} != set(trade_ids)):
        raise UnsupportedInputError("source term swap partition identity differs")
    result = replace(source, observed_fixings={
        key: value for key, value in load_exposure_fixings(assembly).items()
        if key[0] in source.ibor_indices})
    assembly.assert_sources_unchanged()
    return result
