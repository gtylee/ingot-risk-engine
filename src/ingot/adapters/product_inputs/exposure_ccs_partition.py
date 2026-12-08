"""Resolve cross-currency swap subsets without rewriting the source portfolio."""
from __future__ import annotations

from ingot.adapters.product_inputs.exposure_trade_partition import (
    require_exposure_engine, source_trade_nodes,
)
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.errors import UnsupportedInputError
from ingot.products.ccs import CCSContractBook


def compile_exposure_ccs_partition(assembly, trade_ids: tuple[str, ...]) -> CCSContractBook:
    """Compile the selected source contract IDs and verify full-file lineage."""
    source_trade_nodes(assembly, trade_ids, "Swap")
    require_exposure_engine(assembly, "CrossCurrencySwap", "DiscountedCashflows",
                            "DiscountingCrossCurrencySwapEngine")
    book = compile_exposure_ccs(assembly.source_files["portfolioFile"].read_bytes(),
        assembly.source_files["conventionsFile"].read_bytes(), trade_ids=trade_ids)
    if (book.source_sha256 != assembly.source_sha256["portfolioFile"]
            or book.fx_convention_sha256 != assembly.source_sha256["conventionsFile"]
            or {contract.trade_id for contract in book.contracts} != set(trade_ids)):
        raise UnsupportedInputError("CCS partition differs from selected original source")
    assembly.assert_sources_unchanged()
    return book
