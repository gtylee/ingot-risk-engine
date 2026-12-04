"""Independent, input-only fast validation contracts and analytic kernels.

This package is kept outside INGOT's valuation/runtime imports.
"""
from .core import (
    CaseSpec, CapabilityResult, EngineSpec, MetricComparison, Provenance,
    TimingResult, Status, compare_numeric, h_function, zeta_function,
    bond_price, numeraire, fx_forward, seeded_lgm_paths,
    source_hash, sha256_file, record_dict, write_json,
)

__all__ = ["CaseSpec", "CapabilityResult", "EngineSpec", "MetricComparison",
           "Provenance", "TimingResult", "Status", "compare_numeric",
           "h_function", "zeta_function", "bond_price", "numeraire",
           "fx_forward", "seeded_lgm_paths", "source_hash", "sha256_file",
           "record_dict", "write_json"]
