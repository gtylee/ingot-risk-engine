"""Compatibility facade for bounded stochastic source CCS path valuation."""
from ingot.scenario_pricing.exposure_ccs_path_types import (
    ExposureCCSPathError, CCSCashflowPathLedger, ExposureCCSPathValues,
    _path_arrays_fingerprint)
from ingot.scenario_pricing.exposure_ccs_path_source import (
    _qd, _py, _index, _source_fixings, _build_spec, _validate)
from ingot.scenario_pricing.exposure_ccs_path_kernel import (
    _projection_rate_terms, _MomentCache, _event_rate, _fx_reset_adjustments)
from ingot.scenario_pricing.exposure_ccs_path_pricing import price_exposure_ccs_paths
