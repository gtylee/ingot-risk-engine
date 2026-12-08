"""Bind original CCS time-zero pricing to calibrated, source-selected LGM paths.

This is a marks checkpoint only. The pinned CCS path-pricing and closeout
contracts require DOMESTIC_BANK_ACCOUNT paths; ORE Exposure selects LGM.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    OreExposureGeneratedPaths,
)
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow, price_original_exposure_ccs,
)
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import ScenarioIdentity


_LIMITATIONS = (
    "only deterministic as-of EUR NPVs and the source cashflow ledger are attached",
    "no pathwise CCS marks, exposure cube, netting, collateral, credit, CVA or DVA",
    "the source LGM measure is not converted to DOMESTIC_BANK_ACCOUNT",
)


@dataclass(frozen=True, slots=True)
class ExposureCCSLgmMarksCheckpoint:
    """As-of CCS marks and flow state bound to one nine-factor LGM run.

    This type deliberately cannot stand in for raw pathwise marks or a closeout
    input. Its NPVs are deterministic as-of prices; its paths retain ORE's LGM
    identity and are carried only as lineage.
    """

    asof_npv_base: Mapping[str, float]
    cashflow_ledger: tuple[CCSValuedFlow, ...]
    identity: ScenarioIdentity
    factor_order: tuple[str, ...]
    model_spec_fingerprint: str
    source_sha256: tuple[tuple[str, str], ...]
    max_forward_rate_residual: float
    limitations: tuple[str, ...] = _LIMITATIONS
    scope: str = "original_exposure_ccs_lgm_asof_marks_checkpoint_only"

    def __post_init__(self) -> None:
        npvs = dict(self.asof_npv_base)
        factors = tuple(self.factor_order)
        flows = tuple(self.cashflow_ledger)
        hashes = tuple(self.source_sha256)
        if (not npvs or any(not key or not isfinite(value) for key, value in npvs.items())
                or not flows or any(flow.trade_id not in npvs for flow in flows)
                or self.identity.measure != "LGM"
                or self.identity.base_currency != self.identity.measure_currency
                or not factors or factors[0] != f"IR:{self.identity.base_currency}"
                or not self.model_spec_fingerprint
                or not isfinite(self.max_forward_rate_residual)
                or self.max_forward_rate_residual < 0
                or not hashes or len({name for name, _ in hashes}) != len(hashes)
                or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                       for _, value in hashes)):
            raise ValueError("CCS LGM checkpoint requires bound as-of marks, flows and source identity")
        object.__setattr__(self, "asof_npv_base", MappingProxyType(npvs))
        object.__setattr__(self, "cashflow_ledger", flows)
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "limitations", tuple(self.limitations))


def build_original_exposure_ccs_lgm_marks_checkpoint(
    assembly: ExposureMarketAssembly,
    calibrated_paths: OreExposureGeneratedPaths,
) -> ExposureCCSLgmMarksCheckpoint:
    """Price original CCS as of valuation date and bind it to calibrated paths.

    The raw CCS source diagnostic resolves historical fixings, future reset FX
    forwards and signed coupon/principal flows. It does not value those flows
    pathwise. The returned checkpoint therefore cannot be sent to exposure or
    closeout aggregation.
    """
    if (not isinstance(assembly, ExposureMarketAssembly)
            or not isinstance(calibrated_paths, OreExposureGeneratedPaths)):
        raise TypeError("resolved Exposure market and calibrated CCS paths are required")
    ccs_market = assembly.ccs_calibration_market
    if ccs_market is None:
        raise UnsupportedInputError("selected Exposure market lacks the CCS calibration source")
    assembly.assert_sources_unchanged()
    paths = calibrated_paths.scenarios
    expected_order = assembly.simulation_source.factor_order
    if (calibrated_paths.factor_order != expected_order
            or ccs_market.requests.factor_order != expected_order
            or paths.measure != "LGM" or paths.identity.measure != "LGM"
            or paths.grid.calendar_dates[0] != assembly.asof
            or paths.identity.clock_reference_date != assembly.asof
            or paths.base_currency != paths.measure_currency
            or expected_order[0] != f"IR:{paths.measure_currency}"):
        raise UnsupportedInputError(
            "CCS checkpoint requires the exact source-selected LGM factor and clock identity")
    expected_roles = {
        name: role.selector.selected_configuration
        for name, role in assembly.roles.items()
    }
    if dict(calibrated_paths.market_role_configurations) != expected_roles:
        raise UnsupportedInputError("calibrated paths differ from the selected Exposure market roles")
    if any(np.any(values[0] != 0) for values in paths.rate_states.values()):
        raise UnsupportedInputError("source LGM rate states must begin at zero")
    if any(not np.allclose(values[0], 1.0, rtol=0, atol=1e-12)
           for values in paths.numeraires.values()):
        raise UnsupportedInputError("source LGM numeraires must retain their normalized time-zero values")
    for binding in calibrated_paths.fx_spot_bindings:
        spot = assembly.available_fx_spots.get(binding.source_reference)
        if spot is None:
            selected = ccs_market.fx_spots.get(binding.source_reference)
            if selected is None:
                raise UnsupportedInputError(
                    f"calibrated path source FX spot is unavailable: {binding.source_reference}")
            spot = selected.value
        expected_spot = 1.0 / spot if binding.invert_source_quote else spot
        observed = paths.fx_spots.get(binding.model_pair)
        if (observed is None or not np.allclose(
                observed[0], expected_spot, rtol=0, atol=1e-12)):
            raise UnsupportedInputError(
                f"calibrated path time-zero FX differs from source: {binding.source_reference}")

    path_hashes = dict(calibrated_paths.source_sha256)
    for name, digest in assembly.source_sha256.items():
        if path_hashes.get(f"market:{name}") != digest:
            raise UnsupportedInputError(f"calibrated paths do not contain selected market source {name}")
    diagnostic = price_original_exposure_ccs(assembly.entrypoint, market=assembly)
    for name, digest in assembly.source_sha256.items():
        if diagnostic.source_sha256.get(name) != digest:
            raise UnsupportedInputError(f"CCS as-of pricing source differs from selected market {name}")
    return ExposureCCSLgmMarksCheckpoint(
        diagnostic.npv_base, diagnostic.flows, paths.identity,
        calibrated_paths.factor_order, paths.model_spec_fingerprint,
        tuple(sorted({**diagnostic.source_sha256,
                      **{f"path:{name}": value for name, value in path_hashes.items()}}.items())),
        diagnostic.max_forward_rate_residual,
    )


__all__ = [
    "ExposureCCSLgmMarksCheckpoint", "build_original_exposure_ccs_lgm_marks_checkpoint",
]
