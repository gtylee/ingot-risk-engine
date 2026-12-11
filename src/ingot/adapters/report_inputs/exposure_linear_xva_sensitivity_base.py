"""Build the ordinary XVA base needed by an active XVA sensitivity request."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import ExposureLinearLgmXvaRun


def build_classic_xva_sensitivity_base(
    ore_xml: str | Path, *, path_count: int | None = None,
    calibrated_source: ExposureLinearCalibratedRun | None = None,
    credit_curve_overrides: Mapping[str, object] | None = None,
    credit_survival_overrides: Mapping[str, tuple[float, ...]] | None = None,
    include_closeout_marks: bool = True,
) -> ExposureLinearLgmXvaRun:
    """Price ordinary inactive-CSA XVA settings as the sensitivity base.

    Scenario evaluators may omit paired closeout marks when their only
    consumer is static CVA; the default preserves ordinary publication.
    """
    from ingot.adapters.report_inputs.exposure_linear_lgm_xva import (
        build_original_exposure_linear_lgm_xva,
    )
    return build_original_exposure_linear_lgm_xva(
        ore_xml, path_count=path_count, allow_sensitivity_base=True,
        calibrated_source=calibrated_source,
        credit_curve_overrides=credit_curve_overrides,
        credit_survival_overrides=credit_survival_overrides,
        include_closeout_marks=include_closeout_marks,
    )
