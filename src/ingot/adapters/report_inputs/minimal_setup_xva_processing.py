"""Source-entrypoint orchestration for MinimalSetup XVA post-processing."""
from __future__ import annotations

from ingot.adapters.report_inputs.minimal_setup_xva_cube import (
    _path_cube_sha256, _source_discounted_cube)
from ingot.adapters.report_inputs.minimal_setup_xva_reporting import (
    MinimalSetupXvaOutput, _postprocess_components)
from ingot.adapters.report_inputs.minimal_setup_xva_source import (
    ASOF, MINIMAL_SETUP_SOURCE, MinimalSetupCreditCurves, MinimalSetupDiscountFactors)

def postprocess_minimal_setup(run: "MinimalSetupSwapXvaDiagnostic") -> MinimalSetupXvaOutput:
    """Emit MinimalSetup reports from the exact source-bound INGOT path run.

    The run result is the only public input. Credit and discount arrays are
    sampled from its independently source-built PythonORE closure, and the
    path cube is derived from its source pricing marks and matching numeraires.
    The source has inactive CSA and zero MPOR, so closeout uses same-date marks.
    Although ``dva=N``, source ORE emits DVA when ``dvaName=BANK`` is selected.
    """
    from ingot.adapters.scenario_inputs.minimal_setup_xva import MinimalSetupSwapXvaDiagnostic

    if not isinstance(run, MinimalSetupSwapXvaDiagnostic):
        raise TypeError("MinimalSetup post-processing requires MinimalSetupSwapXvaDiagnostic")
    source = MINIMAL_SETUP_SOURCE
    dates = (ASOF, *run.observation_dates)
    if dates[-1] != max(dates) or any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError("MinimalSetup observation dates must be strictly increasing")
    credit = MinimalSetupCreditCurves(run.credit_market, dates, source)
    discount = MinimalSetupDiscountFactors(run.credit_market, dates, source)
    cube = _source_discounted_cube(run, source)
    return _postprocess_components(
        cube, credit.values, discount.dates, discount.values, source=source,
        path_cube_sha256=_path_cube_sha256(cube),
        credit_market_sha256=credit.market_sha256,
        credit_market_input_sha256=run.credit_market.source_hashes,
        run_id=run.paths.identity.run_id,
        simulation_t0_npv=float(run.values.marks_eur[0, 0]),
    )
