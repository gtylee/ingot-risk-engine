"""One calibrated swap valuation and deflated source cube, independently of CSA or credit."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import generate_exposure_ccs_calibrated_run
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import price_portfolio_marks, portfolio_raw_cube
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import deflate_marks, numeraire_paths_from_scenario


def store_native_swap_cube(discounted_cube):
    """ORE FloatNPVCube stores every deflated mark, including time zero, as float32."""
    return replace(discounted_cube, values=np.asarray(discounted_cube.values, dtype=np.float32))


def build_calibrated_swap_marks(assembly, book):
    """Resolve one configured full LGM model for all source swaps; no netting or credit logic."""
    assembly.assert_sources_unchanged()
    load_exposure_fixings(assembly)
    ccs_market = assembly.ccs_calibration_market
    if ccs_market is None:
        raise UnsupportedInputError("selected CCS source has no calibrated market closure")
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=ccs_market, role=assembly.roles["lgmcalibration"].selector,
        source_files=assembly.source_files,
    )
    ir_results = {name: fit_exposure_ccs_ir_basket(basket)
                  for name, basket in ir_inputs.baskets.items()}
    if any(not result.success for result in ir_results.values()):
        raise UnsupportedInputError("one or more source-selected CCS IR baskets did not fit")
    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=ccs_market, source_files=assembly.source_files,
        ir_inputs=ir_inputs, ir_results=ir_results,
    )
    fx_results = {name: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
                  for name, basket in fx_inputs.baskets.items()}
    if not fx_results or any(not result.sigma_values for result in fx_results.values()):
        raise UnsupportedInputError("one or more source-selected CCS FX baskets did not fit")
    market_run = generate_exposure_ccs_calibrated_run(
        assembly, ir_inputs, ir_results, fx_results, path_count=None,
    )
    scenarios = market_run.generated_paths.scenarios
    source_model = parse_ore_simulation_model(
        assembly.source_files["simulationFile"].read_bytes())
    configured_samples = source_model.process.samples
    if len(scenarios.path_ids) != configured_samples:
        raise UnsupportedInputError("generated CCS path count differs from simulation.xml Samples")
    if (scenarios.path_ids != tuple(range(configured_samples))
            or market_run.generated_paths.stream_seed != source_model.process.seed
            or scenarios.grid.calendar_dates[0] != assembly.asof
            or scenarios.measure != "LGM"):
        raise UnsupportedInputError("generated CCS paths differ from the configured ORE path identity")
    raw_marks = price_portfolio_marks(assembly, market_run, book)
    raw_cube = portfolio_raw_cube(raw_marks, book)
    for index, _trade in enumerate(raw_cube.trade_ids):
        t0 = np.asarray(raw_cube.marks[index], dtype=float)[:, 0]
        if not np.allclose(t0, t0[0], rtol=0.0, atol=1e-8):
            raise UnsupportedInputError("CCS time-zero NPV must be path-independent")
    numeraires = numeraire_paths_from_scenario(scenarios, scenarios.measure_currency)
    discounted_cube = deflate_marks(raw_cube, numeraires)
    for trade, values in raw_marks.items():
        observed = np.vstack([market_run.pricing_market.deflate(values[row], day)
                              for row, day in enumerate(raw_marks.dates)])
        cube_values = np.asarray(discounted_cube.values[raw_cube.trade_ids.index(trade)], dtype=float).T
        if not np.array_equal(observed, cube_values):
            raise UnsupportedInputError("generic exposure deflation differs from the bound native LGM numeraire")
    # Pinned NPVCalculator::npv divides NPV*FX by the numeraire before
    # storing it. ORE's rawcube report is a dump of that deflated cube;
    # ExposureCalculator reads its default values directly.
    stored = store_native_swap_cube(discounted_cube)
    assembly.assert_sources_unchanged()
    return market_run, raw_marks, raw_cube, stored
