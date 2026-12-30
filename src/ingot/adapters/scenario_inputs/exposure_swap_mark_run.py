"""One calibrated swap valuation and deflated source cube, independently of CSA or credit."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    generate_exposure_ccs_calibrated_run, iter_exposure_ccs_calibrated_runs,
)
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import price_portfolio_marks
from ingot.adapters.scenario_inputs.exposure_swap_path_batches import (
    default_swap_path_batch_size, price_batched_swap_marks, price_batched_paired_swap_marks,
)
from ingot.errors import UnsupportedCcsPaymentControlError, UnsupportedInputError
from ingot.exposure.array_storage import NativeStoredFloat32Array


def store_native_swap_cube(discounted_cube):
    """ORE FloatNPVCube stores every deflated mark, including time zero, as float32."""
    values = np.asarray(discounted_cube.values, dtype=np.float32)
    return replace(discounted_cube, values=NativeStoredFloat32Array.from_values(
        values, values.shape, name="native stored marks"))


def build_calibrated_swap_marks(assembly, book, *, path_batch_size: int | None = None,
                                scenario_backend: str = "numpy", include_payment_date: bool = False,
                                paired_actual_date: bool = False, paired_sticky_date: bool = False):
    """Resolve one configured full LGM model for all source swaps; no netting or credit logic."""
    market_run, price, batch_size = _calibrated_swap_pricing(
        assembly, book, path_batch_size=path_batch_size, scenario_backend=scenario_backend,
        include_payment_date=include_payment_date, paired_actual_date=paired_actual_date,
        paired_sticky_date=paired_sticky_date)
    raw_marks, raw_cube, stored = price_batched_swap_marks(
        assembly, market_run, book, path_batch_size=batch_size, price=price)
    assembly.assert_sources_unchanged()
    return market_run, raw_marks, raw_cube, stored


def build_calibrated_paired_swap_marks(assembly, book, *, path_batch_size: int | None = None):
    """ActualDate source transport: never materialise public full union cubes."""
    market_run, price, batch_size = _calibrated_swap_pricing(
        assembly, book, path_batch_size=path_batch_size, paired_actual_date=True)
    default, closeout = price_batched_paired_swap_marks(
        assembly, market_run, book, path_batch_size=batch_size, price=price)
    assembly.assert_sources_unchanged()
    return market_run, default, closeout


def _calibrated_swap_pricing(assembly, book, *, path_batch_size=None,
                              scenario_backend="numpy", include_payment_date=False,
                              paired_actual_date=False, paired_sticky_date=False):
    if path_batch_size is not None and (type(path_batch_size) is not int or path_batch_size <= 0):
        raise ValueError("path batch size must be a positive integer")
    if scenario_backend not in {"numpy", "torch-cpu"}:
        raise UnsupportedInputError("scenario backend must be numpy or torch-cpu")
    if paired_actual_date and paired_sticky_date:
        raise ValueError("paired closeout modes are exclusive")
    if (paired_actual_date or paired_sticky_date) and (scenario_backend != "numpy" or include_payment_date):
        raise UnsupportedInputError("paired CCS marks require NumPy and default payment-date treatment")
    if include_payment_date and any(
            any(coupon.payment_date == assembly.asof for coupon in contract.coupons)
            or any(event.payment_date == assembly.asof and event.reset_notional is not None
                   for event in contract.principal_events)
            for contract in book.cross_currency.contracts):
        raise UnsupportedCcsPaymentControlError(
            "CCS coupons and resetting principal on the valuation date are unverified")
    price = (partial(price_portfolio_marks, include_payment_date=True)
             if include_payment_date else price_portfolio_marks)
    if scenario_backend == "torch-cpu":
        if include_payment_date:
            raise UnsupportedCcsPaymentControlError("CCS payment-date inclusion is unverified on Torch")
        # Explicit opt-in, never load Torch on the default ORE route.
        from ingot.numerical.backend import NumericalBackend
        NumericalBackend.torch("cpu")
        from ingot.adapters.scenario_inputs.ore_torch_swap_plan import price_torch_ore_swap_marks
        price = price_torch_ore_swap_marks
    ir_inputs, ir_results, fx_results = _calibrate_swap_source(assembly)
    market_run = generate_exposure_ccs_calibrated_run(
        assembly, ir_inputs, ir_results, fx_results, path_count=None,
    )
    closeout = market_run.generated_paths.closeout_grid
    scenarios = market_run.generated_paths.scenarios
    # Keep ordinary source XVA fail-closed. Its existing single-depth layout
    # cannot distinguish default rows from the paired union-grid fixings.
    if not (paired_actual_date or paired_sticky_date) and closeout is not None:
        raise UnsupportedInputError("paired close-out grids are unsupported for source CCS XVA")
    if paired_sticky_date and (
            closeout is None or closeout.mode != "StickyDate"
            or (closeout.lag.amount, closeout.lag.unit) != (2, "W")):
        raise UnsupportedInputError("paired CCS marks require a StickyDate two-week grid")
    if paired_actual_date:
        if (closeout is None or closeout.mode != "ActualDate"
                or closeout.lag.unit != "W" or closeout.lag.amount not in (1, 2, 3)):
            raise UnsupportedInputError("paired CCS marks require a supported ActualDate weekly grid")
        # ActualDate advances market evaluation and fixes coupons at all
        # simulated union-grid dates, including closeouts. StickyDate uses
        # a separate frozen-clock pricer and cannot take this route.
        market_run = replace(market_run, pricing_market=replace(
            market_run.pricing_market, fixing_update_dates=scenarios.grid.calendar_dates))
    if include_payment_date and book.ordinary is not None:
        grid = set(scenarios.grid.calendar_dates)
        if any(flow.pay_date in grid for flow in book.ordinary.cashflows):
            raise UnsupportedCcsPaymentControlError(
                "same-currency payments on the CCS exposure grid are unverified")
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
    batch_size = (default_swap_path_batch_size(len(book.trade_ids), len(scenarios.grid.calendar_dates))
                  if path_batch_size is None else path_batch_size)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("path batch size must be a positive integer")
    return market_run, price, batch_size


def _calibrate_swap_source(assembly):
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
        available_curves=assembly.available_curves,
    )
    fx_results = {name: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
                  for name, basket in fx_inputs.baskets.items()}
    if not fx_results or any(not result.sigma_values for result in fx_results.values()):
        raise UnsupportedInputError("one or more source-selected CCS FX baskets did not fit")
    return ir_inputs, ir_results, fx_results


def iter_calibrated_actual_date_runs(assembly, *, path_batch_size):
    """Produce real source-calibrated slabs, never a full union path population."""
    if type(path_batch_size) is not int or path_batch_size <= 0:
        raise ValueError("path batch size must be positive")
    ir_inputs, ir_results, fx_results = _calibrate_swap_source(assembly)
    source_model = parse_ore_simulation_model(assembly.source_files["simulationFile"].read_bytes())
    expected = tuple(range(source_model.process.samples))
    offset = 0
    for run in iter_exposure_ccs_calibrated_runs(
            assembly, ir_inputs, ir_results, fx_results, path_batch_size=path_batch_size):
        generated = run.generated_paths
        paths, closeout = generated.scenarios, generated.closeout_grid
        stop = offset + len(paths.path_ids)
        if (closeout is None or closeout.mode != "ActualDate"
                or closeout.lag.unit != "W" or closeout.lag.amount not in (1, 2, 3)
                or paths.path_ids != expected[offset:stop]
                or generated.stream_seed != source_model.process.seed
                or paths.grid.calendar_dates[0] != assembly.asof or paths.measure != "LGM"):
            raise UnsupportedInputError("generated CCS slab differs from configured ActualDate source")
        if run.pricing_market.fixing_update_dates != paths.grid.calendar_dates:
            raise UnsupportedInputError("forward ActualDate pricing market lost union fixing dates")
        yield run
        offset = stop
        del run, generated, paths
    if offset != len(expected):
        raise UnsupportedInputError("generated CCS slabs do not cover configured Samples")
    assembly.assert_sources_unchanged()
