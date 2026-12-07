"""ORE-shaped XVA report tables and source precision projection."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import calendar
import csv
from io import StringIO
import math
import numpy as np
from ingot.exposure.kernels import (CreditInputs, DeflatedExposureProfiles,
                                    DiscountedMarkCube, NettingAssignments,
                                    aggregate_exposures, compute_cva_dva)
from ingot.adapters.report_inputs.minimal_setup_xva_source import (
    ASOF, TRADE_MATURITY, MinimalSetupSource, NETTING_EXPOSURE_COLUMNS,
    TRADE_EXPOSURE_COLUMNS, XVA_COLUMNS, PYTHONORE_MINIMAL_SETUP_COMMIT)

@dataclass(frozen=True, slots=True)
class OreCsvTable:
    """A fixed-width ORE report table, with the first column marked as its key."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    precision: tuple[int | None, ...]

    def __post_init__(self) -> None:
        columns = tuple(self.columns)
        rows = tuple(tuple(row) for row in self.rows)
        precision = tuple(self.precision)
        if (not columns or not columns[0].startswith("#") or len(precision) != len(columns)
                or not rows or any(len(row) != len(columns) for row in rows)):
            raise ValueError("ORE report rows must match a non-empty keyed column schema")
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "precision", precision)

    def to_csv(self) -> str:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(self.columns)
        for row in self.rows:
            rendered = []
            for value, precision in zip(row, self.precision):
                if value is None:
                    rendered.append("#N/A")
                elif isinstance(value, date):
                    rendered.append(value.isoformat())
                elif isinstance(value, float) and precision is not None:
                    rendered.append(_format_ore_real(value, precision))
                else:
                    rendered.append(str(value))
            writer.writerow(rendered)
        return stream.getvalue()

def _format_ore_real(value: float, precision: int) -> str:
    """Format a finite Real with ORE's QuantLib Rounding::Closest rule."""
    scale = 10 ** precision
    magnitude = abs(value) * float(scale)
    integral = math.floor(magnitude)
    if magnitude - integral >= 0.5:
        integral += 1
    whole, fractional = divmod(integral, scale)
    rendered = (str(whole) if precision == 0 else
                f"{whole}.{fractional:0{precision}d}")
    return f"-{rendered}" if value < 0 and integral else rendered

@dataclass(frozen=True, slots=True)
class MinimalSetupXvaOutput:
    profile: DeflatedExposureProfiles
    netting_exposure_report: OreCsvTable
    trade_exposure_report: OreCsvTable
    xva_report: OreCsvTable
    cva: float
    dva: float
    requested_samples: int
    actual_samples: int
    sample_count_status: str
    source_commit: str
    source_input_sha256: tuple[tuple[str, str], ...]
    path_cube_sha256: str
    credit_market_commit: str
    credit_market_input_sha256: tuple[tuple[str, str], ...]
    credit_market_sha256: str
    run_id: str
    ordinary_t0_npv: float
    simulation_t0_npv: float
    historical_reference_samples: int = 50
    historical_reference_status: str = "DIAGNOSTIC_ONLY"
    csa_active: bool = False
    mpor_period: str = "0W"
    counterparty_curve_id: str = "CPTY_A_SR_EUR"
    own_curve_id: str = "BANK_SR_EUR"
    deflation_count: int = 1

def _actual_actual_isda(start: date, end: date) -> float:
    if end < start:
        raise ValueError("date grid cannot precede the valuation date")
    result = 0.0
    cursor = start
    while cursor < end:
        boundary = date(cursor.year + 1, 1, 1)
        stop = min(boundary, end)
        result += (stop - cursor).days / (366.0 if calendar.isleap(cursor.year) else 365.0)
        cursor = stop
    return result

def _exposure_rows(profile: DeflatedExposureProfiles, discount_values: tuple[float, ...],
                   initial_npv: float, *,
                   basel_profile: DeflatedExposureProfiles | None = None
                   ) -> tuple[tuple[object, ...], ...]:
    """Build stored profile rows and Basel analytics from the pre-storage means.

    ORE computes Basel EE/EEE from binary64 accumulators before writing the
    mean EPE/ENE into the configured exposure-cube element type. The displayed
    EPE/ENE therefore follow cube storage precision while Basel fields retain
    the analytic values that were used by the calculator.
    """
    basel_profile = profile if basel_profile is None else basel_profile
    if (basel_profile.dates != profile.dates
            or basel_profile.currency != profile.currency
            or basel_profile.clock_id != profile.clock_id
            or basel_profile.path_ids != profile.path_ids
            or basel_profile.identity != profile.identity):
        raise ValueError("Basel and stored exposure profiles must share the same scenario axes")
    dates = profile.dates
    times = tuple(_actual_actual_isda(ASOF, day) for day in dates)
    basel_ee = tuple(basel_profile.epe[i] / discount_values[i] for i in range(len(dates)))
    basel_eee = []
    running_max = 0.0
    for value in basel_ee:
        running_max = max(running_max, value)
        basel_eee.append(running_max)

    time_weighted_epe = [basel_profile.epe[0]]
    time_weighted_eepe = [basel_profile.epe[0]]
    weighted_epe = weighted_eepe = 0.0
    for i in range(1, len(dates)):
        if dates[i] <= TRADE_MATURITY:
            dt = times[i] - times[i - 1]
            weighted_epe += basel_ee[i] * dt
            weighted_eepe += basel_eee[i] * dt
            time_weighted_epe.append(weighted_epe / times[i])
            time_weighted_eepe.append(weighted_eepe / times[i])
        else:
            # ORE's time-weighted Basel vectors are zero after netting-set maturity.
            time_weighted_epe.append(0.0)
            time_weighted_eepe.append(0.0)

    rows = []
    for i, day in enumerate(dates):
        rows.append((
            "CPTY_A", day, times[i], profile.epe[i], profile.ene[i], profile.pfe[i],
            initial_npv if i == 0 else 0.0, basel_ee[i], basel_eee[i],
            time_weighted_epe[i], time_weighted_eepe[i],
        ))
    return tuple(rows)

def _cube_at_ore_precision(
    cube: DiscountedMarkCube,
    *,
    use_double_precision_cubes: bool,
) -> DiscountedMarkCube:
    """Apply the source NPVCube storage type before path aggregation.

    ORE keeps t0 in a separate double-precision value; future samples use the
    configured cube element type. This source has a float-backed XVA cube.
    """
    if type(use_double_precision_cubes) is not bool:
        raise TypeError("ORE cube precision must be an explicit boolean")
    if use_double_precision_cubes:
        return cube
    values = tuple(
        tuple(
            tuple(value if date_index == 0 else float(np.float32(value))
                  for date_index, value in enumerate(path))
            for path in trade
        )
        for trade in cube.values
    )
    if any(not math.isfinite(value) for trade in values for path in trade for value in path):
        raise ValueError("float-backed ORE cube conversion produced a non-finite mark")
    return DiscountedMarkCube(
        cube.trade_ids, cube.dates, values, cube.currency, cube.clock_id,
        cube.path_ids, cube.identity,
    )

def _profile_at_ore_precision(
    profile: DeflatedExposureProfiles,
    *,
    use_double_precision_cubes: bool,
) -> DeflatedExposureProfiles:
    """Apply ORE's exposure-cube storage boundary to non-multipath means."""
    if type(use_double_precision_cubes) is not bool:
        raise TypeError("ORE cube precision must be an explicit boolean")
    if use_double_precision_cubes:
        return profile

    def store_future(values: tuple[float, ...]) -> tuple[float, ...]:
        return (values[0], *(float(np.float32(value)) for value in values[1:]))

    epe, ene = store_future(profile.epe), store_future(profile.ene)
    if any(not math.isfinite(value) for value in (*epe, *ene)):
        raise ValueError("float-backed ORE exposure-cube conversion produced a non-finite value")
    return DeflatedExposureProfiles(
        profile.dates, epe, ene, profile.pfe, profile.currency, profile.clock_id,
        profile.path_ids, profile.identity,
    )

def _postprocess_components(
    cube: DiscountedMarkCube,
    credit: CreditInputs,
    discount_dates: tuple[date, ...],
    discount_values: tuple[float, ...],
    *,
    source: MinimalSetupSource,
    path_cube_sha256: str,
    credit_market_sha256: str,
    credit_market_input_sha256: tuple[tuple[str, str], ...] | None = None,
    run_id: str,
    simulation_t0_npv: float | None = None,
) -> MinimalSetupXvaOutput:
    """Pure report calculation, kept private behind the source-run entrypoint."""
    if (cube.trade_ids != (source.trade_id,) or cube.currency != "EUR"
            or cube.identity.base_currency != "EUR" or cube.identity.measure_currency != "EUR"
            or cube.identity.clock_reference_date != ASOF or cube.dates[0] != ASOF):
        raise ValueError("path cube must be the source Swap_20y EUR run on the pinned as-of date")
    if credit.dates != cube.dates or credit.clock_id != cube.identity.day_counter:
        raise ValueError("source credit survival profiles must match the path dates and clock")
    if discount_dates != cube.dates or len(discount_values) != len(cube.dates):
        raise ValueError("EUR1D discount factors must match the path date grid")
    if any(not math.isclose(x, cube.values[0][0][0], rel_tol=0.0, abs_tol=1e-12)
           for x in (path[0] for path in cube.values[0])):
        raise ValueError("the MinimalSetup time-zero NPV must be identical across scenario paths")

    assignments = NettingAssignments((source.trade_id,), (source.netting_set,))
    exposure_cube = _cube_at_ore_precision(
        cube, use_double_precision_cubes=source.use_double_precision_cubes)
    analytic_profile = aggregate_exposures(
        exposure_cube, assignments, quantile=source.quantile)[source.netting_set]
    stored_profile = _profile_at_ore_precision(
        analytic_profile, use_double_precision_cubes=source.use_double_precision_cubes)
    xva = compute_cva_dva(stored_profile, credit)
    initial_npv = cube.values[0][0][0]
    exposure_rows = _exposure_rows(
        stored_profile, discount_values, initial_npv, basel_profile=analytic_profile)
    basel_cutoff = date(ASOF.year + 1, ASOF.month, ASOF.day) + timedelta(days=4)
    while basel_cutoff.weekday() >= 5:
        basel_cutoff += timedelta(days=1)
    eligible = [i for i, day in enumerate(stored_profile.dates) if day <= basel_cutoff]
    if not eligible:
        raise ValueError("MinimalSetup path grid has no Basel exposure observation")
    xva_basel_epe = float(exposure_rows[eligible[-1]][9])
    xva_basel_eepe = float(exposure_rows[eligible[-1]][10])

    netting_table = OreCsvTable(
        NETTING_EXPOSURE_COLUMNS, exposure_rows,
        (None, None, 6, 2, 2, 2, 2, 2, 2, 2, 2),
    )
    trade_rows = tuple(
        (source.trade_id, row[1], row[2], row[3], row[4], 0.0, 0.0,
         row[5], row[7], row[8], row[9], row[10])
        for row in exposure_rows
    )
    trade_table = OreCsvTable(
        TRADE_EXPOSURE_COLUMNS, trade_rows,
        (None, None, 6, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    )

    aggregate_row = (
        "", source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, xva.cva, xva.dva, "None", xva_basel_epe, xva_basel_eepe,
    )
    trade_xva_row = (
        source.trade_id, source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None, None, None,
        0.0, 0.0, "None", xva_basel_epe, xva_basel_eepe,
    )
    xva_table = OreCsvTable(XVA_COLUMNS, (aggregate_row, trade_xva_row),
                            (None, None, *(2 for _ in range(17)), None, 2, 2))
    actual_samples = len(cube.path_ids)
    return MinimalSetupXvaOutput(
        stored_profile, netting_table, trade_table, xva_table, xva.cva, xva.dva,
        source.requested_samples, actual_samples,
        "SAMPLE_COUNT_MATCH" if actual_samples == source.requested_samples
        else "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH",
        source.source_commit, source.input_sha256, path_cube_sha256,
        PYTHONORE_MINIMAL_SETUP_COMMIT,
        tuple(sorted(credit_market_input_sha256 or ())),
        credit_market_sha256, run_id, initial_npv,
        initial_npv if simulation_t0_npv is None else simulation_t0_npv,
    )
