"""Source-bound path cube selection, deflation, and identity digest."""
from __future__ import annotations

from hashlib import sha256
import math
from typing import TYPE_CHECKING
from ingot.exposure.kernels import (DiscountedMarkCube, NettingAssignments,
                                    aggregate_exposures, numeraire_paths_from_date_path)
from ingot.adapters.report_inputs.minimal_setup_xva_source import (
    ASOF, MinimalSetupSource, _validate_source_market)
if TYPE_CHECKING:
    from ingot.adapters.scenario_inputs.minimal_setup_xva import MinimalSetupSwapXvaDiagnostic

def _path_cube_sha256(cube: DiscountedMarkCube) -> str:
    digest = sha256()
    for value in (cube.identity.run_id, cube.currency, cube.clock_id,
                  cube.identity.base_currency, cube.identity.measure_currency,
                  cube.identity.measure, cube.identity.clock_reference_date.isoformat(),
                  cube.identity.day_counter, *cube.trade_ids,
                  *(d.isoformat() for d in cube.dates)):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for path_id in cube.path_ids:
        digest.update(type(path_id).__name__.encode("ascii"))
        digest.update(b":")
        digest.update(repr(path_id).encode("utf-8"))
        digest.update(b"\0")
    for trade in cube.values:
        for path in trade:
            for value in path:
                digest.update(float(value).hex().encode("ascii"))
                digest.update(b"\0")
    return digest.hexdigest()

def _source_discounted_cube(run: "MinimalSetupSwapXvaDiagnostic",
                            source: MinimalSetupSource) -> DiscountedMarkCube:
    """Select the exact source runner's marks and deflate once with its numeraires."""
    paths, values, portfolio = run.paths, run.values, run.cube
    grid_dates = tuple(paths.grid.calendar_dates)
    if (run.contract.trade_id != source.trade_id or run.contract.asof != ASOF
            or run.contract.currency != "EUR" or values.identity != paths.identity
            or values.dates != grid_dates or values.trade_id != source.trade_id
            or portfolio.marks.identity != paths.identity
            or portfolio.marks.dates != grid_dates
            or portfolio.marks.trade_ids != (source.trade_id,)
            or portfolio.marks.path_ids != paths.identity.path_ids
            or portfolio.marks.currency != "EUR"
            or portfolio.assignments != NettingAssignments((source.trade_id,),
                                                           (source.netting_set,))
            or portfolio.ordinary_t0 != (run.contract.npv,)
            or not values.source_digest or not values.model_spec_fingerprint):
        raise ValueError("MinimalSetup XVA requires the exact source-bound swap path result")
    native_market = dict(run.actual.closure.source_hashes)
    credit_market = dict(run.credit_market.source_hashes)
    run_sources = dict(run.source_hashes)
    shared_market_files = ("curveconfig.xml", "conventions.xml",
                           "todaysmarket.xml", "market_20160205_flat.txt")
    if (not native_market or any(native_market.get(name) != credit_market.get(name)
                                 for name in shared_market_files)
            or any(run_sources.get("pythonore-" + name) != digest
                   for name, digest in credit_market.items())):
        raise ValueError("MinimalSetup paths and credit curves do not share their source market")
    _validate_source_market(run.credit_market)
    # Re-enter the path-result's own binding check. The saved cube and values
    # must also agree byte-for-byte with the source pricing result.
    values.deflated_gain(paths)
    for path_index, path in enumerate(portfolio.marks.marks[0]):
        for date_index, mark in enumerate(path):
            if mark != float(values.marks_eur[date_index, path_index]):
                raise ValueError("MinimalSetup path marks were altered after source pricing")
    if (not math.isclose(values.ordinary_t0, portfolio.ordinary_t0[0],
                         rel_tol=0.0, abs_tol=1e-10)
            or any(path[0] != portfolio.marks.marks[0][0][0]
                   for path in portfolio.marks.marks[0])):
        raise ValueError("MinimalSetup ordinary t0 or path t0 is inconsistent with the source result")

    grid = tuple((day - ASOF).days / 365.0 for day in grid_dates)
    if (tuple(paths.grid.model_times) != grid or paths.grid.model_clock != "ACT/365F"
            or paths.identity.measure != "DOMESTIC_BANK_ACCOUNT"
            or paths.identity.base_currency != "EUR"
            or paths.identity.measure_currency != "EUR"):
        raise ValueError("MinimalSetup path clock or EUR measure differs from its source run")

    full_numeraire_date_path = tuple(
        tuple(math.exp(float(paths.log_domestic_account[di, pi]))
              for pi in range(len(paths.identity.path_ids)))
        for di in range(len(grid_dates)))
    full_numeraires = numeraire_paths_from_date_path(
        grid_dates, full_numeraire_date_path, clock_id=paths.grid.model_clock,
        identity=paths.identity)
    simulation_view = portfolio.deflated(full_numeraires, view="simulation")
    simulation_profile = aggregate_exposures(
        simulation_view, portfolio.assignments, quantile=source.quantile)[source.netting_set]
    if run.exposures.dates != simulation_profile.dates or any(
            abs(getattr(run.exposures, field)[i] - getattr(simulation_profile, field)[i]) > 1e-10
            for field in ("epe", "ene", "pfe") for i in range(len(simulation_profile.dates))):
        raise ValueError("MinimalSetup path arrays were altered after exposure aggregation")

    # Match the source report's ordinary t0 while preserving the simulated
    # marks as a distinct view. The cube overlay applies the ordinary/simulation
    # NPV correction once in numeraire-deflated units.
    all_dates_discounted = portfolio.deflated(full_numeraires, view="ordinary_overlay")

    report_dates = (ASOF, *run.observation_dates)
    positions = tuple(grid_dates.index(day) for day in report_dates)
    selected_values = (tuple(
        tuple(tuple(all_dates_discounted.values[0][path_index][index]
                    for index in positions)
              for path_index in range(len(paths.identity.path_ids)))
    ),)
    return DiscountedMarkCube((source.trade_id,), report_dates, selected_values,
                              "EUR", paths.grid.model_clock, paths.identity.path_ids,
                              paths.identity)
