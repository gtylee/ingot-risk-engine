"""Source-bound XVA post-processing for ORE Examples/MinimalSetup.

The public entrypoint accepts only INGOT's typed MinimalSetup path-run result.
It derives the EUR once-deflated cube from those path marks and numeraires,
then samples credit and discount factors from the independently source-built
PythonORE market closure. It implements only the original inactive-CSA,
zero-MPOR case. The original XML requests 1,000 paths; the retained native
rawcube has 50 future paths and remains a diagnostic reference only.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
import calendar
import csv
from hashlib import sha256
from io import StringIO
import math
from typing import TYPE_CHECKING
import numpy as np
import QuantLib as ql
from ingot.exposure.kernels import (CreditInputs, DeflatedExposureProfiles,
                                    DiscountedMarkCube, NettingAssignments,
                                    aggregate_exposures,
                                    compute_cva_dva, numeraire_paths_from_date_path)
from ingot.adapters.market_inputs.minimal_setup_credit import MinimalSetupCreditFundingClosure
from ingot.adapters.report_inputs.minimal_setup_xva_cube import _path_cube_sha256
from ingot.adapters.report_inputs.minimal_setup_xva_reporting import (
    MinimalSetupXvaOutput, _postprocess_components)
from ingot.adapters.report_inputs.minimal_setup_xva_source import ASOF, MINIMAL_SETUP_SOURCE, MinimalSetupCreditCurves, MinimalSetupDiscountFactors

def postprocess_minimal_setup_joint(
    run: "MinimalSetupJointXvaRun",
) -> MinimalSetupXvaOutput:
    """Emit XVA diagnostics from the source-bound joint EUR/GBP/FX path run.

    The joint path generator uses ORE's Actual/Actual ISDA process clock and
    LGM measure. Source credit curves are sampled by date; their probabilities
    are passed to the endpoint kernel with the same date-clock identity.
    """
    from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import MinimalSetupJointXvaRun

    if not isinstance(run, MinimalSetupJointXvaRun):
        raise TypeError("MinimalSetup joint XVA post-processing requires its typed source run")
    source = MINIMAL_SETUP_SOURCE
    raw_hashes=dict(run.source_input_sha256)
    if (run.contract.trade_id != source.trade_id
            or run.contract.asof != ASOF or run.contract.currency != "EUR"
            or run.contract.coupon_projection != "at_par"
            or run.paths.source_simulation_sha256
               != run.calibration.eur_fit.source_simulation_sha256):
        raise ValueError("joint XVA run differs from the pinned MinimalSetup source contract")

    from ingot.simulation.lgm import parameter_fingerprint

    dates = tuple(run.paths.grid.calendar_dates)
    identity = run.paths.identity
    if (dates != (ASOF, *run.observation_dates)
            or dates[-1] != max(dates)
            or any(a >= b for a, b in zip(dates, dates[1:]))
            or run.paths.grid.model_clock != "Actual/Actual (ISDA)"
            or identity.measure != "LGM" or identity.base_currency != "EUR"
            or identity.measure_currency != "EUR"
            or identity.clock_reference_date != ASOF
            or identity.day_counter != run.paths.grid.model_clock
            or len(identity.path_ids) != run.paths.eur_state.shape[1]
            or run.paths.source_factor_order != ("IR:EUR", "IR:GBP", "FX:GBPEUR")
            or run.paths.eur_parameter_fingerprint
               != parameter_fingerprint(run.calibration.eur_params)
            or run.paths.calibration_fingerprint != run.calibration.fit_fingerprint
            or run.paths.source_simulation_sha256
               != run.calibration.eur_fit.source_simulation_sha256):
        raise ValueError("joint MinimalSetup path identity, factors, clock, or calibration differ")

    if "ore.xml" not in raw_hashes:
        raise ValueError("joint MinimalSetup path provenance must include the resolved ORE entrypoint")
    comparison_hashes = (dict(run.comparison_input_sha256)
                         if run.comparison_input_sha256 is not None else None)
    if comparison_hashes is not None and (
            set(comparison_hashes) != set(raw_hashes)
            or any(comparison_hashes[name] != digest
                   for name, digest in raw_hashes.items() if name != "ore.xml")):
        raise ValueError("independent MinimalSetup source comparison differs beyond the ORE selector")
    calibration_sources = dict(run.calibration.source_hashes)
    for namespace, expected in (("eur-calibration", raw_hashes),
                                ("gbp-calibration", comparison_hashes or raw_hashes)):
        for name in ("simulation.xml", "curveconfig.xml", "conventions.xml",
                     "todaysmarket.xml", "market_20160205_flat.txt"):
            if calibration_sources.get(f"{namespace}/{name}") != expected[name]:
                raise ValueError(f"joint calibration {namespace} source digest differs for {name}")
    if (calibration_sources.get("eur-calibration/ore.xml") != raw_hashes["ore.xml"]
            or calibration_sources.get("gbp-calibration/ore.xml")
               != (comparison_hashes or raw_hashes)["ore.xml"]):
        raise ValueError("joint calibration ORE XML provenance differs from the selected source inputs")
    eur_sources = dict(run.actual.closure.source_hashes)
    contract_eur_sources = dict(run.contract.eur_source_hashes)
    contract_gbp_sources = dict(run.contract.gbp_fx_source_hashes)
    gbp_input_hashes = comparison_hashes or raw_hashes
    if (any(eur_sources.get(name) != raw_hashes[name]
            or contract_eur_sources.get(name) != raw_hashes[name]
            or contract_gbp_sources.get(name) != gbp_input_hashes[name]
            for name in ("curveconfig.xml", "conventions.xml", "todaysmarket.xml",
                         "market_20160205_flat.txt"))):
        raise ValueError("MinimalSetup trade and EUR/GBP market source digests differ")
    from ingot.curve_views import curve_fingerprint
    eur_times = tuple(run.actual.discount.source.time_from_date(day) for day in dates)
    gbp_times = tuple(run.calibration.gbp_curve.time_from_date(day) for day in dates)
    if (run.paths.eur_curve_fingerprint
            != curve_fingerprint(run.actual.discount.source, dates, eur_times)
            or run.paths.eur_curve_fingerprint
            != curve_fingerprint(run.calibration.eur_curve, dates, eur_times)
            or run.paths.gbp_curve_fingerprint
            != curve_fingerprint(run.calibration.gbp_curve, dates, gbp_times)):
        raise ValueError("joint EUR/GBP scenario curves differ from their source-bound inputs")
    credit_curve = MinimalSetupCreditCurves(run.credit_market, dates, source)
    sampled_credit = credit_curve.values
    credit = CreditInputs(
        dates, sampled_credit.counterparty_survival, sampled_credit.own_survival,
        sampled_credit.counterparty_recovery, sampled_credit.own_recovery,
        identity.day_counter, sampled_credit.provenance)
    discount = MinimalSetupDiscountFactors(run.credit_market, dates, source)

    marks = run.portfolio_cube.marks
    # Validate the exact source layout: [date,path] becomes [trade,path,date].
    # The compact cube owns its immutable float64 values, not nested tuples.
    expected_marks = run.raw_marks_eur.T[None, :, :]
    if (marks.identity != identity or marks.dates != dates
            or marks.trade_ids != (source.trade_id,) or marks.path_ids != identity.path_ids
            or marks.currency != "EUR" or marks.clock_id != identity.day_counter
            or not np.array_equal(marks.marks.array, expected_marks)
            or run.portfolio_cube.assignments != NettingAssignments(
                (source.trade_id,), (source.netting_set,))
            or run.portfolio_cube.ordinary_t0 != (run.contract.npv,)
            or not all(value == run.contract.npv for value in run.raw_marks_eur[0])):
        raise ValueError("joint MinimalSetup raw marks or one-trade netting cube were altered")

    numeraires = numeraire_paths_from_date_path(
        dates, run.numeraires_eur, clock_id=identity.day_counter, identity=identity)
    cube = run.portfolio_cube.deflated(numeraires, view="ordinary_overlay")
    if cube.values[0][0][0] != run.contract.npv:
        raise ValueError("ordinary and pathwise MinimalSetup NPV differ at t0")
    return _postprocess_components(
        cube, credit, discount.dates, discount.values, source=source,
        path_cube_sha256=_path_cube_sha256(cube),
        credit_market_sha256=credit_curve.market_sha256,
        credit_market_input_sha256=run.credit_market.source_hashes,
        run_id=identity.run_id,
        simulation_t0_npv=float(run.raw_marks_eur[0, 0]),
    )

def render_minimal_setup_joint_cubes(
    cube: DiscountedMarkCube,
    *,
    netting_set: str = "CPTY_A",
    source_npv_marks: np.ndarray | None = None,
    source_numeraires: np.ndarray | None = None,
) -> tuple[str, str]:
    """Render ORE `rawcube.csv` and `netcube.csv` schemas for one trade.

    ORE's raw cube report contains already-numeraire-deflated marks. T0 is
    written once with sample zero; future sample numbers are one-based.
    """
    if (not isinstance(cube, DiscountedMarkCube)
            or cube.trade_ids != (MINIMAL_SETUP_SOURCE.trade_id,)
            or cube.currency != "EUR" or cube.identity.measure != "LGM"
            or cube.identity.base_currency != "EUR"
            or cube.identity.measure_currency != "EUR"
            or cube.identity.clock_reference_date != ASOF or cube.dates[0] != ASOF
            or cube.path_ids != tuple(range(len(cube.path_ids)))
            or not netting_set):
        raise ValueError("one source-bound EUR MinimalSetup discounted cube is required")
    header = ("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value")
    trade_id = MINIMAL_SETUP_SOURCE.trade_id
    npaths = len(cube.path_ids)
    if (source_npv_marks is None) != (source_numeraires is None):
        raise ValueError("source NPV marks and numeraires must be supplied together")
    if source_npv_marks is None:
        serialized_values = np.asarray(cube.values[0], dtype=float)
    else:
        marks = np.asarray(source_npv_marks, dtype=float)
        numeraires = np.asarray(source_numeraires, dtype=float)
        expected_shape = (npaths, len(cube.dates))
        if (marks.shape != expected_shape or numeraires.shape != expected_shape
                or not np.isfinite(marks).all() or not np.isfinite(numeraires).all()
                or np.any(numeraires <= 0)):
            raise ValueError("source NPV cube and numeraire arrays have incorrect shape or values")
        # The valuation calculator divides by the numeraire before storing in
        # ORE's shared NPVCube. SaveCube writes that value at float precision,
        # and ReportWriter writes the same value at four decimal places.
        serialized_values = np.asarray(marks / numeraires, dtype=np.float32).astype(float)
        # ORE stores t0 in a separate double vector; it is also already in
        # cube units, with N(0)=1.
        serialized_values[:, 0] = marks[:, 0] / numeraires[:, 0]
    t0_values = tuple(float(path[0]) for path in serialized_values)
    if not t0_values or any(value != t0_values[0] for value in t0_values):
        raise ValueError("MinimalSetup cube t0 must be path independent")

    def write_rows(rows) -> str:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for identifier, label, date_index, day, sample, depth, value in rows:
            writer.writerow((identifier, label, date_index, day, sample, depth,
                             f"{float(value):.4f}"))
        return stream.getvalue()

    raw_rows = [(trade_id, netting_set, 0, ASOF.isoformat(), 0, 0, t0_values[0])]
    for date_index, day in enumerate(cube.dates[1:], start=1):
        raw_rows.extend((trade_id, netting_set, date_index, day.isoformat(), path + 1,
                         0, serialized_values[path][date_index])
                        for path in range(npaths))
    net_rows = [(netting_set, "", 0, ASOF.isoformat(), 0, 0, t0_values[0])]
    for date_index, day in enumerate(cube.dates[1:], start=1):
        net_rows.extend((netting_set, "", date_index, day.isoformat(), path + 1,
                         0, sum(serialized_values[path][date_index]
                                for _ in range(len(cube.trade_ids)))
                         ) for path in range(npaths))
    return write_rows(raw_rows), write_rows(net_rows)
