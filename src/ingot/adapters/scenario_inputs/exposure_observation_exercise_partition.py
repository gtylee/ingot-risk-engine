"""Bind the observation exercise report builder to a caller-owned path set."""
from __future__ import annotations

import numpy as np

from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_observation_exercise import ObservationExercisePartition
from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
    build_observation_exercise_exposure,
)
from ingot.errors import UnsupportedInputError


def price_observation_exercise_partition(run, trade_ids: tuple[str, ...]):
    """Reuse source valuation and require its regenerated path state to match exactly."""
    if not trade_ids or len(set(trade_ids)) != len(trade_ids):
        raise ValueError("exercise partition requires unique selected source trade IDs")
    expected = run.calibrated_run.pricing_market.paths
    result = build_observation_exercise_exposure(
        run.assembly.entrypoint, path_count=len(expected.path_ids))
    actual = result.source.calibrated_run.pricing_market.paths
    if (actual.identity != expected.identity or actual.grid != expected.grid
            or actual.path_ids != expected.path_ids
            or actual.model_spec_fingerprint != expected.model_spec_fingerprint
            or any(set(actual_map) != set(expected_map) or any(
                not np.array_equal(actual_map[key], expected_map[key]) for key in expected_map)
                for actual_map, expected_map in (
                    (actual.rate_states, expected.rate_states),
                    (actual.fx_spots, expected.fx_spots),
                    (actual.numeraires, expected.numeraires)))):
        raise UnsupportedInputError("exercise report paths differ from caller-calibrated scenarios")
    if (not set(trade_ids) <= set(result.exercises)
            or not set(trade_ids) <= set(result.marks)
            or not set(trade_ids) <= set(result.maturity_by_trade)):
        raise UnsupportedInputError("selected exercise partition is incomplete in observation report")
    marks = ExposureLinearPortfolioMarks(
        {tid: result.marks[tid] for tid in trade_ids},
        {tid: result.maturity_by_trade[tid] for tid in trade_ids},
        result.dates, expected.identity, expected.model_spec_fingerprint,
    )
    return ObservationExercisePartition(
        marks, {tid: result.exercises[tid] for tid in trade_ids}, {},
        tuple(tid for tid in result.native_wrapper_noncontractual_trades if tid in trade_ids), run,
    )
