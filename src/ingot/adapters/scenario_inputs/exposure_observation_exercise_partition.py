"""Bind the observation exercise report builder to a caller-owned path set."""
from __future__ import annotations

from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_observation_exercise import ObservationExercisePartition
from ingot.adapters.scenario_inputs.exposure_observation_exercise_builder import (
    build_observation_exercise_exposure_from_run,
)


def price_observation_exercise_partition(run, trade_ids: tuple[str, ...]):
    """Price selected exercise trades on the caller's already-calibrated paths."""
    if not trade_ids or len(set(trade_ids)) != len(trade_ids):
        raise ValueError("exercise partition requires unique selected source trade IDs")
    expected = run.calibrated_run.pricing_market.paths
    result = build_observation_exercise_exposure_from_run(run, trade_ids)
    if (not set(trade_ids) <= set(result.exercises)
            or not set(trade_ids) <= set(result.marks)
            or not set(trade_ids) <= set(result.maturity_by_trade)):
        raise ValueError("selected exercise partition is incomplete in observation report")
    marks = ExposureLinearPortfolioMarks(
        {tid: result.marks[tid] for tid in trade_ids},
        {tid: result.maturity_by_trade[tid] for tid in trade_ids},
        result.dates, expected.identity, expected.model_spec_fingerprint,
    )
    return ObservationExercisePartition(
        marks, {tid: result.exercises[tid] for tid in trade_ids}, {},
        tuple(tid for tid in result.native_wrapper_noncontractual_trades if tid in trade_ids), run,
    )
