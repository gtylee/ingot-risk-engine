from datetime import datetime, timezone

import pytest

from ingot.provenance import ExecutionAttempt, canonical_digest
from ingot.provenance.types import RunSpecification
from helpers import sample_identity, sample_implementation, sample_manifest, sample_settings, sample_spec


def test_input_mapping_order_and_source_relocation_leave_specification_digest_stable(tmp_path):
    first = sample_spec(tmp_path / "location-a", policies={"alpha": 1, "beta": {"y": 2, "x": 1}})
    second = sample_spec(tmp_path / "location-b", policies={"beta": {"x": 1, "y": 2}, "alpha": 1})
    assert first.digest == second.digest
    assert first.input_digest == second.input_digest


@pytest.mark.parametrize(
    "changed",
    [
        {"quote": "0.026"},
        {"convention": "30/360"},
        {"fixing": "0.025"},
    ],
)
def test_quote_convention_and_fixing_changes_change_run_fingerprint(tmp_path, changed):
    baseline = sample_manifest(sample_spec(tmp_path / "base"))
    modified = sample_manifest(sample_spec(tmp_path / "modified", **changed))
    assert modified.semantic_fingerprint != baseline.semantic_fingerprint


def test_implementation_dependencies_scenario_and_rng_changes_change_fingerprint(tmp_path):
    specification = sample_spec(tmp_path)
    baseline = sample_manifest(specification)
    changed_source = sample_manifest(specification, implementation=sample_implementation(source="new-source"))
    changed_dependency = sample_manifest(specification, implementation=sample_implementation(
        dependencies={"python": "3.11", "quantlib": "1.45"}))
    changed_paths = sample_manifest(specification, identity=sample_identity((101, 303)))
    changed_rng = sample_manifest(specification, settings=sample_settings(rng={
        "algorithm": "MT19937", "seed": 19, "draw_order": ["IR:EUR"], "path_ids": [101, 202]}))
    changed_seed = sample_manifest(specification, settings=sample_settings(rng={
        "algorithm": "PCG64", "seed": 20, "draw_order": ["IR:EUR"], "path_ids": [101, 202]}))
    changed_order = sample_manifest(specification, settings=sample_settings(rng={
        "algorithm": "PCG64", "seed": 19, "draw_order": ["FX:EUR/USD", "IR:EUR"],
        "path_ids": [101, 202]}))
    changed_grid = sample_manifest(specification, settings=sample_settings(grid={
        "dates": ["2026-12-04", "2028-12-04"], "model_times": [0.0, 2.0], "clock": "ACT/365F"}))
    assert all(item.semantic_fingerprint != baseline.semantic_fingerprint for item in (
        changed_source, changed_dependency, changed_paths, changed_rng, changed_seed,
        changed_order, changed_grid))


def test_execution_attempt_metadata_is_separate_from_semantic_fingerprint(tmp_path):
    specification = sample_spec(tmp_path)
    first = ExecutionAttempt("attempt-1", datetime(2026, 12, 4, 10, tzinfo=timezone.utc),
                             datetime(2026, 12, 4, 10, 0, 2, tzinfo=timezone.utc), 2.0)
    second = ExecutionAttempt("attempt-2", datetime(2026, 12, 5, 11, tzinfo=timezone.utc),
                              datetime(2026, 12, 5, 11, 0, 8, tzinfo=timezone.utc), 8.0)
    one = sample_manifest(specification, attempt=first)
    two = sample_manifest(specification, attempt=second)
    assert one.semantic_fingerprint == two.semantic_fingerprint
    assert one.to_dict()["execution_attempt"] != two.to_dict()["execution_attempt"]


def test_specification_and_manifest_reject_callbacks_and_nonfinite_values(tmp_path):
    with pytest.raises(ValueError, match="callbacks"):
        RunSpecification({"callback": lambda: None}, ("NPV",), {}, canonical_digest("registry"))
    specification = sample_spec(tmp_path)
    with pytest.raises(ValueError, match="non-finite"):
        sample_manifest(specification, settings={"solver_tolerance": float("nan")})
