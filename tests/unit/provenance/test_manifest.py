from dataclasses import dataclass
from datetime import date, datetime, timezone

import pytest

from ingot.provenance import ExecutionAttempt, canonical_digest
from ingot.domain import ValuationContext
from ingot.provenance.types import RunSpecification
from helpers import sample_identity, sample_implementation, sample_manifest, sample_settings, sample_spec


@dataclass
class NestedContext:
    values: dict
    labels: list


@dataclass
class MutableContext:
    asof: date
    nested: NestedContext
    config: dict


def test_input_mapping_order_and_source_relocation_leave_specification_digest_stable(tmp_path):
    first = sample_spec(tmp_path / "location-a", policies={"alpha": 1, "beta": {"y": 2, "x": 1}})
    second = sample_spec(tmp_path / "location-b", policies={"beta": {"x": 1, "y": 2}, "alpha": 1})
    assert first.digest == second.digest
    assert first.input_digest == second.input_digest


def test_specification_recursively_snapshots_mutable_context_and_dataclasses():
    nested_values = {"curve": {"quote": 0.025}, "ids": ["EUR-OIS-1Y"]}
    nested = NestedContext(nested_values, ["fixed"])
    context = MutableContext(date(2026, 12, 4), nested, {"nested": nested_values})
    specification = RunSpecification(context, ("NPV",), {"policy": nested},
                                     canonical_digest({"registry": "test"}))
    original_digest = specification.digest
    original_json = specification.canonical_specification

    nested_values["curve"]["quote"] = 0.99
    nested_values["ids"].append("USD-SOFR-1Y")
    nested.labels.append("mutated")
    context.config["new"] = True

    assert specification.digest == original_digest
    assert specification.canonical_specification == original_json
    assert '"quote":0.025' in original_json
    with pytest.raises(TypeError):
        specification.context.values["config"]["new"] = True


def test_specification_rejects_opaque_and_cyclic_context_values():
    class Opaque:
        pass

    with pytest.raises(ValueError, match="unsupported canonical value type"):
        RunSpecification({"opaque": Opaque()}, ("NPV",), {}, canonical_digest("registry"))
    cycle = {}
    cycle["self"] = cycle
    with pytest.raises(ValueError, match="cyclic values"):
        RunSpecification(cycle, ("NPV",), {}, canonical_digest("registry"))


def test_frozen_context_dataclasses_keep_their_type_with_frozen_nested_values():
    context = ValuationContext(date(2026, 12, 4), "EUR")
    specification = RunSpecification(context, ("NPV",), {}, canonical_digest("registry"))
    assert isinstance(specification.context, ValuationContext)
    assert specification.context == context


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
    cached = sample_manifest(specification, attempt=ExecutionAttempt(
        "cache-hit", datetime(2026, 12, 6, 11, tzinfo=timezone.utc), cache_hit=True,
        cache_source_attempt_id="attempt-1"))
    assert one.semantic_fingerprint == two.semantic_fingerprint
    assert one.semantic_fingerprint == cached.semantic_fingerprint
    assert one.to_dict()["execution_attempt"] != two.to_dict()["execution_attempt"]
    assert cached.to_dict()["execution_attempt"]["fields"]["cache_hit"] is True


def test_specification_and_manifest_reject_callbacks_and_nonfinite_values(tmp_path):
    with pytest.raises(ValueError, match="callbacks"):
        RunSpecification({"callback": lambda: None}, ("NPV",), {}, canonical_digest("registry"))
    specification = sample_spec(tmp_path)
    with pytest.raises(ValueError, match="non-finite"):
        sample_manifest(specification, settings={"solver_tolerance": float("nan")})
