import json

import pytest

import ingot.provenance.artifacts as artifacts_module
from ingot.provenance import ArtifactSource, publish_run, verify_published_run
from helpers import sample_identity, sample_implementation, sample_settings, sample_spec


def _source(path, payload=b'{"trade":"swap-1","npv":101.25}\n'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return ArtifactSource("reports/npv.json", path, "json-v1", (1,), ("trade",))


def test_relocated_identical_runs_keep_the_same_semantic_fingerprint(tmp_path):
    specification = sample_spec(tmp_path / "inputs")
    implementation = sample_implementation()
    source_a = _source(tmp_path / "source-a" / "npv.json")
    source_b = _source(tmp_path / "source-b" / "npv.json")
    first = publish_run(tmp_path / "machine-a" / "runs", "deterministic", specification,
                        implementation, (source_a,), scenario_identity=sample_identity(),
                        graph_records=({"node_id": "EUR-OIS", "quote_ids": ["EUR-OIS-1Y"]},),
                        numeric_settings=sample_settings())
    second = publish_run(tmp_path / "machine-b" / "runs", "deterministic", specification,
                         implementation, (source_b,), scenario_identity=sample_identity(),
                         graph_records=({"quote_ids": ["EUR-OIS-1Y"], "node_id": "EUR-OIS"},),
                         numeric_settings=sample_settings())
    first_manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    assert first_manifest["semantic_fingerprint"] == second_manifest["semantic_fingerprint"]
    assert first_manifest["execution_attempt"] != second_manifest["execution_attempt"]
    assert verify_published_run(first) == first_manifest["semantic_fingerprint"]
    assert verify_published_run(second) == second_manifest["semantic_fingerprint"]


def test_tampered_or_missing_artifacts_are_rejected(tmp_path):
    specification = sample_spec(tmp_path / "inputs")
    source = _source(tmp_path / "source" / "npv.json")
    published = publish_run(tmp_path / "out", "tamper-check", specification,
                            sample_implementation(), (source,))
    artifact = published / "reports" / "npv.json"
    artifact.write_text('{"trade":"swap-1","npv":999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="digest or size"):
        verify_published_run(published)
    artifact.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_published_run(published)


def test_manifest_tampering_is_rejected(tmp_path):
    published = publish_run(tmp_path / "out", "manifest-check", sample_spec(tmp_path / "inputs"),
                            sample_implementation(), (_source(tmp_path / "source" / "npv.json"),))
    path = published / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["semantic_fingerprint"] = "0" * 64
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="semantic fingerprint"):
        verify_published_run(published)


def test_execution_attempt_metadata_has_its_own_digest(tmp_path):
    published = publish_run(tmp_path / "out", "attempt-check", sample_spec(tmp_path / "inputs"),
                            sample_implementation(), (_source(tmp_path / "source" / "npv.json"),))
    path = published / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["execution_attempt"]["fields"]["attempt_id"] = "changed-attempt"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="execution attempt digest"):
        verify_published_run(published)


def test_incomplete_artifact_is_not_published_as_success(tmp_path):
    source = _source(tmp_path / "source" / "npv.json")
    source = ArtifactSource(source.logical_path, source.source_path, source.schema,
                            source.shape, source.axes, complete=False)
    root = tmp_path / "out"
    with pytest.raises(ValueError, match="incomplete artifacts"):
        publish_run(root, "incomplete", sample_spec(tmp_path / "inputs"),
                    sample_implementation(), (source,))
    assert not (root / "incomplete").exists()


def test_failed_atomic_rename_leaves_no_published_success(tmp_path, monkeypatch):
    root = tmp_path / "out"

    def fail_rename(*args, **kwargs):
        raise OSError("injected publication failure")

    monkeypatch.setattr(artifacts_module.os, "rename", fail_rename)
    with pytest.raises(OSError, match="injected publication failure"):
        publish_run(root, "failed-rename", sample_spec(tmp_path / "inputs"),
                    sample_implementation(), (_source(tmp_path / "source" / "npv.json"),))
    assert not (root / "failed-rename").exists()
    assert not list(root.glob(".failed-rename.stage-*"))
    assert not (root / ".failed-rename.publish.lock").exists()


def test_tampering_during_staging_prevents_publication(tmp_path, monkeypatch):
    root = tmp_path / "out"
    original = artifacts_module._copy_artifact

    def corrupt_after_copy(stage, source):
        record = original(stage, source)
        stage.joinpath(*source.logical_path.split("/")).write_bytes(b"corrupted\n")
        return record

    monkeypatch.setattr(artifacts_module, "_copy_artifact", corrupt_after_copy)
    with pytest.raises(ValueError, match="digest or size"):
        publish_run(root, "tampered-stage", sample_spec(tmp_path / "inputs"),
                    sample_implementation(), (_source(tmp_path / "source" / "npv.json"),))
    assert not (root / "tampered-stage").exists()
    assert not list(root.glob(".tampered-stage.stage-*"))


def test_run_names_artifact_paths_and_symlink_roots_are_rejected(tmp_path):
    source = _source(tmp_path / "source" / "npv.json")
    with pytest.raises(ValueError, match="logical_path"):
        ArtifactSource("../escape.json", source.source_path, "json-v1")
    with pytest.raises(ValueError, match="run_name"):
        publish_run(tmp_path / "out", "../escape", sample_spec(tmp_path / "inputs"),
                    sample_implementation(), (source,))
    real_root = tmp_path / "real-root"
    real_root.mkdir()
    link_root = tmp_path / "linked-root"
    link_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        publish_run(link_root, "safe", sample_spec(tmp_path / "inputs"),
                    sample_implementation(), (source,))


def test_unexpected_files_in_published_run_are_rejected(tmp_path):
    published = publish_run(tmp_path / "out", "extra-file", sample_spec(tmp_path / "inputs"),
                            sample_implementation(), (_source(tmp_path / "source" / "npv.json"),))
    (published / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected files"):
        verify_published_run(published)
