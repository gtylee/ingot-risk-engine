import json

from scripts.aggregate_unit_shards import aggregate_summary, validate


def _receipts(root):
    for index in range(4):
        artifact = root / f"ingot-unit-shard-{index}"
        artifact.mkdir()
        module = f"tests/unit/test_{index}.py"
        (artifact / "enumeration.txt").write_text(f"{module}::test_one\n")
        (artifact / "summary.json").write_text(json.dumps({
            "schema_version": 1,
            "shard_index": index,
            "shard_count": 4,
            "suite_collected_tests": 4,
            "suite_module_count": 4,
            "suite_modules": [f"tests/unit/test_{n}.py" for n in range(4)],
            "native_enabled": False,
            "source_commit": "a" * 40,
            "collected_tests": 1,
            "outcome_tests": 1,
            "modules": [{"module": module, "returncode": 0}],
        }))


def test_aggregator_accepts_complete_unique_four_shard_receipts(tmp_path):
    _receipts(tmp_path)

    assert validate(tmp_path, 4, "success") == []


def test_aggregate_receipt_combines_outcomes_and_partition_timings(tmp_path):
    _receipts(tmp_path)
    for index in range(4):
        path = tmp_path / f"ingot-unit-shard-{index}" / "summary.json"
        data = json.loads(path.read_text())
        data.update({
            "outcomes": {"passed": 1},
            "module_seconds": {f"tests/unit/test_{index}.py": 0.5},
            "module_count": 1,
            "collection_seconds": 0.1,
            "suite_seconds": index + 1.0,
            "workers_used": 1,
        })
        path.write_text(json.dumps(data))

    report = aggregate_summary(tmp_path, 4)

    assert report["collected_tests"] == report["outcome_tests"] == 4
    assert report["outcomes"] == {"passed": 4}
    assert report["module_count"] == 4
    assert report["critical_path_seconds"] == 4.1
    assert len(report["module_seconds"]) == 4


def test_aggregator_fails_closed_for_missing_shard(tmp_path):
    _receipts(tmp_path)
    (tmp_path / "ingot-unit-shard-2" / "summary.json").unlink()

    assert any("shard 2: missing summary" in e for e in validate(tmp_path, 4, "failure"))


def test_aggregator_fails_closed_for_failed_shard(tmp_path):
    _receipts(tmp_path)
    receipt = tmp_path / "ingot-unit-shard-1" / "summary.json"
    data = json.loads(receipt.read_text())
    data["modules"][0]["returncode"] = 1
    receipt.write_text(json.dumps(data))

    errors = validate(tmp_path, 4, "failure")
    assert any("matrix job result is 'failure'" in e for e in errors)
    assert any("shard 1: one or more module runs failed" in e for e in errors)


def test_aggregator_fails_closed_for_cancelled_shard(tmp_path):
    _receipts(tmp_path)
    (tmp_path / "ingot-unit-shard-3" / "summary.json").unlink()

    errors = validate(tmp_path, 4, "cancelled")
    assert any("matrix job result is 'cancelled'" in e for e in errors)
    assert any("shard 3: missing summary" in e for e in errors)
