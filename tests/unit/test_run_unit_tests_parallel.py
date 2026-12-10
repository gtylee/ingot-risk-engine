from scripts.run_unit_tests_parallel import _partition_modules


def test_module_partitions_are_deterministic_complete_and_nonoverlapping():
    groups = {
        f"tests/unit/test_{index}.py": tuple(f"node-{n}" for n in range(size))
        for index, size in enumerate((9, 8, 7, 6, 5, 4, 3, 2, 1))
    }

    partitions = _partition_modules(groups, {}, 4)
    flattened = [module for partition in partitions for module in partition]

    assert partitions == _partition_modules(groups, {}, 4)
    assert len(flattened) == len(set(flattened))
    assert set(flattened) == set(groups)
    loads = [sum(len(groups[module]) for module in partition) for partition in partitions]
    assert max(loads) - min(loads) <= 1


def test_module_partition_uses_profile_weights_when_available():
    groups = {
        f"tests/unit/test_{index}.py": (f"node-{index}",)
        for index in range(4)
    }
    durations = {"tests/unit/test_0.py": 20.0, "tests/unit/test_1.py": 10.0}

    partitions = _partition_modules(groups, durations, 2)

    assert partitions == [
        ["tests/unit/test_0.py"],
        ["tests/unit/test_1.py", "tests/unit/test_2.py", "tests/unit/test_3.py"],
    ]
