# Parallel unit-test runs

`scripts/run_unit_tests_parallel.py` uses only the Python standard library and
starts independent pytest subprocesses. It collects the selected test paths
once, keeps each test module in one shard, and records the full collected item
list, one log per shard, durations, and an aggregate exit status. Each process
has its own pytest temporary directory and one BLAS/OpenMP thread. The runner
does not enable the native ORE oracle.

Run the complete unit suite with six shards:

```sh
/private/tmp/pythonore-venv/bin/python scripts/run_unit_tests_parallel.py --shards 6
```

Pass pytest paths after the options to run a focused set. `--output-dir` must
name a new directory; otherwise the runner creates a dated directory under the
system temporary directory.
