"""Record pytest phase progress without touching pytest's captured output."""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import monotonic

import pytest


def pytest_configure(config):
    path = os.environ.get("INGOT_SHARD_PHASE_LOG")
    if path:
        config.pluginmanager.register(PhaseProgress(Path(path)))


class PhaseProgress:
    def __init__(self, path: Path):
        self.path = path
        self.enabled = True

    def write(self, nodeid, phase, **details):
        if not self.enabled:
            return
        event = {"nodeid": nodeid, "phase": phase, "monotonic": monotonic(), **details}
        try:
            with self.path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(event) + "\n")
        except OSError:
            # Diagnostic I/O must not change a test outcome.
            self.enabled = False

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        self.write(item.nodeid, "setup", event="started")
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item):
        self.write(item.nodeid, "call", event="started")
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item):
        self.write(item.nodeid, "teardown", event="started")
        return (yield)

    def pytest_runtest_logreport(self, report):
        self.write(report.nodeid, report.when, event="finished",
                   outcome=report.outcome, duration_seconds=report.duration)
