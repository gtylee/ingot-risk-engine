"""Check package import order in fresh interpreters, as used by coupon workers."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("preface", [
    "import ingot.cashflows.ql_evaluation_worker",
    "import ingot.exposure.kernels",
    "import importlib, ingot; importlib.reload(ingot)",
])
def test_worker_imports_and_staged_exposure_export(preface):
    code = f"""
import sys
{preface}
import ingot
assert "ingot.api" not in sys.modules
from ingot import run, exposure
from ingot.api import run as api_run
from ingot.staged_api import exposure as staged_exposure
assert run is api_run and exposure is staged_exposure
from ingot import *
assert all(globals()[name] is getattr(ingot, name) for name in ingot.__all__)
assert set(ingot.__all__).issubset(dir(ingot))
"""
    subprocess.run([sys.executable, "-c", code], check=True)
