"""One fixing binding can feed distinct native-style CSA accounts in one run."""
import sys

import numpy as np

from tests.integration.test_paired_mpor_native_golden import _run, _stage
from tests.integration.test_source_ccs_multi_net_paired import _split


_CAPTURE = """
from pathlib import Path
import sys
import numpy as np
from ingot.adapters.report_inputs import exposure_ccs_mpor_collateral as binding
from ingot.adapters.report_inputs import exposure_ccs_mpor_reports as reports
from ingot.cli import _ordinary_run_inline
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

calls = []
original = binding.bind_ccs_mpor_collateral_inputs
def count(assembly, cube, scenarios, terms, scenario_sha256):
    calls.append(terms.netting_set_id)
    return original(assembly, cube, scenarios, terms, scenario_sha256)
binding.bind_ccs_mpor_collateral_inputs = count

def uncached(assembly, cube, scenarios, active_terms, scenario_sha256):
    for label, terms in active_terms.items():
        yield label, terms, *count(assembly, cube, scenarios, terms, scenario_sha256)
if sys.argv[1] == "baseline":
    reports.iter_ccs_mpor_collateral_inputs = uncached

build = reports.build_active_csa_mpor_netting_result
def capture(*args, **kwargs):
    result = build(*args, **kwargs)
    np.save(Path.cwd() / (result.netting_set_id + "_vm.npy"), result.exposure.settled_collateral)
    return result
reports.build_active_csa_mpor_netting_result = capture
with _isolated_cli_calendar_worker():
    status = _ordinary_run_inline(Path("Input/pilot.xml"), isolated_calendar=True)
Path("binds.txt").write_text("\\n".join(calls))
raise SystemExit(status)
"""


def test_multi_net_shared_fixing_binding_matches_uncached_cli(tmp_path):
    before, after = (_stage(tmp_path / mode, "BothPay") for mode in ("baseline", "cached"))
    for case in (before, after):
        _split(case, "CPTY_B", "CPTY_A", True, False)
    for mode, case in (("baseline", before), ("cached", after)):
        _run((sys.executable, "-c", _CAPTURE, mode), case)
    assert (before / "binds.txt").read_text().splitlines() == ["CPTY_A", "CPTY_B"]
    assert (after / "binds.txt").read_text().splitlines() == ["CPTY_A"]
    files = {p.name for p in (before / "Output").glob("*.csv")}
    assert files == {p.name for p in (after / "Output").glob("*.csv")} and len(files) == 13
    for name in files:
        assert (before / "Output" / name).read_bytes() == (after / "Output" / name).read_bytes(), name
    for label in ("CPTY_A", "CPTY_B"):
        np.testing.assert_array_equal(np.load(before / (label + "_vm.npy")),
                                      np.load(after / (label + "_vm.npy")))
    assert not np.array_equal(np.load(after / "CPTY_A_vm.npy"), np.load(after / "CPTY_B_vm.npy"))
